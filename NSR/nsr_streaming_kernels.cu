#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

// ============================================================================
// GPU-Resident True Incremental Streaming CUDA Kernels for Faithful NSR
//
// Eliminates all 4 bottlenecks of the prototype streaming engine while
// preserving 100% faithful neural dynamics (5-step ERZ, inverse-R Z->Z return
// hop, 3-step WTA) and bit-exact running_mean / EMA statistics:
//
//   1. Base CSR + Compact GPU Delta Overlay for W_ZZ / W_ZR / Z_enc (0 full
//      graph re-sort / CSR rebuild on single-fact insert or delete).
//   2. Dynamic Base+Delta Faithful T-Step ERZ Kernels (tiny / small / adaptive
//      block-cooperative sparse arena) + delta SpMM helper for hub fallback.
//   3. Local Inverse-R Z->Z Return-Hop Kernel operating strictly on the
//      affected inverse Z-cells (O(d(z_t)) instead of O(|T|)).
//   4. GPU ERZ Readout Diff + GPU Parallel Smaller-Side Triangle Intersection
//      + O(K) Support Delta + GPU Sparse/Dense C_hits & Rule Recomputation.
//   5. Dynamic Base+Delta 2-Hop C-Layer Query Kernel (zero CSR rebuild on
//      interleaved query calls).
// ============================================================================

// ----------------------------------------------------------------------------
// Common Device Helpers
// ----------------------------------------------------------------------------
__device__ __forceinline__ float gated_relu_f(float x, float thresh) {
    float v = x - thresh;
    if (v <= 0.0f) return 0.0f;
    return (v >= 1.0f) ? 1.0f : v;
}

__device__ __forceinline__ float clip01_f(float x) {
    if (x <= 0.0f) return 0.0f;
    return (x >= 1.0f) ? 1.0f : x;
}

__device__ __forceinline__ int32_t inv_rel_i32(int32_t r, int32_t M) {
    return (r < M) ? (r + M) : (r - M);
}

__device__ __forceinline__ int32_t bsearch_i32(
    const int32_t* arr, int32_t len, int32_t target
) {
    int32_t lo = 0, hi = len;
    while (lo < hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        int32_t val = arr[mid];
        if (val < target) lo = mid + 1;
        else if (val > target) hi = mid;
        else return mid;
    }
    return -1;
}

__device__ __forceinline__ uint32_t hash_i32(int32_t key, uint32_t mask) {
    uint32_t x = (uint32_t)key;
    x = ((x >> 16) ^ x) * 0x45d9f3bu;
    x = ((x >> 16) ^ x) * 0x45d9f3bu;
    x = (x >> 16) ^ x;
    return x & mask;
}

__device__ __forceinline__ uint32_t hash_i64(int64_t key, uint32_t mask) {
    uint64_t x = (uint64_t)key;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    return (uint32_t)x & mask;
}

__device__ __forceinline__ void atomicMaxNonNegFloat(float* addr, float val) {
    int* addr_i = (int*)addr;
    int val_i = __float_as_int(val);
    if (*addr_i < val_i) {
        atomicMax(addr_i, val_i);
    }
}

__device__ __forceinline__ void atomicAdd_i64(int64_t* addr, int64_t delta) {
    atomicAdd((unsigned long long*)addr, (unsigned long long)delta);
}

__device__ __forceinline__ float ht_lookup_f(
    const int32_t* keys, const float* vals, uint32_t mask, int32_t key
) {
    uint32_t slot = hash_i32(key, mask);
    const uint32_t lim = (mask < 255u) ? (mask + 1u) : 256u;
    for (uint32_t p = 0; p < lim; ++p) {
        int32_t k = keys[slot];
        if (k == key) return vals[slot];
        if (k == -1) return 0.0f;
        slot = (slot + 1u) & mask;
    }
    return 0.0f;
}

__device__ __forceinline__ bool ht_add_f(
    int32_t* keys, float* vals, uint32_t mask, int32_t key, float delta
) {
    uint32_t slot = hash_i32(key, mask);
    const uint32_t lim = (mask < 255u) ? (mask + 1u) : 256u;
    for (uint32_t p = 0; p < lim; ++p) {
        int32_t prev = atomicCAS(&keys[slot], -1, key);
        if (prev == -1 || prev == key) {
            atomicAdd(&vals[slot], delta);
            return true;
        }
        slot = (slot + 1u) & mask;
    }
    return false;
}

__device__ __forceinline__ bool ht_max_f(
    int32_t* keys, float* vals, uint32_t mask, int32_t key, float val
) {
    uint32_t slot = hash_i32(key, mask);
    const uint32_t lim = (mask < 255u) ? (mask + 1u) : 256u;
    for (uint32_t p = 0; p < lim; ++p) {
        int32_t prev = atomicCAS(&keys[slot], -1, key);
        if (prev == -1 || prev == key) {
            atomicMaxNonNegFloat(&vals[slot], val);
            return true;
        }
        slot = (slot + 1u) & mask;
    }
    return false;
}

__device__ __forceinline__ float sm_ht_lookup_f(
    const int32_t* keys, const float* vals, uint32_t mask, int32_t key
) {
    uint32_t slot = hash_i32(key, mask);
    for (uint32_t p = 0; p <= mask; ++p) {
        int32_t k = keys[slot];
        if (k == key) return vals[slot];
        if (k == -1) return 0.0f;
        slot = (slot + 1u) & mask;
    }
    return 0.0f;
}

constexpr uint32_t kSmCap = 64u;
constexpr uint32_t kSmMask = kSmCap - 1u;
constexpr int kSmallWarps = 8;

__device__ __forceinline__ bool sm_ht_add_f(int32_t* keys, float* vals, int32_t key, float delta) {
    uint32_t slot = hash_i32(key, kSmMask);
    for (uint32_t p = 0; p < kSmCap; ++p) {
        int32_t prev = atomicCAS(&keys[slot], -1, key);
        if (prev == -1 || prev == key) {
            atomicAdd(&vals[slot], delta);
            return true;
        }
        slot = (slot + 1u) & kSmMask;
    }
    return false;
}

__device__ __forceinline__ bool sm_ht_max_f(int32_t* keys, float* vals, int32_t key, float val) {
    uint32_t slot = hash_i32(key, kSmMask);
    for (uint32_t p = 0; p < kSmCap; ++p) {
        int32_t prev = atomicCAS(&keys[slot], -1, key);
        if (prev == -1 || prev == key) {
            atomicMaxNonNegFloat(&vals[slot], val);
            return true;
        }
        slot = (slot + 1u) & kSmMask;
    }
    return false;
}

// Lookup live Z-neuron ID for (e, rel) across Base CSR + Delta ent_dz chain.
// Returns z_id >= 0 if encoded (z_deg[z_id] > 0), else -1.
__device__ __forceinline__ int32_t dyn_lookup_live_z(
    int32_t e,
    int32_t rel,
    int32_t N_Z_base,
    const int32_t* __restrict__ base_ent_z_indptr,
    const int32_t* __restrict__ z_rel,
    const int32_t* __restrict__ z_deg,
    const int32_t* __restrict__ ent_dz_head,
    const int32_t* __restrict__ dz_ent_next
) {
    const int32_t zb = base_ent_z_indptr[e];
    const int32_t ze = base_ent_z_indptr[e + 1];
    if (zb < ze) {
        const int32_t pos = bsearch_i32(z_rel + zb, ze - zb, rel);
        if (pos >= 0) {
            const int32_t z = zb + pos;
            return (z_deg[z] > 0) ? z : -1;
        }
    }
    int32_t d = ent_dz_head[e];
    while (d != -1) {
        const int32_t z = N_Z_base + d;
        if (z_rel[z] == rel) {
            return (z_deg[z] > 0) ? z : -1;
        }
        d = dz_ent_next[d];
    }
    return -1;
}

// ============================================================================
// 1. Dynamic W_ZZ / Z_enc Single-Fact Synaptic Edit Kernel (<<<1, 1>>>)
//    Applies insert (is_insert=1) or delete (is_insert=0) of (h, r, t) in
//    O(log d(h) + log d(t)) with zero full-graph sort or CSR rebuild!
// ============================================================================
__device__ int32_t dyn_lookup_or_alloc_z(
    int32_t e,
    int32_t rel,
    bool allow_alloc,
    int32_t N_Z_base,
    int32_t N_Z_cap,
    const int32_t* base_ent_z_indptr,
    int32_t* z_entity,
    int32_t* z_rel,
    float* z_wr_val,
    int32_t* z_deg,
    int32_t* z_dwzz_head,
    int32_t* ent_dz_head,
    int32_t* dz_ent_next,
    int32_t* d_nz_total,
    int32_t* d_err
) {
    const int32_t zb = base_ent_z_indptr[e];
    const int32_t ze = base_ent_z_indptr[e + 1];
    if (zb < ze) {
        const int32_t pos = bsearch_i32(z_rel + zb, ze - zb, rel);
        if (pos >= 0) return zb + pos;
    }
    int32_t d = ent_dz_head[e];
    while (d != -1) {
        const int32_t z = N_Z_base + d;
        if (z_rel[z] == rel) return z;
        d = dz_ent_next[d];
    }
    if (!allow_alloc) return -1;
    const int32_t z = *d_nz_total;
    if (z >= N_Z_cap) {
        *d_err = 1;
        return -1;
    }
    *d_nz_total = z + 1;
    z_entity[z] = e;
    z_rel[z] = rel;
    z_wr_val[z] = 0.0f;
    z_deg[z] = 0;
    z_dwzz_head[z] = -1;
    const int32_t d_idx = z - N_Z_base;
    dz_ent_next[d_idx] = ent_dz_head[e];
    ent_dz_head[e] = d_idx;
    return z;
}

__device__ void dyn_wzz_set_dir_edge(
    int32_t z_src,
    int32_t z_dst,
    bool is_insert,
    float strength,
    int32_t N_Z_base,
    int32_t delta_edge_cap,
    const int32_t* base_wzz_indptr,
    const int32_t* base_wzz_cols,
    float* base_wzz_vals,
    float* z_wr_val,
    int32_t* z_deg,
    int32_t* z_dwzz_head,
    int32_t* dwzz_src,
    int32_t* dwzz_dst,
    float* dwzz_val,
    int32_t* dwzz_next,
    int32_t* d_dwzz_cnt,
    int32_t* d_err
) {
    if (z_src < 0 || z_dst < 0) return;
    if (z_src < N_Z_base) {
        const int32_t zb = base_wzz_indptr[z_src];
        const int32_t ze = base_wzz_indptr[z_src + 1];
        if (zb < ze) {
            const int32_t pos = bsearch_i32(base_wzz_cols + zb, ze - zb, z_dst);
            if (pos >= 0) {
                const int32_t idx = zb + pos;
                const bool was_live = (base_wzz_vals[idx] > 0.0f);
                if (is_insert && !was_live) {
                    base_wzz_vals[idx] = strength;
                    z_deg[z_src] += 1;
                    z_wr_val[z_src] = 1.0f;
                } else if (!is_insert && was_live) {
                    base_wzz_vals[idx] = 0.0f;
                    z_deg[z_src] -= 1;
                    if (z_deg[z_src] <= 0) {
                        z_deg[z_src] = 0;
                        z_wr_val[z_src] = 0.0f;
                    }
                }
                return;
            }
        }
    }
    int32_t e = z_dwzz_head[z_src];
    while (e != -1) {
        if (dwzz_dst[e] == z_dst) {
            const bool was_live = (dwzz_val[e] > 0.0f);
            if (is_insert && !was_live) {
                dwzz_val[e] = strength;
                z_deg[z_src] += 1;
                z_wr_val[z_src] = 1.0f;
            } else if (!is_insert && was_live) {
                dwzz_val[e] = 0.0f;
                z_deg[z_src] -= 1;
                if (z_deg[z_src] <= 0) {
                    z_deg[z_src] = 0;
                    z_wr_val[z_src] = 0.0f;
                }
            }
            return;
        }
        e = dwzz_next[e];
    }
    if (is_insert) {
        const int32_t slot = *d_dwzz_cnt;
        if (slot >= delta_edge_cap) {
            *d_err = 2;
            return;
        }
        *d_dwzz_cnt = slot + 1;
        dwzz_src[slot] = z_src;
        dwzz_dst[slot] = z_dst;
        dwzz_val[slot] = strength;
        dwzz_next[slot] = z_dwzz_head[z_src];
        z_dwzz_head[z_src] = slot;
        z_deg[z_src] += 1;
        z_wr_val[z_src] = 1.0f;
    }
}

__global__ void dyn_wzz_edit_kernel(
    int32_t is_insert,
    int32_t h,
    int32_t r,
    int32_t t,
    int32_t M,
    float strength,
    int32_t N_Z_base,
    int32_t N_Z_cap,
    int32_t delta_edge_cap,
    const int32_t* __restrict__ base_ent_z_indptr,
    int32_t* __restrict__ z_entity,
    int32_t* __restrict__ z_rel,
    float* __restrict__ z_wr_val,
    int32_t* __restrict__ z_deg,
    int32_t* __restrict__ z_dwzz_head,
    int32_t* __restrict__ ent_dz_head,
    int32_t* __restrict__ dz_ent_next,
    const int32_t* __restrict__ base_wzz_indptr,
    const int32_t* __restrict__ base_wzz_cols,
    float* __restrict__ base_wzz_vals,
    int32_t* __restrict__ dwzz_src,
    int32_t* __restrict__ dwzz_dst,
    float* __restrict__ dwzz_val,
    int32_t* __restrict__ dwzz_next,
    int32_t* __restrict__ d_nz_total,
    int32_t* __restrict__ d_dwzz_cnt,
    int32_t* __restrict__ out_zids,
    int32_t* __restrict__ d_err
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    *d_err = 0;
    const bool ins = (is_insert != 0);
    const int32_t z_h = dyn_lookup_or_alloc_z(
        h, r, ins, N_Z_base, N_Z_cap,
        base_ent_z_indptr, z_entity, z_rel, z_wr_val, z_deg, z_dwzz_head,
        ent_dz_head, dz_ent_next, d_nz_total, d_err
    );
    if (*d_err != 0) return;
    const int32_t z_t = dyn_lookup_or_alloc_z(
        t, r + M, ins, N_Z_base, N_Z_cap,
        base_ent_z_indptr, z_entity, z_rel, z_wr_val, z_deg, z_dwzz_head,
        ent_dz_head, dz_ent_next, d_nz_total, d_err
    );
    if (*d_err != 0) return;

    dyn_wzz_set_dir_edge(
        z_h, z_t, ins, strength, N_Z_base, delta_edge_cap,
        base_wzz_indptr, base_wzz_cols, base_wzz_vals,
        z_wr_val, z_deg, z_dwzz_head, dwzz_src, dwzz_dst, dwzz_val, dwzz_next,
        d_dwzz_cnt, d_err
    );
    if (*d_err != 0) return;
    dyn_wzz_set_dir_edge(
        z_t, z_h, ins, strength, N_Z_base, delta_edge_cap,
        base_wzz_indptr, base_wzz_cols, base_wzz_vals,
        z_wr_val, z_deg, z_dwzz_head, dwzz_src, dwzz_dst, dwzz_val, dwzz_next,
        d_dwzz_cnt, d_err
    );
    out_zids[0] = z_h;
    out_zids[1] = z_t;
}

extern "C" int launch_dyn_wzz_edit(
    int32_t is_insert, int32_t h, int32_t r, int32_t t, int32_t M, float strength,
    int32_t N_Z_base, int32_t N_Z_cap, int32_t delta_edge_cap,
    const int32_t* d_base_ent_z_indptr,
    int32_t* d_z_entity, int32_t* d_z_rel, float* d_z_wr_val, int32_t* d_z_deg, int32_t* d_z_dwzz_head,
    int32_t* d_ent_dz_head, int32_t* d_dz_ent_next,
    const int32_t* d_base_wzz_indptr, const int32_t* d_base_wzz_cols, float* d_base_wzz_vals,
    int32_t* d_dwzz_src, int32_t* d_dwzz_dst, float* d_dwzz_val, int32_t* d_dwzz_next,
    int32_t* d_nz_total, int32_t* d_dwzz_cnt, int32_t* d_out_zids, int32_t* d_err
) {
    dyn_wzz_edit_kernel<<<1, 1>>>(
        is_insert, h, r, t, M, strength, N_Z_base, N_Z_cap, delta_edge_cap,
        d_base_ent_z_indptr, d_z_entity, d_z_rel, d_z_wr_val, d_z_deg, d_z_dwzz_head,
        d_ent_dz_head, d_dz_ent_next,
        d_base_wzz_indptr, d_base_wzz_cols, d_base_wzz_vals,
        d_dwzz_src, d_dwzz_dst, d_dwzz_val, d_dwzz_next,
        d_nz_total, d_dwzz_cnt, d_out_zids, d_err
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

// ============================================================================
// 2. Dynamic Base+Delta Faithful T-Step ERZ Kernels
// ============================================================================
__global__ void dyn_estimate_erz_fanout_kernel(
    int32_t B,
    int32_t N_Z_base,
    const int32_t* __restrict__ q_h,
    const int32_t* __restrict__ q_r,
    int32_t use_wrr,
    const int32_t* __restrict__ wrr_col_indptr,
    const int32_t* __restrict__ wrr_col_rp,
    const int32_t* __restrict__ base_ent_z_indptr,
    const int32_t* __restrict__ z_rel,
    const int32_t* __restrict__ z_deg,
    const int32_t* __restrict__ ent_dz_head,
    const int32_t* __restrict__ dz_ent_next,
    int32_t* __restrict__ out_est
) {
    const int32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const int32_t h = q_h[b];
    const int32_t r = q_r[b];
    int32_t tot = 0;
    const int32_t z0 = dyn_lookup_live_z(h, r, N_Z_base, base_ent_z_indptr, z_rel, z_deg, ent_dz_head, dz_ent_next);
    if (z0 >= 0) tot += z_deg[z0] + 1;
    if (use_wrr && wrr_col_indptr != nullptr) {
        const int32_t wb = wrr_col_indptr[r];
        const int32_t we = wrr_col_indptr[r + 1];
        for (int32_t wi = wb; wi < we; ++wi) {
            const int32_t rp = wrr_col_rp[wi];
            const int32_t zp = dyn_lookup_live_z(h, rp, N_Z_base, base_ent_z_indptr, z_rel, z_deg, ent_dz_head, dz_ent_next);
            if (zp >= 0) tot += z_deg[zp] + 1;
        }
    }
    out_est[b] = tot;
}

extern "C" int launch_dyn_estimate_erz_fanout(
    int32_t B, int32_t N_Z_base,
    const int32_t* d_q_h, const int32_t* d_q_r,
    int32_t use_wrr, const int32_t* d_wrr_col_indptr, const int32_t* d_wrr_col_rp,
    const int32_t* d_base_ent_z_indptr, const int32_t* d_z_rel, const int32_t* d_z_deg,
    const int32_t* d_ent_dz_head, const int32_t* d_dz_ent_next,
    int32_t* d_out_est
) {
    if (B <= 0) return 0;
    const int threads = 256;
    const int blocks = (B + threads - 1) / threads;
    dyn_estimate_erz_fanout_kernel<<<blocks, threads>>>(
        B, N_Z_base, d_q_h, d_q_r, use_wrr, d_wrr_col_indptr, d_wrr_col_rp,
        d_base_ent_z_indptr, d_z_rel, d_z_deg, d_ent_dz_head, d_dz_ent_next, d_out_est
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

// 2a. Thread-per-query dynamic tiny ERZ kernel (USE_WRR=0, deg <= 8)
static constexpr int kTinyThreads = 128;
static constexpr int kTinyCap = 8;

__device__ __forceinline__ float tiny_lookup_f(
    const int32_t* keys, const float* vals, int32_t cnt, int32_t key
) {
    for (int32_t i = 0; i < cnt; ++i) {
        if (keys[i * kTinyThreads] == key) return vals[i * kTinyThreads];
    }
    return 0.0f;
}

__device__ __forceinline__ bool tiny_contains(
    const int32_t* keys, int32_t cnt, int32_t key
) {
    for (int32_t i = 0; i < cnt; ++i) {
        if (keys[i * kTinyThreads] == key) return true;
    }
    return false;
}

__device__ __forceinline__ void tiny_add_f(
    int32_t* keys, float* vals, int32_t& cnt, int32_t key, float delta, bool& ovf
) {
    for (int32_t i = 0; i < cnt; ++i) {
        if (keys[i * kTinyThreads] == key) {
            vals[i * kTinyThreads] += delta;
            return;
        }
    }
    if (cnt < kTinyCap) {
        keys[cnt * kTinyThreads] = key;
        vals[cnt * kTinyThreads] = delta;
        ++cnt;
    } else {
        ovf = true;
    }
}

__device__ __forceinline__ void tiny_max_f(
    int32_t* keys, float* vals, int32_t& cnt, int32_t key, float val, bool& ovf
) {
    for (int32_t i = 0; i < cnt; ++i) {
        if (keys[i * kTinyThreads] == key) {
            if (val > vals[i * kTinyThreads]) vals[i * kTinyThreads] = val;
            return;
        }
    }
    if (cnt < kTinyCap) {
        keys[cnt * kTinyThreads] = key;
        vals[cnt * kTinyThreads] = val;
        ++cnt;
    } else {
        ovf = true;
    }
}

__global__ void erz_dyn_tiny_batch_kernel(
    int32_t B,
    int32_t T,
    int32_t N_Z_base,
    float eta_Z,
    float eta_E,
    float T_thresh,
    float b_bias,
    int32_t i_e_delay,
    int32_t hold_R_until_e_delay,
    int32_t inhibit_R_from,
    float inhibit_value,
    const int32_t* __restrict__ q_h,
    const int32_t* __restrict__ q_r,
    const int32_t* __restrict__ z_entity,
    const int32_t* __restrict__ z_rel,
    const float* __restrict__ z_wr_val,
    const int32_t* __restrict__ z_deg,
    const int32_t* __restrict__ base_ent_z_indptr,
    const int32_t* __restrict__ ent_dz_head,
    const int32_t* __restrict__ dz_ent_next,
    const int32_t* __restrict__ base_wzz_indptr,
    const int32_t* __restrict__ base_wzz_cols,
    const float* __restrict__ base_wzz_vals,
    const int32_t* __restrict__ z_dwzz_head,
    const int32_t* __restrict__ dwzz_dst,
    const float* __restrict__ dwzz_val,
    const int32_t* __restrict__ dwzz_next,
    int32_t* __restrict__ out_b,
    int32_t* __restrict__ out_e,
    float* __restrict__ out_v,
    int32_t* __restrict__ out_cnt,
    int32_t out_cap,
    float out_min_val,
    int32_t out_min_inclusive,
    int32_t* __restrict__ overflow_flags
) {
    __shared__ int32_t s_xe_k[kTinyCap][kTinyThreads];
    __shared__ float   s_xe_v[kTinyCap][kTinyThreads];
    __shared__ int32_t s_xz_k0[kTinyCap][kTinyThreads];
    __shared__ float   s_xz_v0[kTinyCap][kTinyThreads];
    __shared__ int32_t s_xz_k1[kTinyCap][kTinyThreads];
    __shared__ float   s_xz_v1[kTinyCap][kTinyThreads];

    const int32_t tid = threadIdx.x;
    const int32_t lane = tid & 31;
    const int32_t b = blockIdx.x * kTinyThreads + tid;

    int32_t* xe_k  = &s_xe_k[0][tid];
    float*   xe_v  = &s_xe_v[0][tid];
    int32_t* xz_k  = &s_xz_k0[0][tid];
    float*   xz_v  = &s_xz_v0[0][tid];
    int32_t* xz_nk = &s_xz_k1[0][tid];
    float*   xz_nv = &s_xz_v1[0][tid];

    int32_t my_emit = 0;
    bool ovf = false;

    if (b < B) {
        const int32_t h = q_h[b];
        const int32_t r_q = q_r[b];
        if (eta_Z < 1.0f) ovf = true;

        int32_t xe_cnt = 0;
        int32_t xz_cnt = 0;
        float r_q_act = 0.0f;
        const int32_t hold_limit = (i_e_delay > 1) ? i_e_delay : 1;

        for (int32_t step = 1; step <= T && !ovf; ++step) {
            int32_t xz_ncnt = 0;
            if (step < T) {
                const bool r_active = (r_q_act >= T_thresh && r_q_act > 0.0f);

                // 1a) zz_base = W_ZZ @ X_Z(t) across Base + Delta W_ZZ
                for (int32_t i = 0; i < xz_cnt && !ovf; ++i) {
                    const int32_t z_src = xz_k[i * kTinyThreads];
                    const float act = xz_v[i * kTinyThreads];
                    if (act > 0.0f) {
                        if (z_src < N_Z_base) {
                            const int32_t zb = base_wzz_indptr[z_src];
                            const int32_t ze = base_wzz_indptr[z_src + 1];
                            for (int32_t p = zb; p < ze; ++p) {
                                const float w = base_wzz_vals[p];
                                if (w > 0.0f) {
                                    tiny_add_f(xz_nk, xz_nv, xz_ncnt, base_wzz_cols[p], w * act, ovf);
                                    if (ovf) break;
                                }
                            }
                        }
                        if (!ovf) {
                            int32_t de = z_dwzz_head[z_src];
                            while (de != -1) {
                                const float w = dwzz_val[de];
                                if (w > 0.0f) {
                                    tiny_add_f(xz_nk, xz_nv, xz_ncnt, dwzz_dst[de], w * act, ovf);
                                    if (ovf) break;
                                }
                                de = dwzz_next[de];
                            }
                        }
                    }
                }

                // 1b + 1c) b_bias + rz_drive + ez_drive
                if (!ovf && xz_ncnt > 0) {
                    for (int32_t i = 0; i < xz_ncnt; ++i) {
                        float acc = xz_nv[i * kTinyThreads];
                        if (acc > 0.0f) acc += b_bias;
                        const int32_t z_id = xz_nk[i * kTinyThreads];
                        if (r_active && z_rel[z_id] == r_q) {
                            acc += z_wr_val[z_id] * r_q_act;
                        }
                        if (xe_cnt > 0) {
                            const float e_act = tiny_lookup_f(xe_k, xe_v, xe_cnt, z_entity[z_id]);
                            if (e_act > 0.0f) acc += e_act;
                        }
                        xz_nv[i * kTinyThreads] = acc;
                    }
                }

                // 1c2) Newly reached cells from active X_E(t) + active r_q
                if (!ovf && r_active && xe_cnt > 0) {
                    for (int32_t i = 0; i < xe_cnt && !ovf; ++i) {
                        const float e_act = xe_v[i * kTinyThreads];
                        if (e_act > 0.0f) {
                            const int32_t e = xe_k[i * kTinyThreads];
                            const int32_t z_id = dyn_lookup_live_z(
                                e, r_q, N_Z_base, base_ent_z_indptr, z_rel, z_deg, ent_dz_head, dz_ent_next
                            );
                            if (z_id >= 0) {
                                const float drive = e_act + z_wr_val[z_id] * r_q_act;
                                if (drive > eta_Z && !tiny_contains(xz_nk, xz_ncnt, z_id)) {
                                    if (xz_ncnt < kTinyCap) {
                                        xz_nk[xz_ncnt * kTinyThreads] = z_id;
                                        xz_nv[xz_ncnt * kTinyThreads] = drive;
                                        ++xz_ncnt;
                                    } else {
                                        ovf = true;
                                    }
                                }
                            }
                        }
                    }
                }

                // 1d) Apply gated_relu(..., eta_Z)
                if (!ovf && xz_ncnt > 0) {
                    int32_t kept = 0;
                    for (int32_t i = 0; i < xz_ncnt; ++i) {
                        const float v = gated_relu_f(xz_nv[i * kTinyThreads], eta_Z);
                        if (v > 0.0f) {
                            if (kept != i) xz_nk[kept * kTinyThreads] = xz_nk[i * kTinyThreads];
                            xz_nv[kept * kTinyThreads] = v;
                            ++kept;
                        }
                    }
                    xz_ncnt = kept;
                }
            }

            // (2) E(t+1)
            xe_cnt = 0;
            for (int32_t i = 0; i < xz_cnt && !ovf; ++i) {
                const float z_act = xz_v[i * kTinyThreads];
                if (z_act > 0.0f) {
                    const float ro = gated_relu_f(z_act, eta_E);
                    if (ro > 0.0f) {
                        tiny_max_f(xe_k, xe_v, xe_cnt, z_entity[xz_k[i * kTinyThreads]], ro, ovf);
                    }
                }
            }
            if (!ovf && step == i_e_delay) {
                tiny_add_f(xe_k, xe_v, xe_cnt, h, 1.0f, ovf);
            }
            for (int32_t i = 0; i < xe_cnt; ++i) {
                xe_v[i * kTinyThreads] = clip01_f(xe_v[i * kTinyThreads]);
            }

            // (3) R(t+1) [USE_WRR == false]
            if (step < T) {
                const bool give_r_in = (hold_R_until_e_delay && step <= hold_limit) || (step == 1);
                const bool inhibit = step >= inhibit_R_from;
                float drive = give_r_in ? 1.0f : 0.0f;
                if (inhibit) drive -= inhibit_value;
                r_q_act = clip01_f(drive);
            }

            int32_t* tmp_k = xz_k; xz_k = xz_nk; xz_nk = tmp_k;
            float*   tmp_f = xz_v; xz_v = xz_nv; xz_nv = tmp_f;
            xz_cnt = xz_ncnt;
        }

        if (!ovf && xe_cnt > 0) {
            for (int32_t i = 0; i < xe_cnt; ++i) {
                const int32_t e = xe_k[i * kTinyThreads];
                const float val = xe_v[i * kTinyThreads];
                const bool keep = (e != h) && (out_min_inclusive ? (val >= out_min_val) : (val > out_min_val));
                if (keep) {
                    if (my_emit != i) {
                        xe_k[my_emit * kTinyThreads] = e;
                        xe_v[my_emit * kTinyThreads] = val;
                    }
                    ++my_emit;
                }
            }
        }
    }

    const uint32_t mask = 0xFFFFFFFFu;
    int32_t scan = my_emit;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        int32_t up = __shfl_up_sync(mask, scan, offset);
        if (lane >= offset) scan += up;
    }
    const int32_t warp_tot = __shfl_sync(mask, scan, 31);
    int32_t warp_base = 0;
    if (lane == 0 && warp_tot > 0) {
        warp_base = atomicAdd(out_cnt, warp_tot);
    }
    warp_base = __shfl_sync(mask, warp_base, 0);
    const int32_t my_pos = warp_base + (scan - my_emit);

    if (b < B) {
        if (my_emit > 0) {
            for (int32_t i = 0; i < my_emit; ++i) {
                const int32_t pos = my_pos + i;
                if (pos < out_cap) {
                    out_b[pos] = b;
                    out_e[pos] = xe_k[i * kTinyThreads];
                    out_v[pos] = xe_v[i * kTinyThreads];
                } else {
                    ovf = true;
                }
            }
        }
        if (ovf) overflow_flags[b] = 1;
    }
}

extern "C" int launch_erz_dyn_tiny_batch(
    int32_t B, int32_t T, int32_t N_Z_base,
    float eta_Z, float eta_E, float T_thresh, float b_bias,
    int32_t i_e_delay, int32_t hold_R_until_e_delay, int32_t inhibit_R_from, float inhibit_value,
    const int32_t* d_q_h, const int32_t* d_q_r,
    const int32_t* d_z_entity, const int32_t* d_z_rel, const float* d_z_wr_val, const int32_t* d_z_deg,
    const int32_t* d_base_ent_z_indptr, const int32_t* d_ent_dz_head, const int32_t* d_dz_ent_next,
    const int32_t* d_base_wzz_indptr, const int32_t* d_base_wzz_cols, const float* d_base_wzz_vals,
    const int32_t* d_z_dwzz_head, const int32_t* d_dwzz_dst, const float* d_dwzz_val, const int32_t* d_dwzz_next,
    int32_t* d_out_b, int32_t* d_out_e, float* d_out_v, int32_t* d_out_cnt, int32_t out_cap,
    float out_min_val, int32_t out_min_inclusive, int32_t* d_overflow_flags
) {
    if (B <= 0) return 0;
    const int blocks = (B + kTinyThreads - 1) / kTinyThreads;
    erz_dyn_tiny_batch_kernel<<<blocks, kTinyThreads>>>(
        B, T, N_Z_base, eta_Z, eta_E, T_thresh, b_bias,
        i_e_delay, hold_R_until_e_delay, inhibit_R_from, inhibit_value,
        d_q_h, d_q_r,
        d_z_entity, d_z_rel, d_z_wr_val, d_z_deg,
        d_base_ent_z_indptr, d_ent_dz_head, d_dz_ent_next,
        d_base_wzz_indptr, d_base_wzz_cols, d_base_wzz_vals,
        d_z_dwzz_head, d_dwzz_dst, d_dwzz_val, d_dwzz_next,
        d_out_b, d_out_e, d_out_v, d_out_cnt, out_cap,
        out_min_val, out_min_inclusive, d_overflow_flags
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

// 2b. Warp-per-query dynamic small ERZ kernel (deg <= 16, supports USE_WRR & SUM)
template <bool USE_WRR, bool SUM_FINAL_READOUT = false>
__global__ void __launch_bounds__(256) erz_dyn_small_batch_kernel(
    int32_t B,
    int32_t K,
    int32_t T,
    int32_t N_Z_base,
    float eta_Z,
    float eta_E,
    float T_thresh,
    float b_bias,
    int32_t i_e_delay,
    int32_t hold_R_until_e_delay,
    int32_t inhibit_R_from,
    float inhibit_value,
    const int32_t* __restrict__ q_h,
    const int32_t* __restrict__ q_r,
    const float* __restrict__ W_RR_T,
    float w_rr_max_row_sum,
    float* __restrict__ g_xr,
    float* __restrict__ g_xr_next,
    const int32_t* __restrict__ z_entity,
    const int32_t* __restrict__ z_rel,
    const float* __restrict__ z_wr_val,
    const int32_t* __restrict__ z_deg,
    const int32_t* __restrict__ base_ent_z_indptr,
    const int32_t* __restrict__ ent_dz_head,
    const int32_t* __restrict__ dz_ent_next,
    const int32_t* __restrict__ base_wzz_indptr,
    const int32_t* __restrict__ base_wzz_cols,
    const float* __restrict__ base_wzz_vals,
    const int32_t* __restrict__ z_dwzz_head,
    const int32_t* __restrict__ dwzz_dst,
    const float* __restrict__ dwzz_val,
    const int32_t* __restrict__ dwzz_next,
    int32_t* __restrict__ out_b,
    int32_t* __restrict__ out_e,
    float* __restrict__ out_v,
    int32_t* __restrict__ out_cnt,
    int32_t out_cap,
    float out_min_val,
    int32_t out_min_inclusive,
    int32_t* __restrict__ overflow_flags
) {
    __shared__ int32_t s_xe_k[kSmallWarps][kSmCap];
    __shared__ float   s_xe_v[kSmallWarps][kSmCap];
    __shared__ int32_t s_xe_nk[kSmallWarps][kSmCap];
    __shared__ float   s_xe_nv[kSmallWarps][kSmCap];
    __shared__ int32_t s_xz_k[kSmallWarps][kSmCap];
    __shared__ float   s_xz_v[kSmallWarps][kSmCap];
    __shared__ int32_t s_xz_nk[kSmallWarps][kSmCap];
    __shared__ float   s_xz_nv[kSmallWarps][kSmCap];

    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t b = blockIdx.x * kSmallWarps + warp;
    if (b >= B) return;

    const int32_t h = q_h[b];
    const int32_t r_q = q_r[b];
    bool ovf = false;

    int32_t* xe_k = s_xe_k[warp];
    float*   xe_v = s_xe_v[warp];
    int32_t* xe_nk = s_xe_nk[warp];
    float*   xe_nv = s_xe_nv[warp];
    int32_t* xz_k = s_xz_k[warp];
    float*   xz_v = s_xz_v[warp];
    int32_t* xz_nk = s_xz_nk[warp];
    float*   xz_nv = s_xz_nv[warp];
    for (uint32_t i = lane; i < kSmCap; i += 32) {
        xe_k[i] = -1; xe_v[i] = 0.0f;
        xz_k[i] = -1; xz_v[i] = 0.0f;
    }

    float* xr = nullptr;
    float* xr_n = nullptr;
    if (USE_WRR) {
        xr = g_xr + (size_t)b * (size_t)K;
        xr_n = g_xr_next + (size_t)b * (size_t)K;
        for (int32_t r = lane; r < K; r += 32) xr[r] = 0.0f;
    }
    float r_q_act = 0.0f;
    bool xr_all_zero = true;
    __syncwarp();

    for (int32_t step = 1; step <= T; ++step) {
        for (uint32_t i = lane; i < kSmCap; i += 32) {
            xe_nk[i] = -1; xe_nv[i] = 0.0f;
            xz_nk[i] = -1; xz_nv[i] = 0.0f;
        }
        __syncwarp();

        if (step < T) {
            // 1a) W_ZZ @ X_Z(t) across Base + Delta W_ZZ
            for (uint32_t i = lane; i < kSmCap; i += 32) {
                const int32_t z_src = xz_k[i];
                if (z_src >= 0) {
                    const float act = xz_v[i];
                    if (act > 0.0f) {
                        if (z_src < N_Z_base) {
                            const int32_t zb = base_wzz_indptr[z_src];
                            const int32_t ze = base_wzz_indptr[z_src + 1];
                            for (int32_t p = zb; p < ze; ++p) {
                                const float w = base_wzz_vals[p];
                                if (w > 0.0f) {
                                    if (!sm_ht_add_f(xz_nk, xz_nv, base_wzz_cols[p], w * act)) ovf = true;
                                }
                            }
                        }
                        int32_t de = z_dwzz_head[z_src];
                        while (de != -1) {
                            const float w = dwzz_val[de];
                            if (w > 0.0f) {
                                if (!sm_ht_add_f(xz_nk, xz_nv, dwzz_dst[de], w * act)) ovf = true;
                            }
                            de = dwzz_next[de];
                        }
                    }
                }
            }
            __syncwarp();

            // 1b) b_bias
            for (uint32_t i = lane; i < kSmCap; i += 32) {
                if (xz_nk[i] >= 0 && xz_nv[i] > 0.0f) xz_nv[i] += b_bias;
            }
            __syncwarp();

            // 1c) rz_drive + ez_drive for cells reached through W_ZZ
            for (uint32_t i = lane; i < kSmCap; i += 32) {
                const int32_t z_id = xz_nk[i];
                if (z_id >= 0) {
                    const int32_t rz = z_rel[z_id];
                    const float r_act = USE_WRR ? xr[rz] : ((rz == r_q) ? r_q_act : 0.0f);
                    if (r_act >= T_thresh && r_act > 0.0f) xz_nv[i] += z_wr_val[z_id] * r_act;
                    const float e_act = sm_ht_lookup_f(xe_k, xe_v, kSmMask, z_entity[z_id]);
                    if (e_act > 0.0f) xz_nv[i] += e_act;
                }
            }
            __syncwarp();

            // 1c2) Newly reached cells from active entities in X_E(t)
            if (!USE_WRR && eta_Z >= 1.0f) {
                if (r_q_act >= T_thresh && r_q_act > 0.0f) {
                    for (uint32_t i = lane; i < kSmCap; i += 32) {
                        const int32_t e = xe_k[i];
                        if (e >= 0) {
                            const float e_act = xe_v[i];
                            if (e_act > 0.0f) {
                                const int32_t z_id = dyn_lookup_live_z(
                                    e, r_q, N_Z_base, base_ent_z_indptr, z_rel, z_deg, ent_dz_head, dz_ent_next
                                );
                                if (z_id >= 0) {
                                    const float rz_d = z_wr_val[z_id] * r_q_act;
                                    if (e_act + rz_d > eta_Z) {
                                        uint32_t slot = hash_i32(z_id, kSmMask);
                                        bool placed = false;
                                        for (uint32_t p = 0; p < kSmCap; ++p) {
                                            int32_t prev = atomicCAS(&xz_nk[slot], -1, z_id);
                                            if (prev == -1) {
                                                xz_nv[slot] = e_act + rz_d;
                                                placed = true;
                                                break;
                                            } else if (prev == z_id) {
                                                placed = true;
                                                break;
                                            }
                                            slot = (slot + 1u) & kSmMask;
                                        }
                                        if (!placed) ovf = true;
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                for (uint32_t i = lane; i < kSmCap; i += 32) {
                    const int32_t e = xe_k[i];
                    if (e >= 0) {
                        const float e_act = xe_v[i];
                        if (e_act > 0.0f) {
                            // Base Z-cells of entity e
                            const int32_t zb = base_ent_z_indptr[e];
                            const int32_t ze = base_ent_z_indptr[e + 1];
                            for (int32_t z_id = zb; z_id < ze; ++z_id) {
                                if (z_deg[z_id] <= 0) continue;
                                const int32_t rz = z_rel[z_id];
                                const float r_act = USE_WRR ? xr[rz] : ((rz == r_q) ? r_q_act : 0.0f);
                                const float rz_d = (r_act >= T_thresh && r_act > 0.0f) ? (z_wr_val[z_id] * r_act) : 0.0f;
                                if (e_act + rz_d > eta_Z) {
                                    uint32_t slot = hash_i32(z_id, kSmMask);
                                    bool placed = false;
                                    for (uint32_t p = 0; p < kSmCap; ++p) {
                                        int32_t prev = atomicCAS(&xz_nk[slot], -1, z_id);
                                        if (prev == -1) {
                                            xz_nv[slot] = e_act + rz_d;
                                            placed = true;
                                            break;
                                        } else if (prev == z_id) {
                                            placed = true;
                                            break;
                                        }
                                        slot = (slot + 1u) & kSmMask;
                                    }
                                    if (!placed) ovf = true;
                                }
                            }
                            // Delta Z-cells of entity e
                            int32_t d = ent_dz_head[e];
                            while (d != -1) {
                                const int32_t z_id = N_Z_base + d;
                                if (z_deg[z_id] > 0) {
                                    const int32_t rz = z_rel[z_id];
                                    const float r_act = USE_WRR ? xr[rz] : ((rz == r_q) ? r_q_act : 0.0f);
                                    const float rz_d = (r_act >= T_thresh && r_act > 0.0f) ? (z_wr_val[z_id] * r_act) : 0.0f;
                                    if (e_act + rz_d > eta_Z) {
                                        uint32_t slot = hash_i32(z_id, kSmMask);
                                        bool placed = false;
                                        for (uint32_t p = 0; p < kSmCap; ++p) {
                                            int32_t prev = atomicCAS(&xz_nk[slot], -1, z_id);
                                            if (prev == -1) {
                                                xz_nv[slot] = e_act + rz_d;
                                                placed = true;
                                                break;
                                            } else if (prev == z_id) {
                                                placed = true;
                                                break;
                                            }
                                            slot = (slot + 1u) & kSmMask;
                                        }
                                        if (!placed) ovf = true;
                                    }
                                }
                                d = dz_ent_next[d];
                            }
                        }
                    }
                }
            }
            __syncwarp();

            // 1d) Apply gated_relu
            for (uint32_t i = lane; i < kSmCap; i += 32) {
                if (xz_nk[i] >= 0) {
                    float v = gated_relu_f(xz_nv[i], eta_Z);
                    if (v > 0.0f) {
                        xz_nv[i] = v;
                    } else {
                        xz_nk[i] = -1;
                        xz_nv[i] = 0.0f;
                    }
                }
            }
            __syncwarp();
        }

        // (2) E(t+1)
        for (uint32_t i = lane; i < kSmCap; i += 32) {
            const int32_t z_id = xz_k[i];
            if (z_id >= 0) {
                const float z_act = xz_v[i];
                if (z_act > 0.0f) {
                    const float ro = gated_relu_f(z_act, eta_E);
                    if (ro > 0.0f) {
                        if constexpr (SUM_FINAL_READOUT) {
                            if (step == T) {
                                if (!sm_ht_add_f(xe_nk, xe_nv, z_entity[z_id], ro)) ovf = true;
                            } else {
                                if (!sm_ht_max_f(xe_nk, xe_nv, z_entity[z_id], ro)) ovf = true;
                            }
                        } else {
                            if (!sm_ht_max_f(xe_nk, xe_nv, z_entity[z_id], ro)) ovf = true;
                        }
                    }
                }
            }
        }
        __syncwarp();

        if (step == i_e_delay && lane == 0) {
            if (!sm_ht_add_f(xe_nk, xe_nv, h, 1.0f)) ovf = true;
        }
        __syncwarp();

        if (!SUM_FINAL_READOUT || step < T) {
            for (uint32_t i = lane; i < kSmCap; i += 32) {
                if (xe_nk[i] >= 0) xe_nv[i] = clip01_f(xe_nv[i]);
            }
        }

        // (3) R(t+1)
        const int32_t hold_limit = (i_e_delay > 1) ? i_e_delay : 1;
        const bool give_r_in = (hold_R_until_e_delay && step <= hold_limit) || (step == 1);
        const bool inhibit = step >= inhibit_R_from;
        if (USE_WRR) {
            if (step < T) {
                const float max_possible = (xr_all_zero ? 0.0f : w_rr_max_row_sum) + (give_r_in ? 1.0f : 0.0f);
                if (inhibit && max_possible <= inhibit_value) {
                    for (int32_t r = lane; r < K; r += 32) xr_n[r] = 0.0f;
                    xr_all_zero = true;
                } else if (xr_all_zero) {
                    bool any_nz = false;
                    for (int32_t r = lane; r < K; r += 32) {
                        float drive = (give_r_in && r == r_q) ? 1.0f : 0.0f;
                        if (inhibit) drive -= inhibit_value;
                        float v = clip01_f(drive);
                        xr_n[r] = v;
                        if (v != 0.0f) any_nz = true;
                    }
                    xr_all_zero = (__ballot_sync(0xFFFFFFFFu, any_nz) == 0u);
                } else {
                    for (int32_t r = lane; r < K; r += 32) {
                        float drive = (give_r_in && r == r_q) ? 1.0f : 0.0f;
                        if (inhibit) drive -= inhibit_value;
                        xr_n[r] = drive;
                    }
                    __syncwarp();
                    for (int32_t c_base = 0; c_base < K; c_base += 32) {
                        int32_t c = c_base + lane;
                        float xc = (c < K) ? xr[c] : 0.0f;
                        uint32_t nz_mask = __ballot_sync(0xFFFFFFFFu, xc != 0.0f);
                        while (nz_mask) {
                            int32_t bit = __ffs(nz_mask) - 1;
                            nz_mask &= (nz_mask - 1u);
                            int32_t c_act = c_base + bit;
                            float xc_act = __shfl_sync(0xFFFFFFFFu, xc, bit);
                            const float* col_ptr = W_RR_T + (size_t)c_act * (size_t)K;
                            for (int32_t r = lane; r < K; r += 32) {
                                xr_n[r] += col_ptr[r] * xc_act;
                            }
                        }
                    }
                    __syncwarp();
                    bool any_nz = false;
                    for (int32_t r = lane; r < K; r += 32) {
                        float v = clip01_f(xr_n[r]);
                        xr_n[r] = v;
                        if (v != 0.0f) any_nz = true;
                    }
                    xr_all_zero = (__ballot_sync(0xFFFFFFFFu, any_nz) == 0u);
                }
            }
            __syncwarp();
            float* tmp_v = xr; xr = xr_n; xr_n = tmp_v;
        } else if (step < T) {
            float drive = give_r_in ? 1.0f : 0.0f;
            if (inhibit) drive -= inhibit_value;
            r_q_act = clip01_f(drive);
        }

        __syncwarp();
        int32_t* tmp_k = xe_k; xe_k = xe_nk; xe_nk = tmp_k;
        float*   tmp_f = xe_v; xe_v = xe_nv; xe_nv = tmp_f;
        tmp_k = xz_k; xz_k = xz_nk; xz_nk = tmp_k;
        tmp_f = xz_v; xz_v = xz_nv; xz_nv = tmp_f;
    }

    __syncwarp();
    for (uint32_t i = lane; i < kSmCap; i += 32) {
        const int32_t e = xe_k[i];
        if (e >= 0 && e != h) {
            const float val = xe_v[i];
            const bool keep = out_min_inclusive ? (val >= out_min_val) : (val > out_min_val);
            if (keep) {
                const int32_t pos = atomicAdd(out_cnt, 1);
                if (pos < out_cap) {
                    out_b[pos] = b;
                    out_e[pos] = e;
                    out_v[pos] = val;
                } else {
                    ovf = true;
                }
            }
        }
    }
    __syncwarp();
    if (ovf) atomicExch(&overflow_flags[b], 1);
}

extern "C" int launch_erz_dyn_small_batch(
    int32_t B, int32_t K, int32_t T, int32_t N_Z_base,
    float eta_Z, float eta_E, float T_thresh, float b_bias,
    int32_t i_e_delay, int32_t hold_R_until_e_delay, int32_t inhibit_R_from, float inhibit_value,
    int32_t use_WRR,
    const int32_t* d_q_h, const int32_t* d_q_r,
    const float* d_W_RR_T, float w_rr_max_row_sum, float* d_xr, float* d_xr_next,
    const int32_t* d_z_entity, const int32_t* d_z_rel, const float* d_z_wr_val, const int32_t* d_z_deg,
    const int32_t* d_base_ent_z_indptr, const int32_t* d_ent_dz_head, const int32_t* d_dz_ent_next,
    const int32_t* d_base_wzz_indptr, const int32_t* d_base_wzz_cols, const float* d_base_wzz_vals,
    const int32_t* d_z_dwzz_head, const int32_t* d_dwzz_dst, const float* d_dwzz_val, const int32_t* d_dwzz_next,
    int32_t* d_out_b, int32_t* d_out_e, float* d_out_v, int32_t* d_out_cnt, int32_t out_cap,
    float out_min_val, int32_t out_min_inclusive, int32_t* d_overflow_flags
) {
    if (B <= 0) return 0;
    const int blocks = (B + kSmallWarps - 1) / kSmallWarps;
    if (use_WRR) {
        erz_dyn_small_batch_kernel<true, false><<<blocks, 256>>>(
            B, K, T, N_Z_base, eta_Z, eta_E, T_thresh, b_bias,
            i_e_delay, hold_R_until_e_delay, inhibit_R_from, inhibit_value,
            d_q_h, d_q_r, d_W_RR_T, w_rr_max_row_sum, d_xr, d_xr_next,
            d_z_entity, d_z_rel, d_z_wr_val, d_z_deg,
            d_base_ent_z_indptr, d_ent_dz_head, d_dz_ent_next,
            d_base_wzz_indptr, d_base_wzz_cols, d_base_wzz_vals,
            d_z_dwzz_head, d_dwzz_dst, d_dwzz_val, d_dwzz_next,
            d_out_b, d_out_e, d_out_v, d_out_cnt, out_cap,
            out_min_val, out_min_inclusive, d_overflow_flags
        );
    } else {
        erz_dyn_small_batch_kernel<false, false><<<blocks, 256>>>(
            B, K, T, N_Z_base, eta_Z, eta_E, T_thresh, b_bias,
            i_e_delay, hold_R_until_e_delay, inhibit_R_from, inhibit_value,
            d_q_h, d_q_r, d_W_RR_T, w_rr_max_row_sum, d_xr, d_xr_next,
            d_z_entity, d_z_rel, d_z_wr_val, d_z_deg,
            d_base_ent_z_indptr, d_ent_dz_head, d_dz_ent_next,
            d_base_wzz_indptr, d_base_wzz_cols, d_base_wzz_vals,
            d_z_dwzz_head, d_dwzz_dst, d_dwzz_val, d_dwzz_next,
            d_out_b, d_out_e, d_out_v, d_out_cnt, out_cap,
            out_min_val, out_min_inclusive, d_overflow_flags
        );
    }
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

extern "C" int launch_erz_dyn_small_batch_sum(
    int32_t B, int32_t K, int32_t T, int32_t N_Z_base,
    float eta_Z, float eta_E, float T_thresh, float b_bias,
    int32_t i_e_delay, int32_t hold_R_until_e_delay, int32_t inhibit_R_from, float inhibit_value,
    int32_t use_WRR,
    const int32_t* d_q_h, const int32_t* d_q_r,
    const float* d_W_RR_T, float w_rr_max_row_sum, float* d_xr, float* d_xr_next,
    const int32_t* d_z_entity, const int32_t* d_z_rel, const float* d_z_wr_val, const int32_t* d_z_deg,
    const int32_t* d_base_ent_z_indptr, const int32_t* d_ent_dz_head, const int32_t* d_dz_ent_next,
    const int32_t* d_base_wzz_indptr, const int32_t* d_base_wzz_cols, const float* d_base_wzz_vals,
    const int32_t* d_z_dwzz_head, const int32_t* d_dwzz_dst, const float* d_dwzz_val, const int32_t* d_dwzz_next,
    int32_t* d_out_b, int32_t* d_out_e, float* d_out_v, int32_t* d_out_cnt, int32_t out_cap,
    float out_min_val, int32_t out_min_inclusive, int32_t* d_overflow_flags
) {
    if (B <= 0) return 0;
    const int blocks = (B + kSmallWarps - 1) / kSmallWarps;
    if (use_WRR) {
        erz_dyn_small_batch_kernel<true, true><<<blocks, 256>>>(
            B, K, T, N_Z_base, eta_Z, eta_E, T_thresh, b_bias,
            i_e_delay, hold_R_until_e_delay, inhibit_R_from, inhibit_value,
            d_q_h, d_q_r, d_W_RR_T, w_rr_max_row_sum, d_xr, d_xr_next,
            d_z_entity, d_z_rel, d_z_wr_val, d_z_deg,
            d_base_ent_z_indptr, d_ent_dz_head, d_dz_ent_next,
            d_base_wzz_indptr, d_base_wzz_cols, d_base_wzz_vals,
            d_z_dwzz_head, d_dwzz_dst, d_dwzz_val, d_dwzz_next,
            d_out_b, d_out_e, d_out_v, d_out_cnt, out_cap,
            out_min_val, out_min_inclusive, d_overflow_flags
        );
    } else {
        erz_dyn_small_batch_kernel<false, true><<<blocks, 256>>>(
            B, K, T, N_Z_base, eta_Z, eta_E, T_thresh, b_bias,
            i_e_delay, hold_R_until_e_delay, inhibit_R_from, inhibit_value,
            d_q_h, d_q_r, d_W_RR_T, w_rr_max_row_sum, d_xr, d_xr_next,
            d_z_entity, d_z_rel, d_z_wr_val, d_z_deg,
            d_base_ent_z_indptr, d_ent_dz_head, d_dz_ent_next,
            d_base_wzz_indptr, d_base_wzz_cols, d_base_wzz_vals,
            d_z_dwzz_head, d_dwzz_dst, d_dwzz_val, d_dwzz_next,
            d_out_b, d_out_e, d_out_v, d_out_cnt, out_cap,
            out_min_val, out_min_inclusive, d_overflow_flags
        );
    }
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

// 2c. Block-per-query dynamic sparse-arena ERZ kernel with block-cooperative
//     heavy-z_src expansion (handles both medium cells AND mega-hubs!)
template <bool SUM_FINAL_READOUT = false>
__global__ void erz_dyn_sparse_batch_kernel(
    int32_t B,
    int32_t K,
    int32_t T,
    int32_t N_Z_base,
    uint32_t arena_cap,
    float eta_Z,
    float eta_E,
    float T_thresh,
    float b_bias,
    int32_t i_e_delay,
    int32_t hold_R_until_e_delay,
    int32_t inhibit_R_from,
    float inhibit_value,
    int32_t use_WRR,
    const int32_t* __restrict__ q_h,
    const int32_t* __restrict__ q_r,
    const float* __restrict__ W_RR_T,
    float w_rr_max_row_sum,
    const int32_t* __restrict__ z_entity,
    const int32_t* __restrict__ z_rel,
    const float* __restrict__ z_wr_val,
    const int32_t* __restrict__ z_deg,
    const int32_t* __restrict__ base_ent_z_indptr,
    const int32_t* __restrict__ ent_dz_head,
    const int32_t* __restrict__ dz_ent_next,
    const int32_t* __restrict__ base_wzz_indptr,
    const int32_t* __restrict__ base_wzz_cols,
    const float* __restrict__ base_wzz_vals,
    const int32_t* __restrict__ z_dwzz_head,
    const int32_t* __restrict__ dwzz_dst,
    const float* __restrict__ dwzz_val,
    const int32_t* __restrict__ dwzz_next,
    int32_t* __restrict__ g_xe_keys,
    float* __restrict__ g_xe_vals,
    int32_t* __restrict__ g_xe_next_keys,
    float* __restrict__ g_xe_next_vals,
    int32_t* __restrict__ g_xz_keys,
    float* __restrict__ g_xz_vals,
    int32_t* __restrict__ g_xz_next_keys,
    float* __restrict__ g_xz_next_vals,
    float* __restrict__ g_xr,
    float* __restrict__ g_xr_next,
    int32_t* __restrict__ out_b,
    int32_t* __restrict__ out_e,
    float* __restrict__ out_v,
    int32_t* __restrict__ out_cnt,
    float out_min_val,
    int32_t out_min_inclusive,
    int32_t* __restrict__ overflow_flags
) {
    const int32_t b = blockIdx.x;
    if (b >= B) return;

    const int32_t h = q_h[b];
    const int32_t r_q = q_r[b];
    bool ovf = false;
    const uint32_t mask = arena_cap - 1u;
    const size_t a_off = (size_t)b * (size_t)arena_cap;
    const size_t r_off = (size_t)b * (size_t)K;

    int32_t* xe_k = g_xe_keys + a_off;
    float*   xe_v = g_xe_vals + a_off;
    int32_t* xe_nk = g_xe_next_keys + a_off;
    float*   xe_nv = g_xe_next_vals + a_off;
    int32_t* xz_k = g_xz_keys + a_off;
    float*   xz_v = g_xz_vals + a_off;
    int32_t* xz_nk = g_xz_next_keys + a_off;
    float*   xz_nv = g_xz_next_vals + a_off;

    float* xr = g_xr + r_off;
    float* xr_n = g_xr_next + r_off;

    for (int32_t r = threadIdx.x; r < K; r += blockDim.x) xr[r] = 0.0f;

    __shared__ int32_t s_nz_c[256];
    __shared__ float   s_nz_v[256];
    __shared__ int32_t s_nz_cnt;
    __shared__ int32_t s_xr_any_nz;
    __shared__ int32_t s_heavy_z[256];
    __shared__ float   s_heavy_a[256];
    __shared__ int32_t s_heavy_cnt;
    if (threadIdx.x == 0) s_xr_any_nz = 0;
    __syncthreads();

    for (int32_t step = 1; step <= T; ++step) {
        for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
            xe_nk[i] = -1; xe_nv[i] = 0.0f;
            xz_nk[i] = -1; xz_nv[i] = 0.0f;
        }
        __syncthreads();

        if (step < T) {
            // 1a) W_ZZ @ X_Z(t) with tiled block-cooperative heavy-hub expansion
            for (uint32_t i_base = 0; i_base < arena_cap; i_base += blockDim.x) {
                if (threadIdx.x == 0) s_heavy_cnt = 0;
                __syncthreads();
                const uint32_t i = i_base + threadIdx.x;
                if (i < arena_cap) {
                    const int32_t z_src = xz_k[i];
                    if (z_src >= 0) {
                        const float act = xz_v[i];
                        if (act > 0.0f) {
                            int32_t bdeg = 0;
                            int32_t zb = 0, ze = 0;
                            if (z_src < N_Z_base) {
                                zb = base_wzz_indptr[z_src];
                                ze = base_wzz_indptr[z_src + 1];
                                bdeg = ze - zb;
                            }
                            if (bdeg >= 64) {
                                int32_t pos = atomicAdd(&s_heavy_cnt, 1);
                                s_heavy_z[pos] = z_src;
                                s_heavy_a[pos] = act;
                            } else {
                                for (int32_t p = zb; p < ze; ++p) {
                                    const float w = base_wzz_vals[p];
                                    if (w > 0.0f) {
                                        if (!ht_add_f(xz_nk, xz_nv, mask, base_wzz_cols[p], w * act)) ovf = true;
                                    }
                                }
                                int32_t de = z_dwzz_head[z_src];
                                while (de != -1) {
                                    const float w = dwzz_val[de];
                                    if (w > 0.0f) {
                                        if (!ht_add_f(xz_nk, xz_nv, mask, dwzz_dst[de], w * act)) ovf = true;
                                    }
                                    de = dwzz_next[de];
                                }
                            }
                        }
                    }
                }
                __syncthreads();
                const int32_t nh = s_heavy_cnt;
                for (int32_t hi = 0; hi < nh; ++hi) {
                    const int32_t z_src = s_heavy_z[hi];
                    const float act = s_heavy_a[hi];
                    const int32_t zb = base_wzz_indptr[z_src];
                    const int32_t ze = base_wzz_indptr[z_src + 1];
                    for (int32_t p = zb + threadIdx.x; p < ze; p += blockDim.x) {
                        const float w = base_wzz_vals[p];
                        if (w > 0.0f) {
                            if (!ht_add_f(xz_nk, xz_nv, mask, base_wzz_cols[p], w * act)) ovf = true;
                        }
                    }
                    if (threadIdx.x == 0) {
                        int32_t de = z_dwzz_head[z_src];
                        while (de != -1) {
                            const float w = dwzz_val[de];
                            if (w > 0.0f) {
                                if (!ht_add_f(xz_nk, xz_nv, mask, dwzz_dst[de], w * act)) ovf = true;
                            }
                            de = dwzz_next[de];
                        }
                    }
                }
                __syncthreads();
            }

            // 1b) b_bias
            for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
                if (xz_nk[i] >= 0 && xz_nv[i] > 0.0f) xz_nv[i] += b_bias;
            }
            __syncthreads();

            // 1c) Add ez_drive + rz_drive for cells reached through W_ZZ
            for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
                const int32_t z_id = xz_nk[i];
                if (z_id >= 0) {
                    const int32_t rz = z_rel[z_id];
                    const float r_act = xr[rz];
                    if (r_act >= T_thresh && r_act > 0.0f) xz_nv[i] += z_wr_val[z_id] * r_act;
                    const float e_act = ht_lookup_f(xe_k, xe_v, mask, z_entity[z_id]);
                    if (e_act > 0.0f) xz_nv[i] += e_act;
                }
            }
            __syncthreads();

            // 1c2) Newly reached cells from active entities in X_E(t)
            const uint32_t lim = (mask < 255u) ? (mask + 1u) : 256u;
            if (!use_WRR && eta_Z >= 1.0f) {
                const float r_q_act = xr[r_q];
                if (r_q_act >= T_thresh && r_q_act > 0.0f) {
                    for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
                        const int32_t e = xe_k[i];
                        if (e >= 0) {
                            const float e_act = xe_v[i];
                            if (e_act > 0.0f) {
                                const int32_t z_id = dyn_lookup_live_z(
                                    e, r_q, N_Z_base, base_ent_z_indptr, z_rel, z_deg, ent_dz_head, dz_ent_next
                                );
                                if (z_id >= 0) {
                                    const float rz_d = z_wr_val[z_id] * r_q_act;
                                    if (e_act + rz_d > eta_Z) {
                                        uint32_t slot = hash_i32(z_id, mask);
                                        bool placed = false;
                                        for (uint32_t p = 0; p < lim; ++p) {
                                            int32_t prev = atomicCAS(&xz_nk[slot], -1, z_id);
                                            if (prev == -1) {
                                                xz_nv[slot] = e_act + rz_d;
                                                placed = true;
                                                break;
                                            } else if (prev == z_id) {
                                                placed = true;
                                                break;
                                            }
                                            slot = (slot + 1u) & mask;
                                        }
                                        if (!placed) ovf = true;
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
                    const int32_t e = xe_k[i];
                    if (e >= 0) {
                        const float e_act = xe_v[i];
                        if (e_act > 0.0f) {
                            const int32_t zb = base_ent_z_indptr[e];
                            const int32_t ze = base_ent_z_indptr[e + 1];
                            for (int32_t z_id = zb; z_id < ze; ++z_id) {
                                if (z_deg[z_id] <= 0) continue;
                                const int32_t rz = z_rel[z_id];
                                const float r_act = xr[rz];
                                const float rz_d = (r_act >= T_thresh && r_act > 0.0f) ? (z_wr_val[z_id] * r_act) : 0.0f;
                                if (e_act + rz_d > eta_Z) {
                                    uint32_t slot = hash_i32(z_id, mask);
                                    bool placed = false;
                                    for (uint32_t p = 0; p < lim; ++p) {
                                        int32_t prev = atomicCAS(&xz_nk[slot], -1, z_id);
                                        if (prev == -1) {
                                            xz_nv[slot] = e_act + rz_d;
                                            placed = true;
                                            break;
                                        } else if (prev == z_id) {
                                            placed = true;
                                            break;
                                        }
                                        slot = (slot + 1u) & mask;
                                    }
                                    if (!placed) ovf = true;
                                }
                            }
                            int32_t d = ent_dz_head[e];
                            while (d != -1) {
                                const int32_t z_id = N_Z_base + d;
                                if (z_deg[z_id] > 0) {
                                    const int32_t rz = z_rel[z_id];
                                    const float r_act = xr[rz];
                                    const float rz_d = (r_act >= T_thresh && r_act > 0.0f) ? (z_wr_val[z_id] * r_act) : 0.0f;
                                    if (e_act + rz_d > eta_Z) {
                                        uint32_t slot = hash_i32(z_id, mask);
                                        bool placed = false;
                                        for (uint32_t p = 0; p < lim; ++p) {
                                            int32_t prev = atomicCAS(&xz_nk[slot], -1, z_id);
                                            if (prev == -1) {
                                                xz_nv[slot] = e_act + rz_d;
                                                placed = true;
                                                break;
                                            } else if (prev == z_id) {
                                                placed = true;
                                                break;
                                            }
                                            slot = (slot + 1u) & mask;
                                        }
                                        if (!placed) ovf = true;
                                    }
                                }
                                d = dz_ent_next[d];
                            }
                        }
                    }
                }
            }
            __syncthreads();

            // 1d) Apply gated_relu
            for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
                if (xz_nk[i] >= 0) {
                    float v = gated_relu_f(xz_nv[i], eta_Z);
                    if (v > 0.0f) {
                        xz_nv[i] = v;
                    } else {
                        xz_nk[i] = -1;
                        xz_nv[i] = 0.0f;
                    }
                }
            }
        }

        // (2) E(t+1)
        for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
            const int32_t z_id = xz_k[i];
            if (z_id >= 0) {
                const float z_act = xz_v[i];
                if (z_act > 0.0f) {
                    const float ro = gated_relu_f(z_act, eta_E);
                    if (ro > 0.0f) {
                        if constexpr (SUM_FINAL_READOUT) {
                            if (step == T) {
                                if (!ht_add_f(xe_nk, xe_nv, mask, z_entity[z_id], ro)) ovf = true;
                            } else {
                                if (!ht_max_f(xe_nk, xe_nv, mask, z_entity[z_id], ro)) ovf = true;
                            }
                        } else {
                            if (!ht_max_f(xe_nk, xe_nv, mask, z_entity[z_id], ro)) ovf = true;
                        }
                    }
                }
            }
        }
        __syncthreads();

        if (step == i_e_delay && threadIdx.x == 0) {
            if (!ht_add_f(xe_nk, xe_nv, mask, h, 1.0f)) ovf = true;
        }
        __syncthreads();

        if (!SUM_FINAL_READOUT || step < T) {
            for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
                if (xe_nk[i] >= 0) xe_nv[i] = clip01_f(xe_nv[i]);
            }
        }

        // (3) R(t+1)
        if (step < T) {
            const int32_t hold_limit = (i_e_delay > 1) ? i_e_delay : 1;
            const bool give_r_in = (hold_R_until_e_delay && step <= hold_limit) || (step == 1);
            const bool inhibit = (step >= inhibit_R_from);
            const float max_possible = (use_WRR && s_xr_any_nz ? w_rr_max_row_sum : 0.0f) + (give_r_in ? 1.0f : 0.0f);

            if (inhibit && max_possible <= inhibit_value) {
                for (int32_t r = threadIdx.x; r < K; r += blockDim.x) xr_n[r] = 0.0f;
                if (threadIdx.x == 0) s_xr_any_nz = 0;
            } else if (!use_WRR || !s_xr_any_nz) {
                int32_t local_nz = 0;
                for (int32_t r = threadIdx.x; r < K; r += blockDim.x) {
                    float drive = (give_r_in && r == r_q) ? 1.0f : 0.0f;
                    if (inhibit) drive -= inhibit_value;
                    float v = clip01_f(drive);
                    xr_n[r] = v;
                    if (v != 0.0f) local_nz = 1;
                }
                if (threadIdx.x == 0) s_xr_any_nz = 0;
                __syncthreads();
                if (local_nz) atomicExch(&s_xr_any_nz, 1);
            } else {
                for (int32_t r = threadIdx.x; r < K; r += blockDim.x) {
                    float drive = (give_r_in && r == r_q) ? 1.0f : 0.0f;
                    if (inhibit) drive -= inhibit_value;
                    xr_n[r] = drive;
                }
                __syncthreads();
                for (int32_t c_base = 0; c_base < K; c_base += 256) {
                    if (threadIdx.x == 0) s_nz_cnt = 0;
                    __syncthreads();
                    int32_t c = c_base + threadIdx.x;
                    if (c < K) {
                        float xc = xr[c];
                        if (xc != 0.0f) {
                            int32_t pos = atomicAdd(&s_nz_cnt, 1);
                            s_nz_c[pos] = c;
                            s_nz_v[pos] = xc;
                        }
                    }
                    __syncthreads();
                    int32_t n_act = s_nz_cnt;
                    for (int32_t k = 0; k < n_act; ++k) {
                        const float* col_ptr = W_RR_T + (size_t)s_nz_c[k] * (size_t)K;
                        const float xc = s_nz_v[k];
                        for (int32_t r = threadIdx.x; r < K; r += blockDim.x) {
                            xr_n[r] += col_ptr[r] * xc;
                        }
                    }
                    __syncthreads();
                }
                if (threadIdx.x == 0) s_xr_any_nz = 0;
                __syncthreads();
                int32_t local_nz = 0;
                for (int32_t r = threadIdx.x; r < K; r += blockDim.x) {
                    float v = clip01_f(xr_n[r]);
                    xr_n[r] = v;
                    if (v != 0.0f) local_nz = 1;
                }
                if (local_nz) atomicExch(&s_xr_any_nz, 1);
            }
        }
        __syncthreads();

        int32_t* tmp_k; float* tmp_v;
        tmp_k = xe_k; xe_k = xe_nk; xe_nk = tmp_k;
        tmp_v = xe_v; xe_v = xe_nv; xe_nv = tmp_v;
        tmp_k = xz_k; xz_k = xz_nk; xz_nk = tmp_k;
        tmp_v = xz_v; xz_v = xz_nv; xz_nv = tmp_v;
        tmp_v = xr;   xr   = xr_n;  xr_n  = tmp_v;
        __syncthreads();
    }

    if (ovf) atomicExch(&overflow_flags[b], 1);

    // Compact emission directly from final xe_k / xe_v
    for (uint32_t i = threadIdx.x; i < arena_cap; i += blockDim.x) {
        const int32_t e = xe_k[i];
        if (e >= 0 && e != h) {
            const float val = xe_v[i];
            const bool keep = out_min_inclusive ? (val >= out_min_val) : (val > out_min_val);
            if (keep) {
                const int32_t pos = atomicAdd(out_cnt, 1);
                out_b[pos] = b;
                out_e[pos] = e;
                out_v[pos] = val;
            }
        }
    }
}

extern "C" int launch_erz_dyn_sparse_batch(
    int32_t B, int32_t K, int32_t T, int32_t N_Z_base, uint32_t arena_cap,
    float eta_Z, float eta_E, float T_thresh, float b_bias,
    int32_t i_e_delay, int32_t hold_R_until_e_delay, int32_t inhibit_R_from, float inhibit_value,
    int32_t use_WRR,
    const int32_t* d_q_h, const int32_t* d_q_r,
    const float* d_W_RR_T, float w_rr_max_row_sum,
    const int32_t* d_z_entity, const int32_t* d_z_rel, const float* d_z_wr_val, const int32_t* d_z_deg,
    const int32_t* d_base_ent_z_indptr, const int32_t* d_ent_dz_head, const int32_t* d_dz_ent_next,
    const int32_t* d_base_wzz_indptr, const int32_t* d_base_wzz_cols, const float* d_base_wzz_vals,
    const int32_t* d_z_dwzz_head, const int32_t* d_dwzz_dst, const float* d_dwzz_val, const int32_t* d_dwzz_next,
    int32_t* d_xe_k, float* d_xe_v, int32_t* d_xe_nk, float* d_xe_nv,
    int32_t* d_xz_k, float* d_xz_v, int32_t* d_xz_nk, float* d_xz_nv,
    float* d_xr, float* d_xr_n,
    int32_t* d_out_b, int32_t* d_out_e, float* d_out_v, int32_t* d_out_cnt,
    float out_min_val, int32_t out_min_inclusive, int32_t* d_overflow_flags
) {
    if (B <= 0) return 0;
    erz_dyn_sparse_batch_kernel<false><<<B, 256>>>(
        B, K, T, N_Z_base, arena_cap,
        eta_Z, eta_E, T_thresh, b_bias,
        i_e_delay, hold_R_until_e_delay, inhibit_R_from, inhibit_value, use_WRR,
        d_q_h, d_q_r, d_W_RR_T, w_rr_max_row_sum,
        d_z_entity, d_z_rel, d_z_wr_val, d_z_deg,
        d_base_ent_z_indptr, d_ent_dz_head, d_dz_ent_next,
        d_base_wzz_indptr, d_base_wzz_cols, d_base_wzz_vals,
        d_z_dwzz_head, d_dwzz_dst, d_dwzz_val, d_dwzz_next,
        d_xe_k, d_xe_v, d_xe_nk, d_xe_nv,
        d_xz_k, d_xz_v, d_xz_nk, d_xz_nv,
        d_xr, d_xr_n,
        d_out_b, d_out_e, d_out_v, d_out_cnt,
        out_min_val, out_min_inclusive, d_overflow_flags
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

extern "C" int launch_erz_dyn_sparse_batch_sum(
    int32_t B, int32_t K, int32_t T, int32_t N_Z_base, uint32_t arena_cap,
    float eta_Z, float eta_E, float T_thresh, float b_bias,
    int32_t i_e_delay, int32_t hold_R_until_e_delay, int32_t inhibit_R_from, float inhibit_value,
    int32_t use_WRR,
    const int32_t* d_q_h, const int32_t* d_q_r,
    const float* d_W_RR_T, float w_rr_max_row_sum,
    const int32_t* d_z_entity, const int32_t* d_z_rel, const float* d_z_wr_val, const int32_t* d_z_deg,
    const int32_t* d_base_ent_z_indptr, const int32_t* d_ent_dz_head, const int32_t* d_dz_ent_next,
    const int32_t* d_base_wzz_indptr, const int32_t* d_base_wzz_cols, const float* d_base_wzz_vals,
    const int32_t* d_z_dwzz_head, const int32_t* d_dwzz_dst, const float* d_dwzz_val, const int32_t* d_dwzz_next,
    int32_t* d_xe_k, float* d_xe_v, int32_t* d_xe_nk, float* d_xe_nv,
    int32_t* d_xz_k, float* d_xz_v, int32_t* d_xz_nk, float* d_xz_nv,
    float* d_xr, float* d_xr_n,
    int32_t* d_out_b, int32_t* d_out_e, float* d_out_v, int32_t* d_out_cnt,
    float out_min_val, int32_t out_min_inclusive, int32_t* d_overflow_flags
) {
    if (B <= 0) return 0;
    erz_dyn_sparse_batch_kernel<true><<<B, 256>>>(
        B, K, T, N_Z_base, arena_cap,
        eta_Z, eta_E, T_thresh, b_bias,
        i_e_delay, hold_R_until_e_delay, inhibit_R_from, inhibit_value, use_WRR,
        d_q_h, d_q_r, d_W_RR_T, w_rr_max_row_sum,
        d_z_entity, d_z_rel, d_z_wr_val, d_z_deg,
        d_base_ent_z_indptr, d_ent_dz_head, d_dz_ent_next,
        d_base_wzz_indptr, d_base_wzz_cols, d_base_wzz_vals,
        d_z_dwzz_head, d_dwzz_dst, d_dwzz_val, d_dwzz_next,
        d_xe_k, d_xe_v, d_xe_nk, d_xe_nv,
        d_xz_k, d_xz_v, d_xz_nk, d_xz_nv,
        d_xr, d_xr_n,
        d_out_b, d_out_e, d_out_v, d_out_cnt,
        out_min_val, out_min_inclusive, d_overflow_flags
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

// Helper for exact compacted-CSR hub fallback: adds delta W_ZZ @ X_Z into zz_base
__global__ void dyn_dwzz_spmm_add_kernel(
    int32_t n_delta_edges,
    int32_t B,
    const int32_t* __restrict__ dwzz_src,
    const int32_t* __restrict__ dwzz_dst,
    const float* __restrict__ dwzz_val,
    const float* __restrict__ X_Z,    // (N_Z_total, B)
    float* __restrict__ zz_base       // (N_Z_total, B)
) {
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t tot = n_delta_edges * B;
    if (idx >= tot) return;
    const int32_t e = idx / B;
    const int32_t b = idx % B;
    const float w = dwzz_val[e];
    if (w <= 0.0f) return;
    const float act = X_Z[(size_t)dwzz_src[e] * (size_t)B + (size_t)b];
    if (act != 0.0f) {
        atomicAdd(&zz_base[(size_t)dwzz_dst[e] * (size_t)B + (size_t)b], w * act);
    }
}

extern "C" int launch_dyn_dwzz_spmm_add(
    int32_t n_delta_edges, int32_t B,
    const int32_t* d_dwzz_src, const int32_t* d_dwzz_dst, const float* d_dwzz_val,
    const float* d_X_Z, float* d_zz_base
) {
    if (n_delta_edges <= 0 || B <= 0) return 0;
    const int32_t tot = n_delta_edges * B;
    const int threads = 256;
    const int blocks = (tot + threads - 1) / threads;
    dyn_dwzz_spmm_add_kernel<<<blocks, threads>>>(
        n_delta_edges, B, d_dwzz_src, d_dwzz_dst, d_dwzz_val, d_X_Z, d_zz_base
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

// ============================================================================
// 3. DynamicAdj (Base CSR + Delta Chain) Primitives
// ============================================================================
struct DynAdjView {
    const int32_t* indptr;
    const int32_t* cols;
    const int32_t* rel_indptr;
    int32_t*       rels;       // >=0 live, <0 (~r) tombstoned
    int32_t*       d_head;
    int32_t*       d_v;
    int32_t*       d_r;        // >=0 live, <0 (~r) tombstoned
    int32_t*       d_next;
    int32_t*       d_cnt;
    int32_t        delta_cap;
};

__device__ __forceinline__ bool dyn_adj_contains(
    const DynAdjView& A, int32_t u, int32_t r, int32_t v
) {
    const int32_t sb = A.indptr[u];
    const int32_t se = A.indptr[u + 1];
    if (sb < se) {
        const int32_t pos = bsearch_i32(A.cols + sb, se - sb, v);
        if (pos >= 0) {
            const int32_t slot = sb + pos;
            const int32_t rb = A.rel_indptr[slot];
            const int32_t re = A.rel_indptr[slot + 1];
            for (int32_t p = rb; p < re; ++p) {
                if (A.rels[p] == r) return true;
            }
        }
    }
    int32_t e = A.d_head[u];
    while (e != -1) {
        if (A.d_v[e] == v && A.d_r[e] == r) return true;
        e = A.d_next[e];
    }
    return false;
}

__device__ bool dyn_adj_set_edge(
    const DynAdjView& A, int32_t u, int32_t r, int32_t v, bool is_insert, int32_t* err
) {
    const int32_t sb = A.indptr[u];
    const int32_t se = A.indptr[u + 1];
    if (sb < se) {
        const int32_t pos = bsearch_i32(A.cols + sb, se - sb, v);
        if (pos >= 0) {
            const int32_t slot = sb + pos;
            const int32_t rb = A.rel_indptr[slot];
            const int32_t re = A.rel_indptr[slot + 1];
            for (int32_t p = rb; p < re; ++p) {
                const int32_t cur = A.rels[p];
                const int32_t orig = (cur >= 0) ? cur : (~cur);
                if (orig == r) {
                    const bool was_live = (cur >= 0);
                    if (is_insert && !was_live) {
                        A.rels[p] = r;
                        return true;
                    }
                    if (!is_insert && was_live) {
                        A.rels[p] = ~r;
                        return true;
                    }
                    return false;
                }
            }
        }
    }
    int32_t e = A.d_head[u];
    while (e != -1) {
        if (A.d_v[e] == v) {
            const int32_t cur = A.d_r[e];
            const int32_t orig = (cur >= 0) ? cur : (~cur);
            if (orig == r) {
                const bool was_live = (cur >= 0);
                if (is_insert && !was_live) {
                    A.d_r[e] = r;
                    return true;
                }
                if (!is_insert && was_live) {
                    A.d_r[e] = ~r;
                    return true;
                }
                return false;
            }
        }
        e = A.d_next[e];
    }
    if (is_insert) {
        const int32_t slot = *A.d_cnt;
        if (slot >= A.delta_cap) {
            *err = 1;
            return false;
        }
        *A.d_cnt = slot + 1;
        A.d_v[slot] = v;
        A.d_r[slot] = r;
        A.d_next[slot] = A.d_head[u];
        A.d_head[u] = slot;
        return true;
    }
    return false;
}

__global__ void dyn_adj_apply_edge_kernel(
    int32_t u, int32_t r, int32_t v, int32_t is_insert,
    const int32_t* indptr, const int32_t* cols, const int32_t* rel_indptr, int32_t* rels,
    int32_t* d_head, int32_t* d_v, int32_t* d_r, int32_t* d_next, int32_t* d_cnt, int32_t delta_cap,
    // Optional G_erz_ur live_deg + alive sync (pass nullptr for RP_out / RP_in!)
    const int32_t* ur_indptr, const int32_t* ur_ids, const int32_t* ur_tgt_indptr, const int32_t* ur_tgts,
    uint8_t* ur_alive, int32_t* ur_live_deg,
    int32_t* ur_deg_dhead, int32_t* ur_deg_dr, int32_t* ur_deg_dval, int32_t* ur_deg_dnext,
    int32_t* ur_deg_dcnt, int32_t ur_deg_dcap,
    int32_t* d_err
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    *d_err = 0;
    DynAdjView A{indptr, cols, rel_indptr, rels, d_head, d_v, d_r, d_next, d_cnt, delta_cap};
    const bool ins = (is_insert != 0);
    const bool changed = dyn_adj_set_edge(A, u, r, v, ins, d_err);
    if (*d_err != 0 || !changed || ur_indptr == nullptr) return;

    const int32_t rb = ur_indptr[u];
    const int32_t re = ur_indptr[u + 1];
    const int32_t pos = (rb < re) ? bsearch_i32(ur_ids + rb, re - rb, r) : -1;
    if (pos >= 0) {
        const int32_t slot = rb + pos;
        const int32_t tb = ur_tgt_indptr[slot];
        const int32_t te = ur_tgt_indptr[slot + 1];
        if (tb < te && ur_alive != nullptr) {
            const int32_t tpos = bsearch_i32(ur_tgts + tb, te - tb, v);
            if (tpos >= 0) {
                ur_alive[tb + tpos] = ins ? (uint8_t)1 : (uint8_t)0;
            }
        }
        ur_live_deg[slot] += ins ? 1 : -1;
    } else {
        int32_t nd = ur_deg_dhead[u];
        while (nd != -1) {
            if (ur_deg_dr[nd] == r) {
                ur_deg_dval[nd] += ins ? 1 : -1;
                return;
            }
            nd = ur_deg_dnext[nd];
        }
        if (ins) {
            const int32_t slot = *ur_deg_dcnt;
            if (slot >= ur_deg_dcap) {
                *d_err = 2;
                return;
            }
            *ur_deg_dcnt = slot + 1;
            ur_deg_dr[slot] = r;
            ur_deg_dval[slot] = 1;
            ur_deg_dnext[slot] = ur_deg_dhead[u];
            ur_deg_dhead[u] = slot;
        }
    }
}

extern "C" int launch_dyn_adj_apply_edge(
    int32_t u, int32_t r, int32_t v, int32_t is_insert,
    const int32_t* d_indptr, const int32_t* d_cols, const int32_t* d_rel_indptr, int32_t* d_rels,
    int32_t* d_dhead, int32_t* d_dv, int32_t* d_dr, int32_t* d_dnext, int32_t* d_dcnt, int32_t delta_cap,
    const int32_t* d_ur_indptr, const int32_t* d_ur_ids, const int32_t* d_ur_tgt_indptr, const int32_t* d_ur_tgts,
    uint8_t* d_ur_alive, int32_t* d_ur_live_deg,
    int32_t* d_ur_deg_dhead, int32_t* d_ur_deg_dr, int32_t* d_ur_deg_dval, int32_t* d_ur_deg_dnext,
    int32_t* d_ur_deg_dcnt, int32_t ur_deg_dcap,
    int32_t* d_err
) {
    dyn_adj_apply_edge_kernel<<<1, 1>>>(
        u, r, v, is_insert,
        d_indptr, d_cols, d_rel_indptr, d_rels,
        d_dhead, d_dv, d_dr, d_dnext, d_dcnt, delta_cap,
        d_ur_indptr, d_ur_ids, d_ur_tgt_indptr, d_ur_tgts,
        d_ur_alive, d_ur_live_deg,
        d_ur_deg_dhead, d_ur_deg_dr, d_ur_deg_dval, d_ur_deg_dnext,
        d_ur_deg_dcnt, ur_deg_dcap,
        d_err
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

// ============================================================================
// 4. Local Faithful Inverse-R Z->Z Return-Hop Diff Kernel (O(d(z_t)))
//    Runs literal return-hop neural equations ONLY on the affected inverse
//    Z-cells (e.g. z_t = (t, r+M)), diffs against RP_out on GPU, and emits
//    ONLY the changed return paths (d_came / d_gone)!
// ============================================================================
__global__ void return_hop_local_diff_kernel(
    int32_t n_zt,
    const int32_t* __restrict__ z_tails,
    int32_t N_Z_base,
    int32_t M,
    float eta_Z,
    float T_thresh,
    float b_bias,
    float C_act_thresh,
    const int32_t* __restrict__ z_entity,
    const int32_t* __restrict__ z_rel,
    const float* __restrict__ z_wr_val,
    const int32_t* __restrict__ z_deg,
    const int32_t* __restrict__ base_wzz_indptr,
    const int32_t* __restrict__ base_wzz_cols,
    const float* __restrict__ base_wzz_vals,
    const int32_t* __restrict__ z_dwzz_head,
    const int32_t* __restrict__ dwzz_dst,
    const float* __restrict__ dwzz_val,
    const int32_t* __restrict__ dwzz_next,
    // RP_out view (old state before committing return-path delta)
    const int32_t* __restrict__ rp_indptr,
    const int32_t* __restrict__ rp_cols,
    const int32_t* __restrict__ rp_rel_indptr,
    int32_t* __restrict__ rp_rels,
    int32_t* __restrict__ rp_dhead,
    int32_t* __restrict__ rp_dv,
    int32_t* __restrict__ rp_dr,
    int32_t* __restrict__ rp_dnext,
    int32_t* __restrict__ rp_dcnt,
    int32_t rp_dcap,
    // Output diffs
    int32_t* __restrict__ came_h,
    int32_t* __restrict__ came_rk,
    int32_t* __restrict__ came_t,
    int32_t* __restrict__ came_cnt,
    int32_t* __restrict__ gone_h,
    int32_t* __restrict__ gone_rk,
    int32_t* __restrict__ gone_t,
    int32_t* __restrict__ gone_cnt,
    int32_t max_out
) {
    const int32_t bi = blockIdx.x;
    if (bi >= n_zt) return;
    const int32_t z_tail = z_tails[bi];
    if (z_tail < 0) return;

    const int32_t r_inv = z_rel[z_tail];
    if (r_inv < M) return;
    const int32_t t = z_entity[z_tail];
    const float r_in = (1.0f >= T_thresh) ? 1.0f : 0.0f;
    const float x_z_tail = (z_deg[z_tail] > 0) ? gated_relu_f(1.0f + z_wr_val[z_tail] * r_in, eta_Z) : 0.0f;

    DynAdjView RP{rp_indptr, rp_cols, rp_rel_indptr, rp_rels, rp_dhead, rp_dv, rp_dr, rp_dnext, rp_dcnt, rp_dcap};

    auto eval_edge = [&](int32_t z_ret, float w) {
        const int32_t h = z_entity[z_ret];
        const int32_t rk = z_rel[z_ret];
        if (h == t || rk >= M) return;
        bool now_fires = false;
        if (x_z_tail > 0.0f && w > 0.0f && z_deg[z_ret] > 0) {
            const float zz_base = w * x_z_tail;
            const float zz_drive = zz_base + ((zz_base > 0.0f) ? b_bias : 0.0f);
            const float x_z_ret = gated_relu_f(zz_drive, eta_Z);
            if (x_z_ret > 0.0f) {
                const float x_r_read = clip01_f(z_wr_val[z_ret] * x_z_ret);
                if (x_r_read >= C_act_thresh && x_r_read > 0.0f) {
                    now_fires = true;
                }
            }
        }
        const bool was_in = dyn_adj_contains(RP, h, rk, t);
        if (now_fires && !was_in) {
            const int32_t pos = atomicAdd(came_cnt, 1);
            if (pos < max_out) {
                came_h[pos] = h;
                came_rk[pos] = rk;
                came_t[pos] = t;
            }
        } else if (!now_fires && was_in) {
            const int32_t pos = atomicAdd(gone_cnt, 1);
            if (pos < max_out) {
                gone_h[pos] = h;
                gone_rk[pos] = rk;
                gone_t[pos] = t;
            }
        }
    };

    // Base W_ZZ synapses of z_tail (including tombstoned w==0 to catch deletions!)
    if (z_tail < N_Z_base) {
        const int32_t zb = base_wzz_indptr[z_tail];
        const int32_t ze = base_wzz_indptr[z_tail + 1];
        for (int32_t p = zb + threadIdx.x; p < ze; p += blockDim.x) {
            eval_edge(base_wzz_cols[p], base_wzz_vals[p]);
        }
    }
    // Delta W_ZZ synapses of z_tail (including tombstoned w==0!)
    if (threadIdx.x == 0) {
        int32_t de = z_dwzz_head[z_tail];
        while (de != -1) {
            eval_edge(dwzz_dst[de], dwzz_val[de]);
            de = dwzz_next[de];
        }
    }
}

extern "C" int launch_return_hop_local_diff(
    int32_t n_zt, const int32_t* d_z_tails, int32_t N_Z_base, int32_t M,
    float eta_Z, float T_thresh, float b_bias, float C_act_thresh,
    const int32_t* d_z_entity, const int32_t* d_z_rel, const float* d_z_wr_val, const int32_t* d_z_deg,
    const int32_t* d_base_wzz_indptr, const int32_t* d_base_wzz_cols, const float* d_base_wzz_vals,
    const int32_t* d_z_dwzz_head, const int32_t* d_dwzz_dst, const float* d_dwzz_val, const int32_t* d_dwzz_next,
    const int32_t* d_rp_indptr, const int32_t* d_rp_cols, const int32_t* d_rp_rel_indptr, int32_t* d_rp_rels,
    int32_t* d_rp_dhead, int32_t* d_rp_dv, int32_t* d_rp_dr, int32_t* d_rp_dnext, int32_t* d_rp_dcnt, int32_t rp_dcap,
    int32_t* d_came_h, int32_t* d_came_rk, int32_t* d_came_t, int32_t* d_came_cnt,
    int32_t* d_gone_h, int32_t* d_gone_rk, int32_t* d_gone_t, int32_t* d_gone_cnt,
    int32_t max_out
) {
    if (n_zt <= 0) return 0;
    return_hop_local_diff_kernel<<<n_zt, 256>>>(
        n_zt, d_z_tails, N_Z_base, M, eta_Z, T_thresh, b_bias, C_act_thresh,
        d_z_entity, d_z_rel, d_z_wr_val, d_z_deg,
        d_base_wzz_indptr, d_base_wzz_cols, d_base_wzz_vals,
        d_z_dwzz_head, d_dwzz_dst, d_dwzz_val, d_dwzz_next,
        d_rp_indptr, d_rp_cols, d_rp_rel_indptr, d_rp_rels,
        d_rp_dhead, d_rp_dv, d_rp_dr, d_rp_dnext, d_rp_dcnt, rp_dcap,
        d_came_h, d_came_rk, d_came_t, d_came_cnt,
        d_gone_h, d_gone_rk, d_gone_t, d_gone_cnt, max_out
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

// ============================================================================
// 5. GPU ERZ Readout Diff Kernels (before vs after -> Delta+ / Delta-)
// ============================================================================
__global__ void erz_diff_plus_kernel(
    int32_t n_rec,
    const int32_t* __restrict__ q_h,
    const int32_t* __restrict__ q_r,
    const int32_t* __restrict__ out_b,
    const int32_t* __restrict__ out_e,
    const int32_t* __restrict__ g_indptr,
    const int32_t* __restrict__ g_cols,
    const int32_t* __restrict__ g_rel_indptr,
    int32_t* __restrict__ g_rels,
    int32_t* __restrict__ g_dhead,
    int32_t* __restrict__ g_dv,
    int32_t* __restrict__ g_dr,
    int32_t* __restrict__ g_dnext,
    int32_t* __restrict__ g_dcnt,
    int32_t g_dcap,
    int32_t* __restrict__ plus_u,
    int32_t* __restrict__ plus_r,
    int32_t* __restrict__ plus_v,
    int32_t* __restrict__ plus_cnt,
    int32_t max_out
) {
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rec) return;
    const int32_t b = out_b[idx];
    const int32_t u = q_h[b];
    const int32_t r = q_r[b];
    const int32_t v = out_e[idx];
    DynAdjView G{g_indptr, g_cols, g_rel_indptr, g_rels, g_dhead, g_dv, g_dr, g_dnext, g_dcnt, g_dcap};
    if (!dyn_adj_contains(G, u, r, v)) {
        const int32_t pos = atomicAdd(plus_cnt, 1);
        if (pos < max_out) {
            plus_u[pos] = u;
            plus_r[pos] = r;
            plus_v[pos] = v;
        }
    }
}

extern "C" int launch_erz_diff_plus(
    int32_t n_rec,
    const int32_t* d_q_h, const int32_t* d_q_r, const int32_t* d_out_b, const int32_t* d_out_e,
    const int32_t* d_g_indptr, const int32_t* d_g_cols, const int32_t* d_g_rel_indptr, int32_t* d_g_rels,
    int32_t* d_g_dhead, int32_t* d_g_dv, int32_t* d_g_dr, int32_t* d_g_dnext, int32_t* d_g_dcnt, int32_t g_dcap,
    int32_t* d_plus_u, int32_t* d_plus_r, int32_t* d_plus_v, int32_t* d_plus_cnt, int32_t max_out
) {
    if (n_rec <= 0) return 0;
    const int threads = 256;
    const int blocks = (n_rec + threads - 1) / threads;
    erz_diff_plus_kernel<<<blocks, threads>>>(
        n_rec, d_q_h, d_q_r, d_out_b, d_out_e,
        d_g_indptr, d_g_cols, d_g_rel_indptr, d_g_rels,
        d_g_dhead, d_g_dv, d_g_dr, d_g_dnext, d_g_dcnt, g_dcap,
        d_plus_u, d_plus_r, d_plus_v, d_plus_cnt, max_out
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

__global__ void erz_diff_minus_kernel(
    int32_t n_aff,
    const int32_t* __restrict__ aff_u,
    const int32_t* __restrict__ aff_r,
    const int32_t* __restrict__ after_indptr, // n_aff + 1
    const int32_t* __restrict__ after_v,      // sorted per cell
    const int32_t* __restrict__ ur_indptr,
    const int32_t* __restrict__ ur_ids,
    const int32_t* __restrict__ ur_tgt_indptr,
    const int32_t* __restrict__ ur_tgts,
    const uint8_t* __restrict__ ur_alive,
    const int32_t* __restrict__ g_dhead,
    const int32_t* __restrict__ g_dv,
    const int32_t* __restrict__ g_dr,
    const int32_t* __restrict__ g_dnext,
    int32_t* __restrict__ minus_u,
    int32_t* __restrict__ minus_r,
    int32_t* __restrict__ minus_v,
    int32_t* __restrict__ minus_cnt,
    int32_t max_out
) {
    const int32_t c = blockIdx.x;
    if (c >= n_aff) return;
    const int32_t u = aff_u[c];
    const int32_t r = aff_r[c];
    const int32_t ab = after_indptr[c];
    const int32_t ae = after_indptr[c + 1];
    const int32_t alen = ae - ab;

    // 1. Base targets of (u, r)
    const int32_t rb = ur_indptr[u];
    const int32_t re = ur_indptr[u + 1];
    if (rb < re) {
        const int32_t pos = bsearch_i32(ur_ids + rb, re - rb, r);
        if (pos >= 0) {
            const int32_t slot = rb + pos;
            const int32_t tb = ur_tgt_indptr[slot];
            const int32_t te = ur_tgt_indptr[slot + 1];
            for (int32_t i = tb + threadIdx.x; i < te; i += blockDim.x) {
                if (ur_alive[i] != 0) {
                    const int32_t v = ur_tgts[i];
                    if (alen == 0 || bsearch_i32(after_v + ab, alen, v) < 0) {
                        const int32_t out_p = atomicAdd(minus_cnt, 1);
                        if (out_p < max_out) {
                            minus_u[out_p] = u;
                            minus_r[out_p] = r;
                            minus_v[out_p] = v;
                        }
                    }
                }
            }
        }
    }
    // 2. Delta targets of (u, r)
    if (threadIdx.x == 0) {
        int32_t de = g_dhead[u];
        while (de != -1) {
            if (g_dr[de] == r) {
                const int32_t v = g_dv[de];
                if (alen == 0 || bsearch_i32(after_v + ab, alen, v) < 0) {
                    const int32_t out_p = atomicAdd(minus_cnt, 1);
                    if (out_p < max_out) {
                        minus_u[out_p] = u;
                        minus_r[out_p] = r;
                        minus_v[out_p] = v;
                    }
                }
            }
            de = g_dnext[de];
        }
    }
}

extern "C" int launch_erz_diff_minus(
    int32_t n_aff,
    const int32_t* d_aff_u, const int32_t* d_aff_r,
    const int32_t* d_after_indptr, const int32_t* d_after_v,
    const int32_t* d_ur_indptr, const int32_t* d_ur_ids, const int32_t* d_ur_tgt_indptr,
    const int32_t* d_ur_tgts, const uint8_t* d_ur_alive,
    const int32_t* d_g_dhead, const int32_t* d_g_dv, const int32_t* d_g_dr, const int32_t* d_g_dnext,
    int32_t* d_minus_u, int32_t* d_minus_r, int32_t* d_minus_v, int32_t* d_minus_cnt, int32_t max_out
) {
    if (n_aff <= 0) return 0;
    erz_diff_minus_kernel<<<n_aff, 256>>>(
        n_aff, d_aff_u, d_aff_r, d_after_indptr, d_after_v,
        d_ur_indptr, d_ur_ids, d_ur_tgt_indptr, d_ur_tgts, d_ur_alive,
        d_g_dhead, d_g_dv, d_g_dr, d_g_dnext,
        d_minus_u, d_minus_r, d_minus_v, d_minus_cnt, max_out
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

// ============================================================================
// 6. GPU O(K) Support Delta Kernel + GPU Parallel Smaller-Side Triangle Kernel
// ============================================================================
__device__ __forceinline__ void mark_pair_touched(
    int32_t pair_idx, int32_t* mark_arr, int32_t* list_arr, int32_t* cnt_ptr
) {
    if (atomicExch(&mark_arr[pair_idx], 1) == 0) {
        const int32_t pos = atomicAdd(cnt_ptr, 1);
        list_arr[pos] = pair_idx;
    }
}

__global__ void stage_transition_support_kernel(
    int32_t u,
    int32_t ri,
    int32_t x,
    int32_t sign,
    int32_t M,
    int32_t K,
    int32_t is_symmetric,
    // G_out view + ur_deg
    const int32_t* __restrict__ go_indptr,
    const int32_t* __restrict__ go_cols,
    const int32_t* __restrict__ go_rel_indptr,
    int32_t* __restrict__ go_rels,
    int32_t* __restrict__ go_dhead,
    int32_t* __restrict__ go_dv,
    int32_t* __restrict__ go_dr,
    int32_t* __restrict__ go_dnext,
    int32_t* __restrict__ go_dcnt,
    int32_t go_dcap,
    const int32_t* __restrict__ go_ur_indptr,
    const int32_t* __restrict__ go_ur_ids,
    const int32_t* __restrict__ go_ur_live_deg,
    const int32_t* __restrict__ go_ur_deg_dhead,
    const int32_t* __restrict__ go_ur_deg_dr,
    const int32_t* __restrict__ go_ur_deg_dval,
    const int32_t* __restrict__ go_ur_deg_dnext,
    // G_in view + ur_deg (ignored when is_symmetric != 0)
    const int32_t* __restrict__ gi_indptr,
    const int32_t* __restrict__ gi_cols,
    const int32_t* __restrict__ gi_rel_indptr,
    int32_t* __restrict__ gi_rels,
    int32_t* __restrict__ gi_dhead,
    int32_t* __restrict__ gi_dv,
    int32_t* __restrict__ gi_dr,
    int32_t* __restrict__ gi_dnext,
    int32_t* __restrict__ gi_dcnt,
    int32_t gi_dcap,
    const int32_t* __restrict__ gi_ur_indptr,
    const int32_t* __restrict__ gi_ur_ids,
    const int32_t* __restrict__ gi_ur_live_deg,
    const int32_t* __restrict__ gi_ur_deg_dhead,
    const int32_t* __restrict__ gi_ur_deg_dr,
    const int32_t* __restrict__ gi_ur_deg_dval,
    const int32_t* __restrict__ gi_ur_deg_dnext,
    // C_support + dirty pair trackers
    int64_t* __restrict__ C_support,
    int32_t* __restrict__ sup_pair_mark,
    int32_t* __restrict__ sup_pairs,
    int32_t* __restrict__ sup_pair_cnt,
    int32_t* __restrict__ all_pair_mark,
    int32_t* __restrict__ all_pairs,
    int32_t* __restrict__ all_pair_cnt
) {
    if (blockIdx.x == 0) {
        // First hop: (u, ri, x) -> (x, rj, v), v != u
        DynAdjView Gout{go_indptr, go_cols, go_rel_indptr, go_rels, go_dhead, go_dv, go_dr, go_dnext, go_dcnt, go_dcap};
        const int32_t rb = go_ur_indptr[x];
        const int32_t re = go_ur_indptr[x + 1];
        for (int32_t s = rb + threadIdx.x; s < re; s += blockDim.x) {
            const int32_t deg = go_ur_live_deg[s];
            if (deg <= 0) continue;
            const int32_t rj = go_ur_ids[s];
            const int32_t back = dyn_adj_contains(Gout, x, rj, u) ? 1 : 0;
            const int64_t delta = (int64_t)sign * (int64_t)(deg - back);
            if (delta != 0) {
                const int32_t pidx = ri * K + rj;
                atomicAdd_i64(&C_support[pidx], delta);
                mark_pair_touched(pidx, sup_pair_mark, sup_pairs, sup_pair_cnt);
                mark_pair_touched(pidx, all_pair_mark, all_pairs, all_pair_cnt);
            }
        }
        if (threadIdx.x == 0) {
            int32_t nd = go_ur_deg_dhead[x];
            while (nd != -1) {
                const int32_t deg = go_ur_deg_dval[nd];
                if (deg > 0) {
                    const int32_t rj = go_ur_deg_dr[nd];
                    const int32_t back = dyn_adj_contains(Gout, x, rj, u) ? 1 : 0;
                    const int64_t delta = (int64_t)sign * (int64_t)(deg - back);
                    if (delta != 0) {
                        const int32_t pidx = ri * K + rj;
                        atomicAdd_i64(&C_support[pidx], delta);
                        mark_pair_touched(pidx, sup_pair_mark, sup_pairs, sup_pair_cnt);
                        mark_pair_touched(pidx, all_pair_mark, all_pairs, all_pair_cnt);
                    }
                }
                nd = go_ur_deg_dnext[nd];
            }
        }
    } else if (blockIdx.x == 1) {
        // Second hop: (w, rw, u) -> (u, ri, x), w != x
        if (is_symmetric) {
            // (w, rw, u) in G <=> (u, inv(rw), w) in G_out!
            DynAdjView Gout{go_indptr, go_cols, go_rel_indptr, go_rels, go_dhead, go_dv, go_dr, go_dnext, go_dcnt, go_dcap};
            const int32_t rb = go_ur_indptr[u];
            const int32_t re = go_ur_indptr[u + 1];
            for (int32_t s = rb + threadIdx.x; s < re; s += blockDim.x) {
                const int32_t deg = go_ur_live_deg[s];
                if (deg <= 0) continue;
                const int32_t r_inv = go_ur_ids[s];
                const int32_t rw = inv_rel_i32(r_inv, M);
                const int32_t back = dyn_adj_contains(Gout, u, r_inv, x) ? 1 : 0;
                const int64_t delta = (int64_t)sign * (int64_t)(deg - back);
                if (delta != 0) {
                    const int32_t pidx = rw * K + ri;
                    atomicAdd_i64(&C_support[pidx], delta);
                    mark_pair_touched(pidx, sup_pair_mark, sup_pairs, sup_pair_cnt);
                    mark_pair_touched(pidx, all_pair_mark, all_pairs, all_pair_cnt);
                }
            }
            if (threadIdx.x == 0) {
                int32_t nd = go_ur_deg_dhead[u];
                while (nd != -1) {
                    const int32_t deg = go_ur_deg_dval[nd];
                    if (deg > 0) {
                        const int32_t r_inv = go_ur_deg_dr[nd];
                        const int32_t rw = inv_rel_i32(r_inv, M);
                        const int32_t back = dyn_adj_contains(Gout, u, r_inv, x) ? 1 : 0;
                        const int64_t delta = (int64_t)sign * (int64_t)(deg - back);
                        if (delta != 0) {
                            const int32_t pidx = rw * K + ri;
                            atomicAdd_i64(&C_support[pidx], delta);
                            mark_pair_touched(pidx, sup_pair_mark, sup_pairs, sup_pair_cnt);
                            mark_pair_touched(pidx, all_pair_mark, all_pairs, all_pair_cnt);
                        }
                    }
                    nd = go_ur_deg_dnext[nd];
                }
            }
        } else {
            DynAdjView Gin{gi_indptr, gi_cols, gi_rel_indptr, gi_rels, gi_dhead, gi_dv, gi_dr, gi_dnext, gi_dcnt, gi_dcap};
            const int32_t rb = gi_ur_indptr[u];
            const int32_t re = gi_ur_indptr[u + 1];
            for (int32_t s = rb + threadIdx.x; s < re; s += blockDim.x) {
                const int32_t deg = gi_ur_live_deg[s];
                if (deg <= 0) continue;
                const int32_t rw = gi_ur_ids[s];
                const int32_t back = dyn_adj_contains(Gin, u, rw, x) ? 1 : 0;
                const int64_t delta = (int64_t)sign * (int64_t)(deg - back);
                if (delta != 0) {
                    const int32_t pidx = rw * K + ri;
                    atomicAdd_i64(&C_support[pidx], delta);
                    mark_pair_touched(pidx, sup_pair_mark, sup_pairs, sup_pair_cnt);
                    mark_pair_touched(pidx, all_pair_mark, all_pairs, all_pair_cnt);
                }
            }
            if (threadIdx.x == 0) {
                int32_t nd = gi_ur_deg_dhead[u];
                while (nd != -1) {
                    const int32_t deg = gi_ur_deg_dval[nd];
                    if (deg > 0) {
                        const int32_t rw = gi_ur_deg_dr[nd];
                        const int32_t back = dyn_adj_contains(Gin, u, rw, x) ? 1 : 0;
                        const int64_t delta = (int64_t)sign * (int64_t)(deg - back);
                        if (delta != 0) {
                            const int32_t pidx = rw * K + ri;
                            atomicAdd_i64(&C_support[pidx], delta);
                            mark_pair_touched(pidx, sup_pair_mark, sup_pairs, sup_pair_cnt);
                            mark_pair_touched(pidx, all_pair_mark, all_pairs, all_pair_cnt);
                        }
                    }
                    nd = gi_ur_deg_dnext[nd];
                }
            }
        }
    }
}

extern "C" int launch_stage_transition_support(
    int32_t u, int32_t ri, int32_t x, int32_t sign, int32_t M, int32_t K, int32_t is_symmetric,
    const int32_t* d_go_indptr, const int32_t* d_go_cols, const int32_t* d_go_rel_indptr, int32_t* d_go_rels,
    int32_t* d_go_dhead, int32_t* d_go_dv, int32_t* d_go_dr, int32_t* d_go_dnext, int32_t* d_go_dcnt, int32_t go_dcap,
    const int32_t* d_go_ur_indptr, const int32_t* d_go_ur_ids, const int32_t* d_go_ur_live_deg,
    const int32_t* d_go_ur_deg_dhead, const int32_t* d_go_ur_deg_dr, const int32_t* d_go_ur_deg_dval, const int32_t* d_go_ur_deg_dnext,
    const int32_t* d_gi_indptr, const int32_t* d_gi_cols, const int32_t* d_gi_rel_indptr, int32_t* d_gi_rels,
    int32_t* d_gi_dhead, int32_t* d_gi_dv, int32_t* d_gi_dr, int32_t* d_gi_dnext, int32_t* d_gi_dcnt, int32_t gi_dcap,
    const int32_t* d_gi_ur_indptr, const int32_t* d_gi_ur_ids, const int32_t* d_gi_ur_live_deg,
    const int32_t* d_gi_ur_deg_dhead, const int32_t* d_gi_ur_deg_dr, const int32_t* d_gi_ur_deg_dval, const int32_t* d_gi_ur_deg_dnext,
    int64_t* d_C_support,
    int32_t* d_sup_pair_mark, int32_t* d_sup_pairs, int32_t* d_sup_pair_cnt,
    int32_t* d_all_pair_mark, int32_t* d_all_pairs, int32_t* d_all_pair_cnt
) {
    stage_transition_support_kernel<<<2, 256>>>(
        u, ri, x, sign, M, K, is_symmetric,
        d_go_indptr, d_go_cols, d_go_rel_indptr, d_go_rels,
        d_go_dhead, d_go_dv, d_go_dr, d_go_dnext, d_go_dcnt, go_dcap,
        d_go_ur_indptr, d_go_ur_ids, d_go_ur_live_deg,
        d_go_ur_deg_dhead, d_go_ur_deg_dr, d_go_ur_deg_dval, d_go_ur_deg_dnext,
        d_gi_indptr, d_gi_cols, d_gi_rel_indptr, d_gi_rels,
        d_gi_dhead, d_gi_dv, d_gi_dr, d_gi_dnext, d_gi_dcnt, gi_dcap,
        d_gi_ur_indptr, d_gi_ur_ids, d_gi_ur_live_deg,
        d_gi_ur_deg_dhead, d_gi_ur_deg_dr, d_gi_ur_deg_dval, d_gi_ur_deg_dnext,
        d_C_support, d_sup_pair_mark, d_sup_pairs, d_sup_pair_cnt,
        d_all_pair_mark, d_all_pairs, d_all_pair_cnt
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

// Record a single hit delta (rk, ri, rj) += sign into dense OR sparse GPU C_hits
// and track touched pairs + distinct hit keys!
__device__ __forceinline__ void emit_hit_delta(
    int32_t rk, int32_t ri, int32_t rj, int64_t sign,
    int32_t K,
    int32_t dense_mode,
    int64_t* hits_dense,
    int64_t* ht_keys,
    int64_t* ht_vals,
    int32_t* ht_next,
    int32_t* pair_head,
    uint32_t ht_mask,
    int32_t* ht_ovf,
    int32_t* all_pair_mark,
    int32_t* all_pairs,
    int32_t* all_pair_cnt,
    int64_t* seen_keys,
    int32_t* seen_slots,
    int32_t* seen_cnt,
    uint32_t seen_mask
) {
    const int32_t pair_idx = ri * K + rj;
    const int64_t KK = (int64_t)K * (int64_t)K;
    const int64_t key = (int64_t)rk * KK + (int64_t)pair_idx;

    if (dense_mode) {
        atomicAdd_i64(&hits_dense[key], sign);
    } else {
        uint32_t slot = hash_i64(key, ht_mask);
        bool ok = false;
        for (uint32_t p = 0; p < 256u; ++p) {
            unsigned long long prev = atomicCAS(
                (unsigned long long*)&ht_keys[slot],
                (unsigned long long)(-1LL),
                (unsigned long long)key
            );
            if (prev == (unsigned long long)(-1LL)) {
                atomicAdd_i64(&ht_vals[slot], sign);
                const int32_t old_head = atomicExch(&pair_head[pair_idx], (int32_t)slot);
                ht_next[slot] = old_head;
                ok = true;
                break;
            }
            if (prev == (unsigned long long)key) {
                atomicAdd_i64(&ht_vals[slot], sign);
                ok = true;
                break;
            }
            slot = (slot + 1u) & ht_mask;
        }
        if (!ok) atomicExch(ht_ovf, 1);
    }

    mark_pair_touched(pair_idx, all_pair_mark, all_pairs, all_pair_cnt);

    // Distinct touched hit-key tracking (for exact hit_keys_touched accounting)
    if (seen_keys != nullptr) {
        uint32_t s = hash_i64(key, seen_mask);
        for (uint32_t p = 0; p < 64u; ++p) {
            unsigned long long prev = atomicCAS(
                (unsigned long long*)&seen_keys[s],
                (unsigned long long)(-1LL),
                (unsigned long long)key
            );
            if (prev == (unsigned long long)(-1LL)) {
                const int32_t pos = atomicAdd(seen_cnt, 1);
                if (pos <= (int32_t)seen_mask) seen_slots[pos] = (int32_t)s;
                break;
            }
            if (prev == (unsigned long long)key) break;
            s = (s + 1u) & seen_mask;
        }
    }
}

// Universal GPU Parallel Smaller-Side Dynamic Intersection Kernel (handles Op 1a, Op 1b, Op 2!)
// mode == 0 (Op 1a): A = G_out(x), B = RP_out(u), fixed_r = ri -> (rk = rb, ri = fixed_r, rj = ra)
// mode == 1 (Op 1b): A = G_in(u),  B = RP_in(x),  fixed_r = ri -> (rk = rb, ri = ra, rj = fixed_r)
// mode == 2 (Op 2):  A = G_out(u), B = G_in(v),   fixed_r = rk -> (rk = fixed_r, ri = ra, rj = rb)
__global__ void stage_intersect_hits_kernel(
    int32_t mode,
    int32_t a,
    int32_t b,
    int32_t fixed_r,
    int32_t excl1,
    int32_t excl2,
    int32_t inv_a,
    int32_t inv_b,
    int32_t sign,
    int32_t M,
    int32_t K,
    // Adj A
    const int32_t* __restrict__ a_indptr,
    const int32_t* __restrict__ a_cols,
    const int32_t* __restrict__ a_rel_indptr,
    const int32_t* __restrict__ a_rels,
    const int32_t* __restrict__ a_dhead,
    const int32_t* __restrict__ a_dv,
    const int32_t* __restrict__ a_dr,
    const int32_t* __restrict__ a_dnext,
    // Adj B
    const int32_t* __restrict__ b_indptr,
    const int32_t* __restrict__ b_cols,
    const int32_t* __restrict__ b_rel_indptr,
    const int32_t* __restrict__ b_rels,
    const int32_t* __restrict__ b_dhead,
    const int32_t* __restrict__ b_dv,
    const int32_t* __restrict__ b_dr,
    const int32_t* __restrict__ b_dnext,
    // Hits storage (dense or sparse)
    int32_t dense_mode,
    int64_t* __restrict__ hits_dense,
    int64_t* __restrict__ ht_keys,
    int64_t* __restrict__ ht_vals,
    int32_t* __restrict__ ht_next,
    int32_t* __restrict__ pair_head,
    uint32_t ht_mask,
    int32_t* __restrict__ ht_ovf,
    int32_t* __restrict__ all_pair_mark,
    int32_t* __restrict__ all_pairs,
    int32_t* __restrict__ all_pair_cnt,
    int64_t* __restrict__ seen_keys,
    int32_t* __restrict__ seen_slots,
    int32_t* __restrict__ seen_cnt,
    uint32_t seen_mask
) {
    auto emit_pair = [&](int32_t raw_ra, int32_t raw_rb) {
        const int32_t ra = inv_a ? inv_rel_i32(raw_ra, M) : raw_ra;
        const int32_t rb = inv_b ? inv_rel_i32(raw_rb, M) : raw_rb;
        int32_t rk, ri, rj;
        if (mode == 0) {
            rk = rb; ri = fixed_r; rj = ra;
        } else if (mode == 1) {
            rk = rb; ri = ra; rj = fixed_r;
        } else {
            rk = fixed_r; ri = ra; rj = rb;
        }
        emit_hit_delta(
            rk, ri, rj, (int64_t)sign, K,
            dense_mode, hits_dense, ht_keys, ht_vals, ht_next, pair_head, ht_mask, ht_ovf,
            all_pair_mark, all_pairs, all_pair_cnt,
            seen_keys, seen_slots, seen_cnt, seen_mask
        );
    };

    const int32_t ab = a_indptr[a], ae = a_indptr[a + 1];
    const int32_t bb = b_indptr[b], be = b_indptr[b + 1];
    const int32_t la = ae - ab;
    const int32_t lb = be - bb;

    // Part 1: BaseA x BaseB (grid-parallel over smaller side!)
    if (la > 0 && lb > 0) {
        const bool a_small = (la <= lb);
        const int32_t s_beg = a_small ? ab : bb;
        const int32_t s_len = a_small ? la : lb;
        const int32_t l_beg = a_small ? bb : ab;
        const int32_t l_len = a_small ? lb : la;
        const int32_t* s_cols = a_small ? (a_cols + s_beg) : (b_cols + s_beg);
        const int32_t* l_cols = a_small ? (b_cols + l_beg) : (a_cols + l_beg);

        if (!(s_cols[s_len - 1] < l_cols[0] || l_cols[l_len - 1] < s_cols[0])) {
            const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
            const int32_t stride = gridDim.x * blockDim.x;
            for (int32_t idx = tid; idx < s_len; idx += stride) {
                const int32_t w = s_cols[idx];
                if (w == excl1 || w == excl2) continue;
                const int32_t pos = bsearch_i32(l_cols, l_len, w);
                if (pos >= 0) {
                    const int32_t slot_a = a_small ? (s_beg + idx) : (l_beg + pos);
                    const int32_t slot_b = a_small ? (l_beg + pos) : (s_beg + idx);
                    const int32_t rab = a_rel_indptr[slot_a], rae = a_rel_indptr[slot_a + 1];
                    const int32_t rbb = b_rel_indptr[slot_b], rbe = b_rel_indptr[slot_b + 1];
                    for (int32_t pa = rab; pa < rae; ++pa) {
                        const int32_t raw_ra = a_rels[pa];
                        if (raw_ra < 0) continue;
                        for (int32_t pb = rbb; pb < rbe; ++pb) {
                            const int32_t raw_rb = b_rels[pb];
                            if (raw_rb < 0) continue;
                            emit_pair(raw_ra, raw_rb);
                        }
                    }
                }
            }
        }
    }

    // Parts 2, 3, 4: Delta intersections (handled by thread 0 of block 0; chains are tiny!)
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        // Part 2: BaseA x DeltaB
        if (la > 0) {
            int32_t eb = b_dhead[b];
            while (eb != -1) {
                const int32_t raw_rb = b_dr[eb];
                if (raw_rb >= 0) {
                    const int32_t w = b_dv[eb];
                    if (w != excl1 && w != excl2) {
                        const int32_t pos = bsearch_i32(a_cols + ab, la, w);
                        if (pos >= 0) {
                            const int32_t slot_a = ab + pos;
                            for (int32_t pa = a_rel_indptr[slot_a]; pa < a_rel_indptr[slot_a + 1]; ++pa) {
                                const int32_t raw_ra = a_rels[pa];
                                if (raw_ra >= 0) emit_pair(raw_ra, raw_rb);
                            }
                        }
                    }
                }
                eb = b_dnext[eb];
            }
        }
        // Part 3: DeltaA x BaseB
        if (lb > 0) {
            int32_t ea = a_dhead[a];
            while (ea != -1) {
                const int32_t raw_ra = a_dr[ea];
                if (raw_ra >= 0) {
                    const int32_t w = a_dv[ea];
                    if (w != excl1 && w != excl2) {
                        const int32_t pos = bsearch_i32(b_cols + bb, lb, w);
                        if (pos >= 0) {
                            const int32_t slot_b = bb + pos;
                            for (int32_t pb = b_rel_indptr[slot_b]; pb < b_rel_indptr[slot_b + 1]; ++pb) {
                                const int32_t raw_rb = b_rels[pb];
                                if (raw_rb >= 0) emit_pair(raw_ra, raw_rb);
                            }
                        }
                    }
                }
                ea = a_dnext[ea];
            }
        }
        // Part 4: DeltaA x DeltaB
        int32_t ea = a_dhead[a];
        while (ea != -1) {
            const int32_t raw_ra = a_dr[ea];
            if (raw_ra >= 0) {
                const int32_t w = a_dv[ea];
                if (w != excl1 && w != excl2) {
                    int32_t eb = b_dhead[b];
                    while (eb != -1) {
                        const int32_t raw_rb = b_dr[eb];
                        if (raw_rb >= 0 && b_dv[eb] == w) {
                            emit_pair(raw_ra, raw_rb);
                        }
                        eb = b_dnext[eb];
                    }
                }
            }
            ea = a_dnext[ea];
        }
    }
}

extern "C" int launch_stage_intersect_hits(
    int32_t blocks_hint,
    int32_t mode, int32_t a, int32_t b, int32_t fixed_r,
    int32_t excl1, int32_t excl2, int32_t inv_a, int32_t inv_b,
    int32_t sign, int32_t M, int32_t K,
    const int32_t* d_a_indptr, const int32_t* d_a_cols, const int32_t* d_a_rel_indptr, const int32_t* d_a_rels,
    const int32_t* d_a_dhead, const int32_t* d_a_dv, const int32_t* d_a_dr, const int32_t* d_a_dnext,
    const int32_t* d_b_indptr, const int32_t* d_b_cols, const int32_t* d_b_rel_indptr, const int32_t* d_b_rels,
    const int32_t* d_b_dhead, const int32_t* d_b_dv, const int32_t* d_b_dr, const int32_t* d_b_dnext,
    int32_t dense_mode, int64_t* d_hits_dense,
    int64_t* d_ht_keys, int64_t* d_ht_vals, int32_t* d_ht_next, int32_t* d_pair_head, uint32_t ht_mask, int32_t* d_ht_ovf,
    int32_t* d_all_pair_mark, int32_t* d_all_pairs, int32_t* d_all_pair_cnt,
    int64_t* d_seen_keys, int32_t* d_seen_slots, int32_t* d_seen_cnt, uint32_t seen_mask
) {
    int blocks = blocks_hint;
    if (blocks < 1) blocks = 1;
    if (blocks > 64) blocks = 64;
    stage_intersect_hits_kernel<<<blocks, 256>>>(
        mode, a, b, fixed_r, excl1, excl2, inv_a, inv_b, sign, M, K,
        d_a_indptr, d_a_cols, d_a_rel_indptr, d_a_rels, d_a_dhead, d_a_dv, d_a_dr, d_a_dnext,
        d_b_indptr, d_b_cols, d_b_rel_indptr, d_b_rels, d_b_dhead, d_b_dv, d_b_dr, d_b_dnext,
        dense_mode, d_hits_dense, d_ht_keys, d_ht_vals, d_ht_next, d_pair_head, ht_mask, d_ht_ovf,
        d_all_pair_mark, d_all_pairs, d_all_pair_cnt,
        d_seen_keys, d_seen_slots, d_seen_cnt, seen_mask
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

// ============================================================================
// 7. GPU Rule Recomputation Kernels (Dense & Sparse C_hits) + Dirty Reset
// ============================================================================
__global__ void recompute_rules_dense_kernel(
    int32_t n_pairs,
    int32_t M,
    int32_t K,
    int64_t min_support,
    float rule_threshold,
    const int32_t* __restrict__ pairs,
    const int64_t* __restrict__ C_support,
    const int64_t* __restrict__ hits_dense,
    float* __restrict__ rule_conf_dense,
    int32_t* __restrict__ chg_rk,
    int32_t* __restrict__ chg_ri,
    int32_t* __restrict__ chg_rj,
    float* __restrict__ chg_old,
    float* __restrict__ chg_new,
    int32_t* __restrict__ chg_cnt,
    int32_t max_chg
) {
    const int32_t warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    if (warp >= n_pairs) return;

    const int32_t pair_idx = pairs[warp];
    const int32_t ri = pair_idx / K;
    const int32_t rj = pair_idx % K;
    const int64_t sup = C_support[pair_idx];
    const int64_t KK = (int64_t)K * (int64_t)K;

    for (int32_t rk = lane; rk < M; rk += 32) {
        const int64_t off = (int64_t)rk * KK + (int64_t)pair_idx;
        const int64_t h = hits_dense[off];
        const float old_c = rule_conf_dense[off];
        float new_c = -1.0f;
        if (sup > 0 && sup >= min_support && h > 0) {
            const float c = (float)((double)h / (double)sup);
            if (c >= rule_threshold) new_c = c;
        }
        if (old_c != new_c) {
            rule_conf_dense[off] = new_c;
            const int32_t pos = atomicAdd(chg_cnt, 1);
            if (pos < max_chg) {
                chg_rk[pos] = rk;
                chg_ri[pos] = ri;
                chg_rj[pos] = rj;
                chg_old[pos] = old_c;
                chg_new[pos] = new_c;
            }
        }
    }
}

extern "C" int launch_recompute_rules_dense(
    int32_t n_pairs, int32_t M, int32_t K, int64_t min_support, float rule_threshold,
    const int32_t* d_pairs, const int64_t* d_C_support, const int64_t* d_hits_dense,
    float* d_rule_conf_dense,
    int32_t* d_chg_rk, int32_t* d_chg_ri, int32_t* d_chg_rj,
    float* d_chg_old, float* d_chg_new, int32_t* d_chg_cnt, int32_t max_chg
) {
    if (n_pairs <= 0) return 0;
    const int warps_per_block = 8;
    const int blocks = (n_pairs + warps_per_block - 1) / warps_per_block;
    recompute_rules_dense_kernel<<<blocks, 256>>>(
        n_pairs, M, K, min_support, rule_threshold,
        d_pairs, d_C_support, d_hits_dense, d_rule_conf_dense,
        d_chg_rk, d_chg_ri, d_chg_rj, d_chg_old, d_chg_new, d_chg_cnt, max_chg
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

__global__ void recompute_rules_sparse_kernel(
    int32_t n_pairs,
    int32_t K,
    int64_t min_support,
    float rule_threshold,
    const int32_t* __restrict__ pairs,
    const int64_t* __restrict__ C_support,
    const int32_t* __restrict__ pair_head,
    const int64_t* __restrict__ ht_keys,
    const int64_t* __restrict__ ht_vals,
    float* __restrict__ ht_conf,
    const int32_t* __restrict__ ht_next,
    int32_t* __restrict__ chg_rk,
    int32_t* __restrict__ chg_ri,
    int32_t* __restrict__ chg_rj,
    float* __restrict__ chg_old,
    float* __restrict__ chg_new,
    int32_t* __restrict__ chg_cnt,
    int32_t max_chg
) {
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_pairs) return;

    const int32_t pair_idx = pairs[idx];
    const int32_t ri = pair_idx / K;
    const int32_t rj = pair_idx % K;
    const int64_t sup = C_support[pair_idx];
    const int64_t KK = (int64_t)K * (int64_t)K;

    int32_t slot = pair_head[pair_idx];
    while (slot != -1) {
        const int64_t h = ht_vals[slot];
        const float old_c = ht_conf[slot];
        float new_c = -1.0f;
        if (sup > 0 && sup >= min_support && h > 0) {
            const float c = (float)((double)h / (double)sup);
            if (c >= rule_threshold) new_c = c;
        }
        if (old_c != new_c) {
            ht_conf[slot] = new_c;
            const int32_t rk = (int32_t)(ht_keys[slot] / KK);
            const int32_t pos = atomicAdd(chg_cnt, 1);
            if (pos < max_chg) {
                chg_rk[pos] = rk;
                chg_ri[pos] = ri;
                chg_rj[pos] = rj;
                chg_old[pos] = old_c;
                chg_new[pos] = new_c;
            }
        }
        slot = ht_next[slot];
    }
}

extern "C" int launch_recompute_rules_sparse(
    int32_t n_pairs, int32_t K, int64_t min_support, float rule_threshold,
    const int32_t* d_pairs, const int64_t* d_C_support, const int32_t* d_pair_head,
    const int64_t* d_ht_keys, const int64_t* d_ht_vals, float* d_ht_conf, const int32_t* d_ht_next,
    int32_t* d_chg_rk, int32_t* d_chg_ri, int32_t* d_chg_rj,
    float* d_chg_old, float* d_chg_new, int32_t* d_chg_cnt, int32_t max_chg
) {
    if (n_pairs <= 0) return 0;
    const int threads = 256;
    const int blocks = (n_pairs + threads - 1) / threads;
    recompute_rules_sparse_kernel<<<blocks, threads>>>(
        n_pairs, K, min_support, rule_threshold,
        d_pairs, d_C_support, d_pair_head,
        d_ht_keys, d_ht_vals, d_ht_conf, d_ht_next,
        d_chg_rk, d_chg_ri, d_chg_rj, d_chg_old, d_chg_new, d_chg_cnt, max_chg
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

// Reset ONLY dirty slots of per-update tracking buffers in O(n_dirty)
__global__ void reset_dirty_trackers_kernel(
    int32_t n_sup, int32_t* __restrict__ sup_mark, const int32_t* __restrict__ sup_list,
    int32_t n_all, int32_t* __restrict__ all_mark, const int32_t* __restrict__ all_list,
    int32_t n_seen, int32_t seen_cap, int64_t* __restrict__ seen_keys, const int32_t* __restrict__ seen_slots
) {
    const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t stride = gridDim.x * blockDim.x;
    for (int32_t i = tid; i < n_sup; i += stride) {
        sup_mark[sup_list[i]] = 0;
    }
    for (int32_t i = tid; i < n_all; i += stride) {
        all_mark[all_list[i]] = 0;
    }
    const int32_t lim = (n_seen < seen_cap) ? n_seen : seen_cap;
    if (n_seen > seen_cap) {
        for (int32_t i = tid; i < seen_cap; i += stride) seen_keys[i] = -1LL;
    } else {
        for (int32_t i = tid; i < lim; i += stride) seen_keys[seen_slots[i]] = -1LL;
    }
}

extern "C" int launch_reset_dirty_trackers(
    int32_t n_sup, int32_t* d_sup_mark, const int32_t* d_sup_list,
    int32_t n_all, int32_t* d_all_mark, const int32_t* d_all_list,
    int32_t n_seen, int32_t seen_cap, int64_t* d_seen_keys, const int32_t* d_seen_slots
) {
    int32_t m = n_sup;
    if (n_all > m) m = n_all;
    if (n_seen > seen_cap) { if (seen_cap > m) m = seen_cap; }
    else { if (n_seen > m) m = n_seen; }
    if (m <= 0) return 0;
    const int threads = 256;
    int blocks = (m + threads - 1) / threads;
    if (blocks > 128) blocks = 128;
    reset_dirty_trackers_kernel<<<blocks, threads>>>(
        n_sup, d_sup_mark, d_sup_list,
        n_all, d_all_mark, d_all_list,
        n_seen, seen_cap, d_seen_keys, d_seen_slots
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

// ============================================================================
// 8. Init Helpers: Bulk Build Sparse Hits HT + Verify ERZ Symmetry on GPU
// ============================================================================
__global__ void build_sparse_hits_ht_kernel(
    int32_t n_items,
    int32_t K,
    const int64_t* __restrict__ in_keys,
    const int64_t* __restrict__ in_vals,
    const float* __restrict__ in_confs,
    int64_t* __restrict__ ht_keys,
    int64_t* __restrict__ ht_vals,
    float* __restrict__ ht_conf,
    int32_t* __restrict__ ht_next,
    int32_t* __restrict__ pair_head,
    uint32_t ht_mask,
    int32_t* __restrict__ ht_ovf
) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_items) return;
    const int64_t key = in_keys[i];
    const int64_t val = in_vals[i];
    const float conf = in_confs[i];
    const int64_t KK = (int64_t)K * (int64_t)K;
    const int32_t pair_idx = (int32_t)(key % KK);

    uint32_t slot = hash_i64(key, ht_mask);
    for (uint32_t p = 0; p < 512u; ++p) {
        unsigned long long prev = atomicCAS(
            (unsigned long long*)&ht_keys[slot],
            (unsigned long long)(-1LL),
            (unsigned long long)key
        );
        if (prev == (unsigned long long)(-1LL)) {
            ht_vals[slot] = val;
            ht_conf[slot] = conf;
            const int32_t old_head = atomicExch(&pair_head[pair_idx], (int32_t)slot);
            ht_next[slot] = old_head;
            return;
        }
        slot = (slot + 1u) & ht_mask;
    }
    atomicExch(ht_ovf, 1);
}

extern "C" int launch_build_sparse_hits_ht(
    int32_t n_items, int32_t K,
    const int64_t* d_in_keys, const int64_t* d_in_vals, const float* d_in_confs,
    int64_t* d_ht_keys, int64_t* d_ht_vals, float* d_ht_conf, int32_t* d_ht_next,
    int32_t* d_pair_head, uint32_t ht_mask, int32_t* d_ht_ovf
) {
    if (n_items <= 0) return 0;
    const int threads = 256;
    const int blocks = (n_items + threads - 1) / threads;
    build_sparse_hits_ht_kernel<<<blocks, threads>>>(
        n_items, K, d_in_keys, d_in_vals, d_in_confs,
        d_ht_keys, d_ht_vals, d_ht_conf, d_ht_next, d_pair_head, ht_mask, d_ht_ovf
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

__global__ void check_erz_symmetry_kernel(
    int32_t N,
    int32_t M,
    const int32_t* __restrict__ indptr,
    const int32_t* __restrict__ cols,
    const int32_t* __restrict__ rel_indptr,
    const int32_t* __restrict__ rels,
    int32_t* __restrict__ asym_flag
) {
    const int32_t u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= N || *asym_flag != 0) return;
    const int32_t sb = indptr[u];
    const int32_t se = indptr[u + 1];
    for (int32_t s = sb; s < se; ++s) {
        const int32_t v = cols[s];
        const int32_t vb = indptr[v];
        const int32_t ve = indptr[v + 1];
        const int32_t pos = (vb < ve) ? bsearch_i32(cols + vb, ve - vb, u) : -1;
        if (pos < 0) {
            atomicExch(asym_flag, 1);
            return;
        }
        const int32_t vslot = vb + pos;
        const int32_t vrb = rel_indptr[vslot];
        const int32_t vre = rel_indptr[vslot + 1];
        for (int32_t p = rel_indptr[s]; p < rel_indptr[s + 1]; ++p) {
            const int32_t r = rels[p];
            if (r < 0) continue;
            const int32_t r_inv = inv_rel_i32(r, M);
            bool found = false;
            for (int32_t q = vrb; q < vre; ++q) {
                if (rels[q] == r_inv) { found = true; break; }
            }
            if (!found) {
                atomicExch(asym_flag, 1);
                return;
            }
        }
    }
}

extern "C" int launch_check_erz_symmetry(
    int32_t N, int32_t M,
    const int32_t* d_indptr, const int32_t* d_cols, const int32_t* d_rel_indptr, const int32_t* d_rels,
    int32_t* d_asym_flag
) {
    if (N <= 0) return 0;
    const int threads = 256;
    const int blocks = (N + threads - 1) / threads;
    check_erz_symmetry_kernel<<<blocks, threads>>>(
        N, M, d_indptr, d_cols, d_rel_indptr, d_rels, d_asym_flag
    );
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}

// ============================================================================
// 9. Dynamic Base+Delta 2-Hop C-Layer Query Arena Kernel (zero CSR rebuild!)
// ============================================================================
__device__ __forceinline__ void arena_ht_update_max_f(
    int32_t* keys, float* vals, uint32_t cap_mask, int32_t ent, float score
) {
    uint32_t slot = hash_i32(ent, cap_mask);
    for (uint32_t probe = 0; probe <= cap_mask; ++probe) {
        int32_t cur = keys[slot];
        if (cur == ent) {
            if (vals[slot] < score) atomicMaxNonNegFloat(&vals[slot], score);
            return;
        }
        if (cur == -1) {
            int32_t prev = atomicCAS(&keys[slot], -1, ent);
            if (prev == -1 || prev == ent) {
                if (vals[slot] < score) atomicMaxNonNegFloat(&vals[slot], score);
                return;
            }
        }
        slot = (slot + 1u) & cap_mask;
        if (probe > 128u) return;
    }
}

__device__ __forceinline__ void arena_ht_update_add_f(
    int32_t* keys, float* vals, uint32_t cap_mask, int32_t ent, float score
) {
    uint32_t slot = hash_i32(ent, cap_mask);
    for (uint32_t probe = 0; probe <= cap_mask; ++probe) {
        int32_t cur = keys[slot];
        if (cur == ent) {
            atomicAdd(&vals[slot], score);
            return;
        }
        if (cur == -1) {
            int32_t prev = atomicCAS(&keys[slot], -1, ent);
            if (prev == -1 || prev == ent) {
                atomicAdd(&vals[slot], score);
                return;
            }
        }
        slot = (slot + 1u) & cap_mask;
        if (probe > 128u) return;
    }
}

__device__ __forceinline__ bool lookup_ur_base_range_warp(
    int32_t lane, int32_t u, int32_t r,
    const int32_t* __restrict__ ur_indptr,
    const int32_t* __restrict__ ur_ids,
    const int32_t* __restrict__ ur_tgt_indptr,
    int32_t& out_b, int32_t& out_e
) {
    int32_t b = 0, e = 0;
    if (lane == 0) {
        const int32_t rb = ur_indptr[u];
        const int32_t re = ur_indptr[u + 1];
        if (rb < re) {
            const int32_t pos = bsearch_i32(ur_ids + rb, re - rb, r);
            if (pos >= 0) {
                const int32_t slot = rb + pos;
                b = ur_tgt_indptr[slot];
                e = ur_tgt_indptr[slot + 1];
            }
        }
    }
    out_b = __shfl_sync(0xFFFFFFFFu, b, 0);
    out_e = __shfl_sync(0xFFFFFFFFu, e, 0);
    return out_b < out_e;
}

template <bool SUM_COMP = false>
__global__ void query_2hop_dyn_arena_kernel(
    int32_t B,
    uint32_t ht_cap,
    float top_rules_fraction,
    const int32_t* __restrict__ q_h,
    const int32_t* __restrict__ q_r,
    const int32_t* __restrict__ rk_r2_indptr,
    const int32_t* __restrict__ r2_ri,
    const int32_t* __restrict__ r2_rj,
    const float* __restrict__ r2_conf,
    // G_erz_ur Base + G_out Delta
    const int32_t* __restrict__ ur_indptr,
    const int32_t* __restrict__ ur_ids,
    const int32_t* __restrict__ ur_tgt_indptr,
    const int32_t* __restrict__ ur_tgts,
    const uint8_t* __restrict__ ur_alive,
    const int32_t* __restrict__ g_dhead,
    const int32_t* __restrict__ g_dv,
    const int32_t* __restrict__ g_dr,
    const int32_t* __restrict__ g_dnext,
    int32_t* __restrict__ comp_keys,
    float* __restrict__ comp_vals
) {
    const int32_t b = blockIdx.x;
    if (b >= B) return;

    const uint32_t cap_mask = ht_cap - 1u;
    const size_t base = (size_t)b * (size_t)ht_cap;
    int32_t* c_keys = comp_keys + base;
    float*   c_vals = comp_vals + base;

    const int32_t h = q_h[b];
    const int32_t rk = q_r[b];
    const int32_t rb_full = rk_r2_indptr[rk];
    const int32_t re = rk_r2_indptr[rk + 1];
    const int32_t n_tot = re - rb_full;
    if (n_tot <= 0) return;

    int32_t rb = rb_full;
    if (top_rules_fraction > 0.0f && top_rules_fraction < 1.0f) {
        int32_t keep = (int32_t)ceilf((float)n_tot * top_rules_fraction);
        if (keep < 1) keep = 1;
        if (keep < n_tot) rb = re - keep;
    }

    const int32_t warp_in_block = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t num_warps = blockDim.x >> 5;
    const int32_t global_warp = (int32_t)blockIdx.y * num_warps + warp_in_block;
    const int32_t total_warps = (int32_t)gridDim.y * num_warps;

    auto expand_hop2_warp = [&](int32_t x, int32_t rj, float conf) {
        int32_t tb, te;
        if (lookup_ur_base_range_warp(lane, x, rj, ur_indptr, ur_ids, ur_tgt_indptr, tb, te)) {
            for (int32_t ti = tb + lane; ti < te; ti += 32) {
                if (ur_alive[ti] != 0) {
                    const int32_t t = ur_tgts[ti];
                    if (t != h) {
                        if constexpr (SUM_COMP) arena_ht_update_add_f(c_keys, c_vals, cap_mask, t, conf);
                        else arena_ht_update_max_f(c_keys, c_vals, cap_mask, t, conf);
                    }
                }
            }
        }
        if (lane == 0) {
            int32_t de = g_dhead[x];
            while (de != -1) {
                if (g_dr[de] == rj) {
                    const int32_t t = g_dv[de];
                    if (t != h) {
                        if constexpr (SUM_COMP) arena_ht_update_add_f(c_keys, c_vals, cap_mask, t, conf);
                        else arena_ht_update_max_f(c_keys, c_vals, cap_mask, t, conf);
                    }
                }
                de = g_dnext[de];
            }
        }
    };

    for (int32_t r_idx = rb + global_warp; r_idx < re; r_idx += total_warps) {
        const int32_t ri = r2_ri[r_idx];
        const int32_t rj = r2_rj[r_idx];
        const float conf = r2_conf[r_idx];

        // Hop 1 Base
        int32_t xb, xe;
        if (lookup_ur_base_range_warp(lane, h, ri, ur_indptr, ur_ids, ur_tgt_indptr, xb, xe)) {
            for (int32_t xi = xb; xi < xe; ++xi) {
                if (ur_alive[xi] == 0) continue;
                expand_hop2_warp(ur_tgts[xi], rj, conf);
            }
        }
        // Hop 1 Delta (broadcast each matching x across the warp so hop 2 runs warp-parallel!)
        int32_t de_h = (lane == 0) ? g_dhead[h] : -1;
        de_h = __shfl_sync(0xFFFFFFFFu, de_h, 0);
        while (de_h != -1) {
            int32_t match_x = -1;
            int32_t nxt = -1;
            if (lane == 0) {
                if (g_dr[de_h] == ri) match_x = g_dv[de_h];
                nxt = g_dnext[de_h];
            }
            match_x = __shfl_sync(0xFFFFFFFFu, match_x, 0);
            de_h = __shfl_sync(0xFFFFFFFFu, nxt, 0);
            if (match_x >= 0) {
                expand_hop2_warp(match_x, rj, conf);
            }
        }
    }
}

extern "C" int launch_query_2hop_dyn_arena(
    int32_t B, uint32_t ht_cap, float top_rules_fraction,
    const int32_t* d_q_h, const int32_t* d_q_r,
    const int32_t* d_rk_r2_indptr, const int32_t* d_r2_ri, const int32_t* d_r2_rj, const float* d_r2_conf,
    const int32_t* d_ur_indptr, const int32_t* d_ur_ids, const int32_t* d_ur_tgt_indptr,
    const int32_t* d_ur_tgts, const uint8_t* d_ur_alive,
    const int32_t* d_g_dhead, const int32_t* d_g_dv, const int32_t* d_g_dr, const int32_t* d_g_dnext,
    int32_t* d_comp_keys, float* d_comp_vals, int32_t sum_comp
) {
    if (B <= 0) return 0;
    int split_k = 1;
    if (B <= 64) split_k = 8;
    else if (B <= 256) split_k = 4;
    else if (B <= 1024) split_k = 2;
    dim3 grid((uint32_t)B, (uint32_t)split_k);
    if (sum_comp) {
        query_2hop_dyn_arena_kernel<true><<<grid, 256>>>(
            B, ht_cap, top_rules_fraction, d_q_h, d_q_r,
            d_rk_r2_indptr, d_r2_ri, d_r2_rj, d_r2_conf,
            d_ur_indptr, d_ur_ids, d_ur_tgt_indptr, d_ur_tgts, d_ur_alive,
            d_g_dhead, d_g_dv, d_g_dr, d_g_dnext, d_comp_keys, d_comp_vals
        );
    } else {
        query_2hop_dyn_arena_kernel<false><<<grid, 256>>>(
            B, ht_cap, top_rules_fraction, d_q_h, d_q_r,
            d_rk_r2_indptr, d_r2_ri, d_r2_rj, d_r2_conf,
            d_ur_indptr, d_ur_ids, d_ur_tgt_indptr, d_ur_tgts, d_ur_alive,
            d_g_dhead, d_g_dv, d_g_dr, d_g_dnext, d_comp_keys, d_comp_vals
        );
    }
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int)err;
}
