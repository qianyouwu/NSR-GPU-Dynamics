// CUDA Kernels for Excitatory-Inhibitory Dendritic Neural Structural Reasoner (EI-NSR)
//
// Implements biophysical E/I cortical-hippocampal mechanisms directly on top of the
// GPU-resident ERZ readout CSR and WTA-verified compositional rule CSR of
// NSR_Dynamic_Scalable.py:
//
//   1. ei_query_1hop_shunting_kernel:
//      1-hop W_RR+ Noisy-OR / shunting integration + Anti-Hebbian W_RR- GABAergic
//      mutual-exclusion inhibition in one pass.
//   2. ei_query_2hop_shunting_kernel:
//      2-hop WTA-verified compositional rules with presynaptic hub divisive
//      normalization (Carandini & Heeger, 2012) and exact per-rule conductance
//      saturation (warp shared-memory hash table) followed by cross-rule Noisy-OR
//      log-survival accumulation (-log(1 - beta * s_c)).
//   3. ei_query_lhop_shunting_kernel:
//      Generalized L-hop (L = 3..8) WTA-verified compositional rules with hop-wise
//      presynaptic divisive normalization and Noisy-OR log-survival accumulation.
//   4. ei_query_conjunctive_kernel:
//      Parallel conjunctive dendritic coincidence rules L_C^AND:
//      r_p(h, t) AND r_q(h, t) => r_k(h, t) via sorted warp-parallel intersection.
//   5. ei_query_ca3_resonance_kernel:
//      CA3 auto-associative structural resonance: 3-step symmetric ERZ wave
//      h --r--> v --r^-1--> h' --r_k--> t weighted by IDF and entity degree
//      normalization (zero N x N matrix allocation).
//   6. ei_compact_arena_kernel:
//      Warp-ballot sparse arena compaction + simultaneous dirty-slot reset.
//
// All kernels operate on strictly GPU-resident tensors and preserve zero-copy
// compatibility with NSRDynamicERZC.

#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

namespace {

constexpr int32_t kMaxHopEI = 8;
constexpr int32_t kWarpHTCap = 128; // power of 2; 4 warps/block * 128 * 8B = 4 KB smem
constexpr uint32_t kWarpHTMask = (uint32_t)(kWarpHTCap - 1);

__device__ __forceinline__ uint32_t ei_hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ void ei_ht_add_global(
    int32_t* __restrict__ keys,
    float* __restrict__ vals,
    uint32_t cap_mask,
    int32_t key,
    float delta
) {
    if (delta <= 0.0f) return;
    uint32_t slot = ei_hash_u32((uint32_t)key) & cap_mask;
    const uint32_t max_probes = (cap_mask + 1u < 64u) ? (cap_mask + 1u) : 64u;
    for (uint32_t p = 0; p < max_probes; ++p) {
        int32_t prev = keys[slot];
        if (prev == key) {
            atomicAdd(&vals[slot], delta);
            return;
        }
        if (prev == -1) {
            int32_t old = atomicCAS(&keys[slot], -1, key);
            if (old == -1 || old == key) {
                atomicAdd(&vals[slot], delta);
                return;
            }
        }
        slot = (slot + 1u) & cap_mask;
    }
}

__device__ __forceinline__ void ei_ht_max_global(
    int32_t* __restrict__ keys,
    float* __restrict__ vals,
    uint32_t cap_mask,
    int32_t key,
    float val
) {
    if (val <= 0.0f) return;
    uint32_t slot = ei_hash_u32((uint32_t)key) & cap_mask;
    const uint32_t max_probes = (cap_mask + 1u < 64u) ? (cap_mask + 1u) : 64u;
    for (uint32_t p = 0; p < max_probes; ++p) {
        int32_t prev = keys[slot];
        if (prev == key) {
            atomicMax(reinterpret_cast<int32_t*>(&vals[slot]), __float_as_int(val));
            return;
        }
        if (prev == -1) {
            int32_t old = atomicCAS(&keys[slot], -1, key);
            if (old == -1 || old == key) {
                atomicMax(reinterpret_cast<int32_t*>(&vals[slot]), __float_as_int(val));
                return;
            }
        }
        slot = (slot + 1u) & cap_mask;
    }
}

// Per-warp shared-memory hash table add; returns false if table is full (caller flushes directly).
__device__ __forceinline__ bool ei_ht_add_smem(
    int32_t* __restrict__ keys,
    float* __restrict__ vals,
    int32_t key,
    float delta
) {
    uint32_t slot = ei_hash_u32((uint32_t)key) & kWarpHTMask;
    for (uint32_t p = 0; p < (uint32_t)kWarpHTCap; ++p) {
        int32_t prev = keys[slot];
        if (prev == key) {
            atomicAdd(&vals[slot], delta);
            return true;
        }
        if (prev == -1) {
            int32_t old = atomicCAS(&keys[slot], -1, key);
            if (old == -1 || old == key) {
                atomicAdd(&vals[slot], delta);
                return true;
            }
        }
        slot = (slot + 1u) & kWarpHTMask;
    }
    return false;
}

__device__ __forceinline__ bool ei_lookup_ent_rel(
    int32_t ent,
    int32_t rel,
    const int32_t* __restrict__ ent_rel_indptr,
    const int32_t* __restrict__ ent_rel_ids,
    const int32_t* __restrict__ ent_rel_tgt_indptr,
    int32_t& tb,
    int32_t& te
) {
    int32_t lo = ent_rel_indptr[ent];
    int32_t hi = ent_rel_indptr[ent + 1];
    while (lo < hi) {
        int32_t mid = (lo + hi) >> 1;
        int32_t r = ent_rel_ids[mid];
        if (r < rel) lo = mid + 1;
        else hi = mid;
    }
    if (lo < ent_rel_indptr[ent + 1] && ent_rel_ids[lo] == rel) {
        tb = ent_rel_tgt_indptr[lo];
        te = ent_rel_tgt_indptr[lo + 1];
        return te > tb;
    }
    return false;
}

__device__ __forceinline__ bool ei_lookup_ent_rel_warp(
    int32_t lane,
    int32_t ent,
    int32_t rel,
    const int32_t* __restrict__ ent_rel_indptr,
    const int32_t* __restrict__ ent_rel_ids,
    const int32_t* __restrict__ ent_rel_tgt_indptr,
    int32_t& tb,
    int32_t& te
) {
    int32_t found = 0;
    int32_t b = 0, e = 0;
    if (lane == 0) {
        found = ei_lookup_ent_rel(ent, rel, ent_rel_indptr, ent_rel_ids, ent_rel_tgt_indptr, b, e) ? 1 : 0;
    }
    found = __shfl_sync(0xFFFFFFFFu, found, 0);
    if (!found) return false;
    tb = __shfl_sync(0xFFFFFFFFu, b, 0);
    te = __shfl_sync(0xFFFFFFFFu, e, 0);
    return true;
}

__device__ __forceinline__ bool ei_binary_search_i32(
    const int32_t* __restrict__ arr,
    int32_t lo,
    int32_t hi,
    int32_t target
) {
    while (lo < hi) {
        int32_t mid = (lo + hi) >> 1;
        int32_t v = arr[mid];
        if (v == target) return true;
        if (v < target) lo = mid + 1;
        else hi = mid;
    }
    return false;
}

__device__ __forceinline__ float ei_divisive_factor(int32_t deg, float gamma, float rho) {
    if (deg <= 1 || gamma <= 0.0f || rho <= 0.0f) return 1.0f;
    float base = 1.0f + gamma * (float)(deg - 1);
    if (rho == 1.0f) return 1.0f / base;
    if (rho == 0.5f) return rsqrtf(base);
    return powf(base, -rho);
}

__device__ __forceinline__ float ei_noisy_or_delta(float s, float beta) {
    float p = beta * s;
    if (p <= 0.0f) return 0.0f;
    if (p > 0.9995f) p = 0.9995f;
    return -log1pf(-p);
}

// ============================================================================
// 1. 1-Hop Excitatory Noisy-OR (W_RR+) & GABAergic Mutual Exclusion (W_RR-)
// ============================================================================
__global__ void ei_query_1hop_shunting_kernel(
    int32_t B,
    uint32_t ht_cap,
    const int32_t* __restrict__ q_h,
    const int32_t* __restrict__ q_r,
    int32_t include_direct_self,
    float direct_self_weight,
    float beta_1hop,
    float deg_gamma_1hop,
    float deg_rho_1hop,
    // Excitatory W_RR+ CSR (indexed by query relation rk)
    const int32_t* __restrict__ wrr_pos_indptr,
    const int32_t* __restrict__ wrr_pos_rp,
    const float* __restrict__ wrr_pos_val,
    // Inhibitory W_RR- CSR (indexed by query relation rk; rp excludes rk)
    const int32_t* __restrict__ wrr_neg_indptr,
    const int32_t* __restrict__ wrr_neg_rp,
    const float* __restrict__ wrr_neg_val,
    // ERZ readout CSR
    const int32_t* __restrict__ ent_rel_indptr,
    const int32_t* __restrict__ ent_rel_ids,
    const int32_t* __restrict__ ent_rel_tgt_indptr,
    const int32_t* __restrict__ ent_rel_tgts,
    // Output arenas (pos may be nullptr if skipped; neg may be nullptr if skipped)
    int32_t* __restrict__ pos_keys,
    float* __restrict__ pos_vals,
    int32_t* __restrict__ neg_keys,
    float* __restrict__ neg_vals
) {
    const int32_t b = blockIdx.x;
    if (b >= B) return;

    const uint32_t cap_mask = ht_cap - 1u;
    const size_t base = (size_t)b * (size_t)ht_cap;
    const int32_t h = q_h[b];
    const int32_t rk = q_r[b];

    const int32_t warp_in_block = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t num_warps = blockDim.x >> 5;

    // 1a. Optional direct self edge (h, rk, t)
    if (pos_keys != nullptr && include_direct_self && warp_in_block == 0) {
        int32_t* pk = pos_keys + base;
        float* pv = pos_vals + base;
        int32_t tb, te;
        if (ei_lookup_ent_rel_warp(lane, h, rk, ent_rel_indptr, ent_rel_ids, ent_rel_tgt_indptr, tb, te)) {
            const float delta = ei_noisy_or_delta(direct_self_weight, beta_1hop);
            for (int32_t ti = tb + lane; ti < te; ti += 32) {
                ei_ht_add_global(pk, pv, cap_mask, ent_rel_tgts[ti], delta);
            }
        }
    }

    // 1b. Excitatory W_RR+ equivalent relations
    if (pos_keys != nullptr && wrr_pos_indptr != nullptr) {
        int32_t* pk = pos_keys + base;
        float* pv = pos_vals + base;
        const int32_t wb = wrr_pos_indptr[rk];
        const int32_t we = wrr_pos_indptr[rk + 1];
        for (int32_t wi = wb + warp_in_block; wi < we; wi += num_warps) {
            const int32_t rp = wrr_pos_rp[wi];
            const float w = wrr_pos_val[wi];
            int32_t tb, te;
            if (!ei_lookup_ent_rel_warp(lane, h, rp, ent_rel_indptr, ent_rel_ids, ent_rel_tgt_indptr, tb, te))
                continue;
            const float div_f = ei_divisive_factor(te - tb, deg_gamma_1hop, deg_rho_1hop);
            const float delta = ei_noisy_or_delta(w * div_f, beta_1hop);
            if (delta <= 0.0f) continue;
            for (int32_t ti = tb + lane; ti < te; ti += 32) {
                const int32_t t = ent_rel_tgts[ti];
                if (t != h) {
                    ei_ht_add_global(pk, pv, cap_mask, t, delta);
                }
            }
        }
    }

    // 1c. Inhibitory W_RR- anti-Hebbian mutually exclusive relations
    if (neg_keys != nullptr && wrr_neg_indptr != nullptr) {
        int32_t* nk = neg_keys + base;
        float* nv = neg_vals + base;
        const int32_t nb = wrr_neg_indptr[rk];
        const int32_t ne = wrr_neg_indptr[rk + 1];
        for (int32_t ni = nb + warp_in_block; ni < ne; ni += num_warps) {
            const int32_t rp = wrr_neg_rp[ni];
            const float w_inh = wrr_neg_val[ni];
            if (w_inh <= 0.0f) continue;
            int32_t tb, te;
            if (!ei_lookup_ent_rel_warp(lane, h, rp, ent_rel_indptr, ent_rel_ids, ent_rel_tgt_indptr, tb, te))
                continue;
            for (int32_t ti = tb + lane; ti < te; ti += 32) {
                const int32_t t = ent_rel_tgts[ti];
                if (t != h) {
                    ei_ht_add_global(nk, nv, cap_mask, t, w_inh);
                }
            }
        }
    }
}

// ============================================================================
// 2. 2-Hop Biophysical Dendritic Shunting (Noisy-OR) + Presynaptic Divisive Norm
// ============================================================================
// mode == 0: per-path divisive Noisy-OR (fastest, direct global atomicAdd)
// mode == 1: exact per-rule conductance saturation (warp 128-slot shared HT,
//            saturates p_c(t) = min(1, sum_x w(x)) or p/(kappa+p) per rule, then
//            emits -log(1 - beta * conf * p_c(t)) across distinct rules!)
__global__ void ei_query_2hop_shunting_kernel(
    int32_t B,
    uint32_t ht_cap,
    const int32_t* __restrict__ q_h,
    const int32_t* __restrict__ q_r,
    float top_rules_fraction,
    float beta_shunt,
    float deg_gamma,
    float deg_rho1,
    float deg_rho2,
    int32_t per_rule_sat_mode, // 0 = per-path, 1 = per-rule clamp(1), 2 = per-rule Michaelis-Menten p/(kappa+p)*(1+kappa)
    float mm_kappa,
    // 2-hop WTA-verified rules CSR
    const int32_t* __restrict__ rk_r2_indptr,
    const int32_t* __restrict__ r2_ri,
    const int32_t* __restrict__ r2_rj,
    const float* __restrict__ r2_conf,
    // ERZ readout CSR
    const int32_t* __restrict__ ent_rel_indptr,
    const int32_t* __restrict__ ent_rel_ids,
    const int32_t* __restrict__ ent_rel_tgt_indptr,
    const int32_t* __restrict__ ent_rel_tgts,
    // Output arena
    int32_t* __restrict__ comp_keys,
    float* __restrict__ comp_vals
) {
    // 4 warps/block -> 128 threads/block -> 4 * 128 * 8B = 4 KB shared mem
    __shared__ int32_t sm_keys[4 * kWarpHTCap];
    __shared__ float   sm_vals[4 * kWarpHTCap];

    const int32_t b = blockIdx.x;
    if (b >= B) return;

    const uint32_t cap_mask = ht_cap - 1u;
    const size_t base = (size_t)b * (size_t)ht_cap;
    int32_t* c_keys = comp_keys + base;
    float*   c_vals = comp_vals + base;

    const int32_t h = q_h[b];
    const int32_t rk = q_r[b];

    const int32_t warp_in_block = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t num_warps = blockDim.x >> 5;
    const int32_t global_warp = (int32_t)blockIdx.y * num_warps + warp_in_block;
    const int32_t total_warps = (int32_t)gridDim.y * num_warps;

    int32_t* w_keys = sm_keys + warp_in_block * kWarpHTCap;
    float*   w_vals = sm_vals + warp_in_block * kWarpHTCap;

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

    for (int32_t r_idx = rb + global_warp; r_idx < re; r_idx += total_warps) {
        int32_t xb, xe;
        if (!ei_lookup_ent_rel_warp(lane, h, r2_ri[r_idx], ent_rel_indptr, ent_rel_ids, ent_rel_tgt_indptr, xb, xe))
            continue;
        const int32_t deg1 = xe - xb;
        const int32_t rj = r2_rj[r_idx];
        const float conf = r2_conf[r_idx];
        const float f1 = ei_divisive_factor(deg1, deg_gamma, deg_rho1);

        // Fast exact path when deg1 == 1 (all targets t are unique!), per_rule_sat_mode == 0,
        // or high fanout deg1 > 16 (avoids 128-slot shared-memory table saturation on hub graphs like Hetionet).
        if (deg1 == 1 || per_rule_sat_mode == 0 || deg1 > 16) {
            if (deg1 < 8) {
                for (int32_t xi = xb; xi < xe; ++xi) {
                    const int32_t x = ent_rel_tgts[xi];
                    int32_t tb, te;
                    if (!ei_lookup_ent_rel_warp(lane, x, rj, ent_rel_indptr, ent_rel_ids, ent_rel_tgt_indptr, tb, te))
                        continue;
                    const float f2 = ei_divisive_factor(te - tb, deg_gamma, deg_rho2);
                    const float delta = ei_noisy_or_delta(conf * f1 * f2, beta_shunt);
                    if (delta <= 0.0f) continue;
                    for (int32_t ti = tb + lane; ti < te; ti += 32) {
                        const int32_t t = ent_rel_tgts[ti];
                        if (t != h) ei_ht_add_global(c_keys, c_vals, cap_mask, t, delta);
                    }
                }
            } else {
                for (int32_t x_base = xb; x_base < xe; x_base += 32) {
                    const int32_t xi = x_base + lane;
                    int32_t my_tb = 0, my_te = 0;
                    if (xi < xe) {
                        const int32_t x = ent_rel_tgts[xi];
                        if (!ei_lookup_ent_rel(x, rj, ent_rel_indptr, ent_rel_ids, ent_rel_tgt_indptr, my_tb, my_te)) {
                            my_tb = 0;
                            my_te = 0;
                        }
                    }
                    const int32_t my_deg = my_te - my_tb;
                    uint32_t heavy_mask = __ballot_sync(0xFFFFFFFFu, my_deg >= 8);
                    while (heavy_mask) {
                        const int32_t src_lane = __ffs(heavy_mask) - 1;
                        heavy_mask &= (heavy_mask - 1u);
                        const int32_t tb = __shfl_sync(0xFFFFFFFFu, my_tb, src_lane);
                        const int32_t te = __shfl_sync(0xFFFFFFFFu, my_te, src_lane);
                        const float f2 = ei_divisive_factor(te - tb, deg_gamma, deg_rho2);
                        const float delta = ei_noisy_or_delta(conf * f1 * f2, beta_shunt);
                        if (delta > 0.0f) {
                            for (int32_t ti = tb + lane; ti < te; ti += 32) {
                                const int32_t t = ent_rel_tgts[ti];
                                if (t != h) ei_ht_add_global(c_keys, c_vals, cap_mask, t, delta);
                            }
                        }
                    }
                    if (my_deg > 0 && my_deg < 8) {
                        const float f2 = ei_divisive_factor(my_deg, deg_gamma, deg_rho2);
                        const float delta = ei_noisy_or_delta(conf * f1 * f2, beta_shunt);
                        if (delta > 0.0f) {
                            for (int32_t ti = my_tb; ti < my_te; ++ti) {
                                const int32_t t = ent_rel_tgts[ti];
                                if (t != h) ei_ht_add_global(c_keys, c_vals, cap_mask, t, delta);
                            }
                        }
                    }
                }
            }
        } else {
            // Exact per-rule conductance accumulation in warp shared HT, then saturate + Noisy-OR flush!
            // If any intermediate node x has deg2 >= 48 (hub) or shared HT fills, spill directly to global
            // so we NEVER spin linearly on a full 128-slot shared-memory table!
            for (int32_t s = lane; s < kWarpHTCap; s += 32) {
                w_keys[s] = -1;
                w_vals[s] = 0.0f;
            }
            __syncwarp();
            int32_t sm_overflow = 0;

            for (int32_t xi = xb; xi < xe; ++xi) {
                const int32_t x = ent_rel_tgts[xi];
                int32_t tb, te;
                if (!ei_lookup_ent_rel_warp(lane, x, rj, ent_rel_indptr, ent_rel_ids, ent_rel_tgt_indptr, tb, te))
                    continue;
                const int32_t deg2 = te - tb;
                const float pw = f1 * ei_divisive_factor(deg2, deg_gamma, deg_rho2);
                if (sm_overflow || deg2 >= 48) {
                    const float delta = ei_noisy_or_delta(conf * pw, beta_shunt);
                    if (delta > 0.0f) {
                        for (int32_t ti = tb + lane; ti < te; ti += 32) {
                            const int32_t t = ent_rel_tgts[ti];
                            if (t != h) ei_ht_add_global(c_keys, c_vals, cap_mask, t, delta);
                        }
                    }
                } else {
                    int32_t my_ov = 0;
                    for (int32_t ti = tb + lane; ti < te; ti += 32) {
                        const int32_t t = ent_rel_tgts[ti];
                        if (t != h) {
                            if (!ei_ht_add_smem(w_keys, w_vals, t, pw)) {
                                my_ov = 1;
                                const float delta = ei_noisy_or_delta(conf * pw, beta_shunt);
                                ei_ht_add_global(c_keys, c_vals, cap_mask, t, delta);
                            }
                        }
                    }
                    if (__any_sync(0xFFFFFFFFu, my_ov)) sm_overflow = 1;
                }
            }
            __syncwarp();

            // Saturate per-rule conductance and flush Noisy-OR log-survival to global arena
            for (int32_t s = lane; s < kWarpHTCap; s += 32) {
                const int32_t t = w_keys[s];
                if (t >= 0) {
                    float p = w_vals[s];
                    float p_sat;
                    if (per_rule_sat_mode == 1) {
                        p_sat = fminf(1.0f, p);
                    } else {
                        // Smooth Michaelis-Menten saturation scaled so p=1 -> 1/(1+kappa)*(1+kappa)=1?
                        // Standard biophysical saturation: p / (kappa + p) in [0, 1)
                        p_sat = p / (mm_kappa + p);
                    }
                    const float delta = ei_noisy_or_delta(conf * p_sat, beta_shunt);
                    if (delta > 0.0f) {
                        ei_ht_add_global(c_keys, c_vals, cap_mask, t, delta);
                    }
                }
            }
            __syncwarp();
        }
    }
}

// ============================================================================
// 3. Generalized L-Hop (L = 3..8) Biophysical Shunting + Divisive Norm
// ============================================================================
__global__ void ei_query_lhop_shunting_kernel(
    int32_t B,
    int32_t L,
    uint32_t ht_cap,
    const int32_t* __restrict__ q_h,
    const int32_t* __restrict__ q_r,
    float beta_shunt,
    float deg_gamma,
    float deg_rho,
    const int32_t* __restrict__ rk_indptr,
    const int32_t* __restrict__ body_rels, // [num_rules * L]
    const float* __restrict__ rule_conf,   // [num_rules] (already scaled by hop decay)
    const int32_t* __restrict__ ent_rel_indptr,
    const int32_t* __restrict__ ent_rel_ids,
    const int32_t* __restrict__ ent_rel_tgt_indptr,
    const int32_t* __restrict__ ent_rel_tgts,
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
    const int32_t rb = rk_indptr[rk];
    const int32_t re = rk_indptr[rk + 1];
    if (rb >= re) return;

    const int32_t warp_in_block = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t num_warps = blockDim.x >> 5;
    const int32_t global_warp = (int32_t)blockIdx.y * num_warps + warp_in_block;
    const int32_t total_warps = (int32_t)gridDim.y * num_warps;

    int32_t st_cur[kMaxHopEI];
    int32_t st_end[kMaxHopEI];
    float   st_w[kMaxHopEI];
    int32_t rels[kMaxHopEI];

    for (int32_t r_idx = rb + global_warp; r_idx < re; r_idx += total_warps) {
        const float score = rule_conf[r_idx];
        const int32_t* rptr = body_rels + (int64_t)r_idx * (int64_t)L;
        for (int32_t s = 0; s < L; ++s) rels[s] = rptr[s];

        int32_t b0, e0;
        if (!ei_lookup_ent_rel_warp(lane, h, rels[0], ent_rel_indptr, ent_rel_ids, ent_rel_tgt_indptr, b0, e0))
            continue;

        st_cur[0] = b0;
        st_end[0] = e0;
        st_w[0] = ei_divisive_factor(e0 - b0, deg_gamma, deg_rho);
        int32_t depth = 0;

        while (depth >= 0) {
            if (depth == L - 1) {
                const int32_t tb = st_cur[depth];
                const int32_t te = st_end[depth];
                const float path_w = st_w[depth];
                const float delta = ei_noisy_or_delta(score * path_w, beta_shunt);
                if (delta > 0.0f) {
                    for (int32_t ti = tb + lane; ti < te; ti += 32) {
                        const int32_t t = ent_rel_tgts[ti];
                        if (t != h) ei_ht_add_global(c_keys, c_vals, cap_mask, t, delta);
                    }
                }
                --depth;
            } else {
                if (st_cur[depth] >= st_end[depth]) {
                    --depth;
                    continue;
                }
                const int32_t x = ent_rel_tgts[st_cur[depth]++];
                if (x == h) continue;
                int32_t nb, ne;
                if (ei_lookup_ent_rel_warp(lane, x, rels[depth + 1], ent_rel_indptr, ent_rel_ids, ent_rel_tgt_indptr, nb, ne)) {
                    const float next_w = st_w[depth] * ei_divisive_factor(ne - nb, deg_gamma, deg_rho);
                    ++depth;
                    st_cur[depth] = nb;
                    st_end[depth] = ne;
                    st_w[depth] = next_w;
                }
            }
        }
    }
}

// ============================================================================
// 4. Parallel Conjunctive Dendritic Rules L_C^AND: r_p(h, t) AND r_q(h, t) => r_k(h, t)
// ============================================================================
__global__ void ei_query_conjunctive_kernel(
    int32_t B,
    uint32_t ht_cap,
    const int32_t* __restrict__ q_h,
    const int32_t* __restrict__ q_r,
    float beta_conj,
    const int32_t* __restrict__ rk_conj_indptr,
    const int32_t* __restrict__ conj_rp,
    const int32_t* __restrict__ conj_rq,
    const float* __restrict__ conj_conf,
    const int32_t* __restrict__ ent_rel_indptr,
    const int32_t* __restrict__ ent_rel_ids,
    const int32_t* __restrict__ ent_rel_tgt_indptr,
    const int32_t* __restrict__ ent_rel_tgts,
    int32_t* __restrict__ out_keys,
    float* __restrict__ out_vals
) {
    const int32_t b = blockIdx.x;
    if (b >= B) return;

    const uint32_t cap_mask = ht_cap - 1u;
    const size_t base = (size_t)b * (size_t)ht_cap;
    int32_t* o_keys = out_keys + base;
    float*   o_vals = out_vals + base;

    const int32_t h = q_h[b];
    const int32_t rk = q_r[b];
    const int32_t rb = rk_conj_indptr[rk];
    const int32_t re = rk_conj_indptr[rk + 1];
    if (rb >= re) return;

    const int32_t warp_in_block = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t num_warps = blockDim.x >> 5;

    for (int32_t r_idx = rb + warp_in_block; r_idx < re; r_idx += num_warps) {
        int32_t bp, ep, bq, eq;
        if (!ei_lookup_ent_rel_warp(lane, h, conj_rp[r_idx], ent_rel_indptr, ent_rel_ids, ent_rel_tgt_indptr, bp, ep))
            continue;
        if (!ei_lookup_ent_rel_warp(lane, h, conj_rq[r_idx], ent_rel_indptr, ent_rel_ids, ent_rel_tgt_indptr, bq, eq))
            continue;
        const float delta = ei_noisy_or_delta(conj_conf[r_idx], beta_conj);
        if (delta <= 0.0f) continue;

        // Iterate over the shorter sorted slice and binary-search the longer sorted slice
        int32_t sb = bp, se = ep, lb = bq, le = eq;
        if ((eq - bq) < (ep - bp)) {
            sb = bq; se = eq; lb = bp; le = ep;
        }
        for (int32_t i = sb + lane; i < se; i += 32) {
            const int32_t t = ent_rel_tgts[i];
            if (t != h && ei_binary_search_i32(ent_rel_tgts, lb, le, t)) {
                ei_ht_add_global(o_keys, o_vals, cap_mask, t, delta);
            }
        }
    }
}

// ============================================================================
// 5. CA3 Auto-Associative Structural Resonance:
//    h --r--> v --inv(r)--> h' (having r_k) --r_k--> t
//    Weighted by IDF(v, inv(r)) / sqrt(deg_ent(h) * deg_ent(h')) * div(deg(h', rk))
// ============================================================================
__global__ void ei_query_ca3_resonance_kernel(
    int32_t B,
    int32_t M,
    uint32_t ht_cap,
    int32_t max_v_fanout,
    const int32_t* __restrict__ q_h,
    const int32_t* __restrict__ q_r,
    const float* __restrict__ ent_deg_sqrt, // [N], sqrt(max(1, total_out_deg(e)))
    const int32_t* __restrict__ ent_rel_indptr,
    const int32_t* __restrict__ ent_rel_ids,
    const int32_t* __restrict__ ent_rel_tgt_indptr,
    const int32_t* __restrict__ ent_rel_tgts,
    int32_t* __restrict__ out_keys,
    float* __restrict__ out_vals
) {
    const int32_t b = blockIdx.x;
    if (b >= B) return;

    const uint32_t cap_mask = ht_cap - 1u;
    const size_t base = (size_t)b * (size_t)ht_cap;
    int32_t* o_keys = out_keys + base;
    float*   o_vals = out_vals + base;

    const int32_t h = q_h[b];
    const int32_t rk = q_r[b];
    const float h_norm = ent_deg_sqrt[h];

    const int32_t rel_lo = ent_rel_indptr[h];
    const int32_t rel_hi = ent_rel_indptr[h + 1];
    if (rel_lo >= rel_hi) return;

    const int32_t warp_in_block = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t num_warps = blockDim.x >> 5;
    const int32_t global_warp = (int32_t)blockIdx.y * num_warps + warp_in_block;
    const int32_t total_warps = (int32_t)gridDim.y * num_warps;

    // Distribute h's incident relations across warps (multi-block split for high-degree hubs)
    for (int32_t ri_pos = rel_lo + global_warp; ri_pos < rel_hi; ri_pos += total_warps) {
        const int32_t r = ent_rel_ids[ri_pos];
        const int32_t r_inv = (r < M) ? (r + M) : (r - M);
        const int32_t vb = ent_rel_tgt_indptr[ri_pos];
        const int32_t ve = ent_rel_tgt_indptr[ri_pos + 1];
        const int32_t deg_hv = ve - vb;
        if (deg_hv <= 0 || deg_hv > max_v_fanout) continue;

        for (int32_t vi = vb; vi < ve; ++vi) {
            const int32_t v = ent_rel_tgts[vi];
            int32_t hb, he;
            if (!ei_lookup_ent_rel_warp(lane, v, r_inv, ent_rel_indptr, ent_rel_ids, ent_rel_tgt_indptr, hb, he))
                continue;
            const int32_t deg_vh = he - hb;
            if (deg_vh <= 1 || deg_vh > max_v_fanout) continue;
            // Inverse-document-frequency weight for shared anchor (r, v)
            const float idf = 1.0f / (1.0f + logf((float)deg_vh));

            // Each lane inspects one analogous head h'
            for (int32_t hi_pos = hb + lane; hi_pos < he; hi_pos += 32) {
                const int32_t hp = ent_rel_tgts[hi_pos];
                if (hp == h) continue;
                int32_t tb, te;
                if (!ei_lookup_ent_rel(hp, rk, ent_rel_indptr, ent_rel_ids, ent_rel_tgt_indptr, tb, te))
                    continue;
                const int32_t deg_t = te - tb;
                if (deg_t > max_v_fanout) continue;
                const float sim = idf / (h_norm * ent_deg_sqrt[hp]);
                const float w_step = sim * rsqrtf((float)deg_t);
                for (int32_t ti = tb; ti < te; ++ti) {
                    const int32_t t = ent_rel_tgts[ti];
                    if (t != h) {
                        ei_ht_add_global(o_keys, o_vals, cap_mask, t, w_step);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 6. Warp-ballot compact & simultaneous reset of sparse arena
// ============================================================================
__global__ void ei_compact_arena_kernel(
    int32_t B,
    int32_t ht_cap,
    int32_t* __restrict__ keys,
    float* __restrict__ vals,
    int32_t* __restrict__ out_b,
    int32_t* __restrict__ out_e,
    float* __restrict__ out_v,
    int32_t* __restrict__ out_cnt
) {
    const int32_t b = blockIdx.x;
    if (b >= B) return;
    const size_t base = (size_t)b * (size_t)ht_cap;
    int32_t* bk = keys + base;
    float*   bv = vals + base;
    const int32_t lane = threadIdx.x & 31;

    for (int32_t idx = threadIdx.x; idx < ht_cap; idx += blockDim.x) {
        const int32_t k = bk[idx];
        const bool occ = (k >= 0);
        float v = 0.0f;
        if (occ) {
            v = bv[idx];
            bk[idx] = -1;
            bv[idx] = 0.0f;
        }
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, occ && v > 0.0f);
        if (mask) {
            int32_t leader = __ffs(mask) - 1;
            int32_t base_off = 0;
            if (lane == leader) {
                base_off = atomicAdd(out_cnt, __popc(mask));
            }
            base_off = __shfl_sync(0xFFFFFFFFu, base_off, leader);
            if (occ && v > 0.0f) {
                int32_t my_pos = base_off + __popc(mask & ((1u << lane) - 1u));
                out_b[my_pos] = b;
                out_e[my_pos] = k;
                out_v[my_pos] = v;
            }
        }
    }
}

} // anonymous namespace

extern "C" {

int launch_ei_query_1hop_shunting(
    int32_t B,
    int32_t ht_cap,
    const void* q_h,
    const void* q_r,
    int32_t include_direct_self,
    float direct_self_weight,
    float beta_1hop,
    float deg_gamma_1hop,
    float deg_rho_1hop,
    const void* wrr_pos_indptr,
    const void* wrr_pos_rp,
    const void* wrr_pos_val,
    const void* wrr_neg_indptr,
    const void* wrr_neg_rp,
    const void* wrr_neg_val,
    const void* ent_rel_indptr,
    const void* ent_rel_ids,
    const void* ent_rel_tgt_indptr,
    const void* ent_rel_tgts,
    void* pos_keys,
    void* pos_vals,
    void* neg_keys,
    void* neg_vals
) {
    if (B <= 0) return 0;
    ei_query_1hop_shunting_kernel<<<B, 128>>>(
        B, (uint32_t)ht_cap,
        (const int32_t*)q_h, (const int32_t*)q_r,
        include_direct_self, direct_self_weight,
        beta_1hop, deg_gamma_1hop, deg_rho_1hop,
        (const int32_t*)wrr_pos_indptr, (const int32_t*)wrr_pos_rp, (const float*)wrr_pos_val,
        (const int32_t*)wrr_neg_indptr, (const int32_t*)wrr_neg_rp, (const float*)wrr_neg_val,
        (const int32_t*)ent_rel_indptr, (const int32_t*)ent_rel_ids,
        (const int32_t*)ent_rel_tgt_indptr, (const int32_t*)ent_rel_tgts,
        (int32_t*)pos_keys, (float*)pos_vals,
        (int32_t*)neg_keys, (float*)neg_vals
    );
    return (int)cudaGetLastError();
}

int launch_ei_query_2hop_shunting(
    int32_t B,
    int32_t ht_cap,
    const void* q_h,
    const void* q_r,
    float top_rules_fraction,
    float beta_shunt,
    float deg_gamma,
    float deg_rho1,
    float deg_rho2,
    int32_t per_rule_sat_mode,
    float mm_kappa,
    const void* rk_r2_indptr,
    const void* r2_ri,
    const void* r2_rj,
    const void* r2_conf,
    const void* ent_rel_indptr,
    const void* ent_rel_ids,
    const void* ent_rel_tgt_indptr,
    const void* ent_rel_tgts,
    void* comp_keys,
    void* comp_vals
) {
    if (B <= 0) return 0;
    int32_t split_y = (B <= 64) ? 4 : ((B <= 256) ? 2 : 1);
    dim3 grid(B, split_y);
    ei_query_2hop_shunting_kernel<<<grid, 128>>>(
        B, (uint32_t)ht_cap,
        (const int32_t*)q_h, (const int32_t*)q_r,
        top_rules_fraction, beta_shunt, deg_gamma, deg_rho1, deg_rho2,
        per_rule_sat_mode, mm_kappa,
        (const int32_t*)rk_r2_indptr, (const int32_t*)r2_ri, (const int32_t*)r2_rj, (const float*)r2_conf,
        (const int32_t*)ent_rel_indptr, (const int32_t*)ent_rel_ids,
        (const int32_t*)ent_rel_tgt_indptr, (const int32_t*)ent_rel_tgts,
        (int32_t*)comp_keys, (float*)comp_vals
    );
    return (int)cudaGetLastError();
}

int launch_ei_query_lhop_shunting(
    int32_t B,
    int32_t L,
    int32_t ht_cap,
    const void* q_h,
    const void* q_r,
    float beta_shunt,
    float deg_gamma,
    float deg_rho,
    const void* rk_indptr,
    const void* body_rels,
    const void* rule_conf,
    const void* ent_rel_indptr,
    const void* ent_rel_ids,
    const void* ent_rel_tgt_indptr,
    const void* ent_rel_tgts,
    void* comp_keys,
    void* comp_vals
) {
    if (B <= 0 || L < 2 || L > kMaxHopEI) return 0;
    int32_t split_y = (B <= 64) ? 4 : ((B <= 256) ? 2 : 1);
    dim3 grid(B, split_y);
    ei_query_lhop_shunting_kernel<<<grid, 128>>>(
        B, L, (uint32_t)ht_cap,
        (const int32_t*)q_h, (const int32_t*)q_r,
        beta_shunt, deg_gamma, deg_rho,
        (const int32_t*)rk_indptr, (const int32_t*)body_rels, (const float*)rule_conf,
        (const int32_t*)ent_rel_indptr, (const int32_t*)ent_rel_ids,
        (const int32_t*)ent_rel_tgt_indptr, (const int32_t*)ent_rel_tgts,
        (int32_t*)comp_keys, (float*)comp_vals
    );
    return (int)cudaGetLastError();
}

int launch_ei_query_conjunctive(
    int32_t B,
    int32_t ht_cap,
    const void* q_h,
    const void* q_r,
    float beta_conj,
    const void* rk_conj_indptr,
    const void* conj_rp,
    const void* conj_rq,
    const void* conj_conf,
    const void* ent_rel_indptr,
    const void* ent_rel_ids,
    const void* ent_rel_tgt_indptr,
    const void* ent_rel_tgts,
    void* out_keys,
    void* out_vals
) {
    if (B <= 0) return 0;
    ei_query_conjunctive_kernel<<<B, 128>>>(
        B, (uint32_t)ht_cap,
        (const int32_t*)q_h, (const int32_t*)q_r,
        beta_conj,
        (const int32_t*)rk_conj_indptr, (const int32_t*)conj_rp, (const int32_t*)conj_rq, (const float*)conj_conf,
        (const int32_t*)ent_rel_indptr, (const int32_t*)ent_rel_ids,
        (const int32_t*)ent_rel_tgt_indptr, (const int32_t*)ent_rel_tgts,
        (int32_t*)out_keys, (float*)out_vals
    );
    return (int)cudaGetLastError();
}

int launch_ei_query_ca3_resonance(
    int32_t B,
    int32_t M,
    int32_t ht_cap,
    int32_t max_v_fanout,
    const void* q_h,
    const void* q_r,
    const void* ent_deg_sqrt,
    const void* ent_rel_indptr,
    const void* ent_rel_ids,
    const void* ent_rel_tgt_indptr,
    const void* ent_rel_tgts,
    void* out_keys,
    void* out_vals
) {
    if (B <= 0) return 0;
    dim3 grid(B, 2);
    ei_query_ca3_resonance_kernel<<<grid, 256>>>(
        B, M, (uint32_t)ht_cap, max_v_fanout,
        (const int32_t*)q_h, (const int32_t*)q_r,
        (const float*)ent_deg_sqrt,
        (const int32_t*)ent_rel_indptr, (const int32_t*)ent_rel_ids,
        (const int32_t*)ent_rel_tgt_indptr, (const int32_t*)ent_rel_tgts,
        (int32_t*)out_keys, (float*)out_vals
    );
    return (int)cudaGetLastError();
}

int launch_ei_compact_arena(
    int32_t B,
    int32_t ht_cap,
    void* keys,
    void* vals,
    void* out_b,
    void* out_e,
    void* out_v,
    void* out_cnt
) {
    if (B <= 0) return 0;
    ei_compact_arena_kernel<<<B, 256>>>(
        B, ht_cap,
        (int32_t*)keys, (float*)vals,
        (int32_t*)out_b, (int32_t*)out_e, (float*)out_v, (int32_t*)out_cnt
    );
    return (int)cudaGetLastError();
}

} // extern "C"
