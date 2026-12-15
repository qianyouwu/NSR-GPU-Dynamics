"""Shared build step for the CUDA libraries of the NSR GPU implementations.

Compile every ``.cu`` file that has a Python loader into ``NSR/lib*.so``.
By default, builds multi-architecture fatbins (cubins + forward-compatible PTX)
covering common datacenter/desktop/Colab GPUs (T4 sm_75, A100 sm_80, RTX 30xx
sm_86, L4/RTX 40xx sm_89, H100 sm_90, plus Blackwell sm_100/sm_120 when
supported by nvcc) so the resulting ``.so`` files run across GPUs without
recompiling:

    python NSR/build_cuda.py                        # build all (multi-arch fatbin)
    python NSR/build_cuda.py dynamic                # only nsr_dynamic_scalable.cu
    python NSR/build_cuda.py --arch sm_89           # single-arch fast build
    python NSR/build_cuda.py --archs sm_75,sm_86,sm_89
    python NSR/build_cuda.py --list

The compilation is done into a temporary file which replaces the library only when nvcc succeeds,
so a failed build never leaves a broken ``.so`` next to the Python code.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

HERE = Path(__file__).resolve().parent
# target -> (source .cu, output .so, extra compiler flags)
TARGETS: dict[str, Tuple[str, str, Tuple[str, ...]]] = {
    "dynamic": ("nsr_dynamic_scalable.cu", "libnsr_dynamic_scalable.so", ("-Xcompiler", "-fPIC")),
    "scalable": ("nsr_scalable_kernels.cu", "libnsr_scalable.so", ("-Xcompiler", "-fPIC")),
    "gpu": ("nsr_gpu_kernels.cu", "libnsr_gpu.so", ("-Xcompiler", "-fPIC")),
    "kernels": ("nsr_kernels.cu", "libnsr_kernels.so", ("-Xcompiler", "-fPIC,-fopenmp")),
    "ei": ("nsr_ei_kernels.cu", "libnsr_ei.so", ("-Xcompiler", "-fPIC")),
}

# Desired multi-arch fatbin targets (filtered to those supported by the active nvcc):
#   sm_75: T4 / RTX 20xx (Turing)
#   sm_80: A100 (Ampere)
#   sm_86: RTX 30xx / A10 (Ampere)
#   sm_89: L4 / RTX 40xx (Ada Lovelace)
#   sm_90: H100 (Hopper)
#   sm_100: B200 (Blackwell datacenter, CUDA >= 12.8)
#   sm_120: G4 / RTX PRO 6000 / RTX 50xx (Blackwell workstation/consumer, CUDA >= 12.8)
DEFAULT_FATBIN_ARCHS: Tuple[str, ...] = (
    "sm_75",
    "sm_80",
    "sm_86",
    "sm_89",
    "sm_90",
    "sm_100",
    "sm_120",
)


def find_nvcc() -> str:
    for cand in (
        shutil.which("nvcc"),
        "/usr/local/cuda/bin/nvcc",
        "/usr/local/cuda-13.0/bin/nvcc",
        "/opt/cuda/bin/nvcc",
    ):
        if cand and Path(cand).exists():
            return cand
    raise FileNotFoundError("nvcc not found; install the CUDA toolkit or add it to PATH")


def _nvcc_supported_archs(nvcc: str) -> set[str]:
    """Query virtual/real architectures supported by ``nvcc`` (e.g. ``{'sm_75', 'sm_80', ...}``)."""
    proc = subprocess.run([nvcc, "--list-gpu-code"], capture_output=True, text=True)
    if proc.returncode == 0 and proc.stdout.strip():
        return {line.strip() for line in proc.stdout.splitlines() if line.strip().startswith("sm_")}
    # Fallback: parse CUDA version from `nvcc --version`
    ver = subprocess.run([nvcc, "--version"], capture_output=True, text=True)
    m = re.search(r"release\s+(\d+)\.(\d+)", ver.stdout)
    major, minor = (int(m.group(1)), int(m.group(2))) if m else (12, 0)
    archs = {"sm_75", "sm_80", "sm_86", "sm_89", "sm_90"}
    if (major, minor) >= (12, 8):
        archs.update({"sm_100", "sm_120"})
    return archs


def _normalize_arch(arch: str) -> str:
    a = arch.strip()
    if a.startswith("compute_"):
        a = "sm_" + a[len("compute_"):]
    elif a.isdigit():
        a = "sm_" + a
    if not re.fullmatch(r"sm_\d+[a-z]?", a):
        raise SystemExit(f"invalid CUDA architecture {arch!r} (expected e.g. sm_86 or 86)")
    return a


def resolve_gencode_flags(
    nvcc: str,
    archs: Sequence[str] | None = None,
    *,
    embed_ptx: bool = True,
) -> Tuple[List[str], List[str]]:
    """Build ``-gencode`` flags for a multi-arch fatbin (cubin per arch + PTX on highest arch)."""
    supported = _nvcc_supported_archs(nvcc)
    if archs is None:
        chosen = [a for a in DEFAULT_FATBIN_ARCHS if (not supported or a in supported)]
        if not chosen:
            chosen = ["sm_86"]
    else:
        chosen = []
        for raw in archs:
            a = _normalize_arch(raw)
            if supported and a not in supported:
                raise SystemExit(
                    f"architecture {a!r} is not supported by {nvcc} "
                    f"(supported: {', '.join(sorted(supported))})"
                )
            if a not in chosen:
                chosen.append(a)

    # Sort numerically by SM number so the highest arch gets forward-compatible PTX
    chosen.sort(key=lambda s: int(re.sub(r"[^0-9]", "", s)))
    flags: List[str] = []
    for a in chosen:
        num = a[len("sm_"):]
        flags += ["-gencode", f"arch=compute_{num},code=sm_{num}"]
    if embed_ptx and chosen:
        top_num = chosen[-1][len("sm_"):]
        flags += ["-gencode", f"arch=compute_{top_num},code=compute_{top_num}"]
    return flags, chosen


def build(
    name: str,
    arch: str | None = None,
    *,
    archs: Sequence[str] | None = None,
    embed_ptx: bool = True,
) -> Path:
    src, lib, extra_flags = TARGETS[name]
    nvcc = find_nvcc()
    out = HERE / lib
    req_archs: Sequence[str] | None = [arch] if arch is not None else archs
    gencode_flags, chosen = resolve_gencode_flags(nvcc, req_archs, embed_ptx=embed_ptx)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_out = Path(tmp) / lib
        cmd = [
            nvcc, "-O3", *gencode_flags, "-std=c++17", "-diag-suppress", "780",
            "-shared", *extra_flags, str(HERE / src), "-o", str(tmp_out),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            sys.stderr.write(proc.stderr)
            raise SystemExit(f"nvcc failed for {src} (exit {proc.returncode})")
        shutil.copy2(tmp_out, out)
    ptx_note = f"+PTX({chosen[-1]})" if (embed_ptx and chosen) else ""
    print(f"built {out.name} ({out.stat().st_size / 1e6:.2f} MB) [{', '.join(chosen)}{ptx_note}]")
    return out


def main(argv: list[str]) -> int:
    if "--list" in argv:
        for key, (src, lib, _extra) in TARGETS.items():
            print(f"{key:10s} {src} -> {lib}")
        return 0
    archs: List[str] | None = None
    embed_ptx = True
    names: List[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--arch":
            i += 1
            if i >= len(argv):
                raise SystemExit("--arch requires an argument (e.g. --arch sm_89)")
            archs = [argv[i]]
        elif tok == "--archs":
            i += 1
            if i >= len(argv):
                raise SystemExit("--archs requires a comma-separated list (e.g. --archs sm_75,sm_80,sm_86,sm_89)")
            archs = [a for a in argv[i].split(",") if a.strip()]
        elif tok == "--no-ptx":
            embed_ptx = False
        elif tok.startswith("--"):
            raise SystemExit(f"unknown option {tok!r}")
        else:
            names.append(tok)
        i += 1

    if not names:
        names = list(TARGETS)
    for name in names:
        if name not in TARGETS:
            raise SystemExit(f"unknown target {name!r}; choose from {sorted(TARGETS)}")
        build(name, archs=archs, embed_ptx=embed_ptx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
