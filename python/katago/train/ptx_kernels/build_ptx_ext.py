"""AOT / JIT builder for KataGo Blackwell (sm_100a, CUDA 12.9) PTX custom CUDA ops.

Usage (AOT build):
    python -m katago.train.ptx_kernels.build_ptx_ext [--verbose] [--force] [--arch sm_100a]

Environment overrides:
    KATAGO_PTX_CUDA_ARCH  Target SM architecture (e.g., sm_100a, sm_90a, sm_89).
    KATAGO_PTX_BUILD_DIR  Directory for compiled object files and .so cache.
    KATAGO_PTX_VERBOSE    Set to "1" to enable verbose nvcc/ptxas output.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from typing import Optional

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
EXT_NAME = "katago_ptx_ext"

_SOURCE_NAMES = (
    "binding.cpp",
    "rmsnorm_ptx.cu",
    "muon_apply_ptx.cu",
    "board_attn_ptx.cu",
    "rope_qkn_ptx.cu",
    "swiglu_ptx.cu",
    "fused_rope_attn_ptx.cu",
)
_HEADER_NAMES = ("ptx_kernels.h",)

_LOADED_SO_PATH: Optional[str] = None


def _ensure_cuda_env() -> Optional[str]:
    """Ensure CUDA_HOME and PATH contain the CUDA toolkit bin directory (nvcc)."""
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home and not os.path.isfile(os.path.join(cuda_home, "bin", "nvcc")):
        cuda_home = None

    if cuda_home is None:
        for candidate in ("/usr/local/cuda-12.9", "/usr/local/cuda"):
            if os.path.isfile(os.path.join(candidate, "bin", "nvcc")):
                cuda_home = candidate
                break

    if cuda_home is None:
        nvcc_path = shutil.which("nvcc")
        if nvcc_path:
            cuda_home = os.path.dirname(os.path.dirname(os.path.realpath(nvcc_path)))

    if cuda_home is not None:
        os.environ["CUDA_HOME"] = cuda_home
        cuda_bin = os.path.join(cuda_home, "bin")
        path_entries = os.environ.get("PATH", "").split(os.pathsep)
        if cuda_bin not in path_entries:
            os.environ["PATH"] = cuda_bin + os.pathsep + os.environ.get("PATH", "")

    if "MAX_JOBS" not in os.environ:
        os.environ["MAX_JOBS"] = str(min(os.cpu_count() or 4, 8))

    return cuda_home


def _normalize_arch(arch: str) -> str:
    """Normalize 'sm_100a' / 'compute_100a' / '10.0a' / '100a' -> '100a'."""
    s = arch.strip().lower()
    for prefix in ("sm_", "compute_"):
        if s.startswith(prefix):
            s = s[len(prefix):]
    if "." in s:
        # e.g. "10.0a" -> "100a", "9.0a" -> "90a", "8.9" -> "89"
        s = s.replace(".", "")
    return s


def detect_cuda_arch(override: Optional[str] = None) -> str:
    """Detect optimal SM architecture code (e.g., '100a' on B200, '90a' on H100/H200, '89' on Ada)."""
    env_arch = override or os.environ.get("KATAGO_PTX_CUDA_ARCH")
    if env_arch:
        return _normalize_arch(env_arch)

    import torch

    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        if major == 10:
            return "100a"
        if major == 12:
            return "120a"
        if major == 9 and minor == 0:
            return "90a"
        if major == 8 and minor == 9:
            return "89"
        return f"{major}{minor}"

    # Default target for AOT compilation when no GPU is visible.
    return "100a"


def _get_build_dir(arch: str) -> str:
    env_dir = os.environ.get("KATAGO_PTX_BUILD_DIR")
    if env_dir:
        build_dir = os.path.join(env_dir, f"sm_{arch}")
        os.makedirs(build_dir, exist_ok=True)
        return build_dir

    local_dir = os.path.join(_THIS_DIR, "_build", f"sm_{arch}")
    try:
        os.makedirs(local_dir, exist_ok=True)
        if os.access(local_dir, os.W_OK):
            return local_dir
    except OSError:
        pass

    uid = os.getuid() if hasattr(os, "getuid") else 0
    tmp_dir = os.path.join(tempfile.gettempdir(), f"katago_ptx_build_{uid}", f"sm_{arch}")
    os.makedirs(tmp_dir, exist_ok=True)
    return tmp_dir


def _is_prebuilt_fresh(so_path: str, tracked_files: list[str]) -> bool:
    if not os.path.isfile(so_path):
        return False
    so_mtime = os.path.getmtime(so_path)
    return all(os.path.getmtime(p) <= so_mtime for p in tracked_files)


def build_and_load(
    verbose: bool = False,
    force_rebuild: bool = False,
    arch: Optional[str] = None,
) -> str:
    """Compile (if needed) and load the katago_ptx custom ops shared library.

    Returns the absolute path to the loaded `.so` file.
    """
    global _LOADED_SO_PATH
    if _LOADED_SO_PATH is not None and not force_rebuild:
        return _LOADED_SO_PATH

    import torch

    _ensure_cuda_env()
    arch_code = detect_cuda_arch(arch)
    build_dir = _get_build_dir(arch_code)
    so_path = os.path.join(build_dir, f"{EXT_NAME}.so")

    sources = [os.path.join(_THIS_DIR, name) for name in _SOURCE_NAMES]
    headers = [os.path.join(_THIS_DIR, name) for name in _HEADER_NAMES]
    tracked = sources + headers
    missing = [p for p in tracked if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(
            f"Missing PTX kernel source/header files: {', '.join(missing)}"
        )

    if not force_rebuild and _is_prebuilt_fresh(so_path, tracked):
        torch.ops.load_library(so_path)
        _LOADED_SO_PATH = so_path
        return so_path

    if force_rebuild:
        for fname in os.listdir(build_dir):
            fpath = os.path.join(build_dir, fname)
            if os.path.isfile(fpath) and (
                fname.endswith((".o", ".so", ".ninja")) or fname == ".ninja_deps"
            ):
                try:
                    os.remove(fpath)
                except OSError:
                    pass

    from torch.utils.cpp_extension import load

    is_verbose = verbose or os.environ.get("KATAGO_PTX_VERBOSE") == "1"
    extra_cflags = ["-O3", "-std=c++17"]
    extra_cuda_cflags = [
        f"-gencode=arch=compute_{arch_code},code=sm_{arch_code}",
        "-O3",
        "--use_fast_math",
        "-lineinfo",
        "--ptxas-options=-v",
        "-std=c++17",
        "--expt-relaxed-constexpr",
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "-U__CUDA_NO_HALF2_OPERATORS__",
        "-U__CUDA_NO_BFLOAT162_OPERATORS__",
    ]

    load(
        name=EXT_NAME,
        sources=sources,
        extra_include_paths=[_THIS_DIR],
        extra_cflags=extra_cflags,
        extra_cuda_cflags=extra_cuda_cflags,
        build_directory=build_dir,
        is_python_module=False,
        with_cuda=True,
        verbose=is_verbose,
    )

    if not os.path.isfile(so_path):
        raise RuntimeError(f"Expected compiled shared library not found at {so_path}")

    _LOADED_SO_PATH = so_path
    return so_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build and verify KataGo Blackwell PTX CUDA extension."
    )
    parser.add_argument("--verbose", action="store_true", help="Print nvcc/ptxas build output")
    parser.add_argument("--force", action="store_true", help="Force clean rebuild")
    parser.add_argument("--arch", type=str, default=None, help="Target arch (e.g. sm_100a, sm_90a, sm_89)")
    args = parser.parse_args()

    so_path = build_and_load(verbose=args.verbose, force_rebuild=args.force, arch=args.arch)
    import torch

    ops = (
        "rmsnorm_fwd",
        "add_rmsnorm_fwd",
        "rmsnorm_bwd",
        "board_attn_varlen_fwd",
        "board_attn_varlen_bwd",
        "rope_qkn_packed_fwd",
        "rope_qkn_packed_bwd",
        "muon_apply_floored_wd",
        "swiglu_fwd",
        "swiglu_bwd_intermediates",
        "fused_rope_attn_packed_fwd",
        "fused_rope_attn_packed_bwd",
    )
    for op_name in ops:
        if not hasattr(torch.ops.katago_ptx, op_name):
            raise RuntimeError(f"Missing expected op katago_ptx::{op_name} after loading {so_path}")
    print(f"Built and loaded {so_path} ({len(ops)} ops registered under torch.ops.katago_ptx)")


if __name__ == "__main__":
    main()
