"""RDNA 2 architecture detection and on-demand HIP kernel compilation for rdna2-bf16."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import sysconfig
from typing import Optional

SUPPORTED_RDNA2_ARCHES = (
    "gfx1030",
    "gfx1031",
    "gfx1032",
    "gfx1034",
    "gfx1035",
    "gfx1036",
)

BASE_HIPCC_FLAGS = (
    "-O3",
    "-Wall",
    "-Wextra",
    "-std=c++17",
    "-fPIC",
    "-shared",
)

KERNEL_SPECS: dict[str, tuple[str, tuple[str, ...]]] = {
    "control": ("linear", ()),
    "reg8x8": ("linear_reg8x8", ("-DBF16_REG_ROWS=8", "-DBF16_REG_COLS=8")),
    "m128": (
        "linear_m128",
        (
            "-DBF16_ROWS=128",
            "-DBF16_REG_ROWS=8",
            "-DBF16_REG_COLS=8",
            "-DBF16_VEC_EPILOGUE=1",
            "-DBF16_MIN_WAVES_PER_EU=6",
        ),
    ),
}


def normalize_arch(arch: str) -> str:
    """Strip ROCm target features (e.g. 'gfx1030:sramecc-:xnack-' -> 'gfx1030')."""
    return arch.split(":", 1)[0].strip()


def is_rdna2_arch(arch: str) -> bool:
    """Return True for supported RDNA 2 (gfx103x) GPU targets."""
    return normalize_arch(arch) in SUPPORTED_RDNA2_ARCHES


def validate_arch(arch: str) -> str:
    norm = normalize_arch(arch)
    if not is_rdna2_arch(norm):
        raise ValueError(
            f"unsupported GPU architecture {arch!r}; expected an RDNA 2 target in "
            f"{list(SUPPORTED_RDNA2_ARCHES)}"
        )
    return norm


def detect_arch(device: Optional[int] = None) -> str:
    """Determine target RDNA 2 offload arch from env override or active ROCm device."""
    env_arch = os.environ.get("RDNA2_OFFLOAD_ARCH", "").strip()
    if env_arch:
        return validate_arch(env_arch)
    import torch

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError(
            "ROCm GPU unavailable; set RDNA2_OFFLOAD_ARCH (e.g. gfx1030) to build offline"
        )
    idx = torch.cuda.current_device() if device is None else device
    props = torch.cuda.get_device_properties(idx)
    return validate_arch(props.gcnArchName)


def library_filename(kernel: str, arch: str = "gfx1030") -> str:
    """Return compiled library filename for a kernel and RDNA 2 target arch.

    gfx1030 uses the historical names ('linear.so', 'linear_reg8x8.so') for full
    compatibility with existing tooling; other RDNA 2 arches are arch-suffixed
    (e.g. 'linear_gfx1031.so', 'linear_reg8x8_gfx1031.so') to prevent collisions.
    """
    if kernel not in KERNEL_SPECS:
        raise ValueError(f"unknown BF16 kernel: {kernel!r}; expected one of {sorted(KERNEL_SPECS)}")
    norm_arch = validate_arch(arch)
    stem, _ = KERNEL_SPECS[kernel]
    if norm_arch == "gfx1030":
        return f"{stem}.so"
    return f"{stem}_{norm_arch}.so"


def kernel_for_library_name(library_name: str) -> Optional[str]:
    """Map a known compiled library filename back to its kernel spec name, or None."""
    name = Path(library_name).name
    if not name.endswith(".so"):
        return None
    stem = name[:-3]
    for kernel, (base_stem, _) in KERNEL_SPECS.items():
        if stem == base_stem:
            return kernel
        for arch in SUPPORTED_RDNA2_ARCHES:
            if stem == f"{base_stem}_{arch}":
                return kernel
    return None


def source_path() -> Path:
    """Locate linear.hip in the source checkout, editable install, or wheel data dir."""
    candidates = [
        Path(__file__).resolve().with_name("linear.hip"),
        Path(sys.prefix) / "share" / "rdna2-bf16" / "linear.hip",
    ]
    data_dir = sysconfig.get_path("data")
    if data_dir:
        candidates.append(Path(data_dir) / "share" / "rdna2-bf16" / "linear.hip")
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        "could not locate linear.hip; checked: " + ", ".join(str(p) for p in candidates)
    )


def default_cache_dir(module_dir: Optional[Path] = None) -> Path:
    """Return output directory for compiled .so files.

    Prefers RDNA2_CACHE_DIR if set; otherwise uses module_dir when it is writable
    and sits next to linear.hip (source checkout / editable install); otherwise
    falls back to ~/.cache/rdna2-bf16 (e.g. read-only wheel installs).
    """
    env_dir = os.environ.get("RDNA2_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    mdir = Path(__file__).resolve().parent if module_dir is None else Path(module_dir)
    if (mdir / "linear.hip").is_file() and os.access(mdir, os.W_OK):
        return mdir
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "rdna2-bf16"


def find_hipcc() -> str:
    hipcc = shutil.which("hipcc")
    if hipcc:
        return hipcc
    fallback = Path("/opt/rocm/bin/hipcc")
    if fallback.is_file() and os.access(fallback, os.X_OK):
        return str(fallback)
    raise RuntimeError("hipcc not found in PATH or /opt/rocm/bin/hipcc; install ROCm to build kernels")


def auto_build_enabled() -> bool:
    return os.environ.get("RDNA2_AUTO_BUILD", "1").strip().lower() not in ("0", "false", "no", "off")


def build_library(
    kernel: str,
    *,
    arch: Optional[str] = None,
    out_dir: Optional[Path] = None,
    force: bool = False,
) -> Path:
    """Compile a kernel variant from linear.hip atomically for the target RDNA 2 arch."""
    if kernel not in KERNEL_SPECS:
        raise ValueError(f"unknown BF16 kernel: {kernel!r}; expected one of {sorted(KERNEL_SPECS)}")
    target_arch = validate_arch(arch) if arch is not None else detect_arch()
    dest_dir = default_cache_dir() if out_dir is None else Path(out_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dst = dest_dir / library_filename(kernel, target_arch)
    if dst.is_file() and not force:
        return dst

    src = source_path()
    hipcc = find_hipcc()
    _, extra_flags = KERNEL_SPECS[kernel]
    tmp = dest_dir / f".{dst.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    cmd = [
        hipcc,
        *BASE_HIPCC_FLAGS,
        f"--offload-arch={target_arch}",
        *extra_flags,
        str(src),
        "-o",
        str(tmp),
    ]
    try:
        subprocess.run(cmd, check=True)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return dst


def resolve_library_path(
    library_name: str,
    *,
    arch: str,
    module_dir: Optional[Path] = None,
    auto_build: Optional[bool] = None,
) -> Path:
    """Resolve (and optionally auto-build) the compiled library for the given arch.

    Unknown library names (not matching KERNEL_SPECS) are never auto-built and
    raise FileNotFoundError if absent in module_dir.
    """
    norm_arch = validate_arch(arch)
    mdir = Path(__file__).resolve().parent if module_dir is None else Path(module_dir)
    kernel = kernel_for_library_name(library_name)
    if kernel is None:
        direct = mdir / library_name
        if direct.is_file():
            return direct
        raise FileNotFoundError(f"missing compiled HIP library: {direct}")

    target_name = library_filename(kernel, norm_arch)
    # 1. Check module_dir first (covers source checkouts and isolated candidate builds)
    local_candidate = mdir / target_name
    if local_candidate.is_file():
        return local_candidate

    # 2. Check cache dir (covers read-only wheel installs and RDNA2_CACHE_DIR overrides)
    cdir = default_cache_dir(mdir)
    cached_candidate = cdir / target_name
    if cached_candidate.is_file():
        return cached_candidate

    # 3. Auto-build on demand if enabled
    should_build = auto_build_enabled() if auto_build is None else bool(auto_build)
    if should_build:
        return build_library(kernel, arch=norm_arch, out_dir=cdir)

    raise FileNotFoundError(f"missing compiled HIP library: {cached_candidate}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build rdna2-bf16 HIP kernel libraries")
    parser.add_argument(
        "--arch",
        default=None,
        help="Target RDNA 2 offload arch (e.g. gfx1030, gfx1031, gfx1032). Defaults to RDNA2_OFFLOAD_ARCH or active GPU.",
    )
    parser.add_argument(
        "--kernel",
        choices=("all", *KERNEL_SPECS.keys()),
        default="all",
        help="Which kernel library to build (default: all).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for compiled .so files (default: package dir if writable, else ~/.cache/rdna2-bf16).",
    )
    parser.add_argument("--force", action="store_true", help="Rebuild even if the .so already exists.")
    args = parser.parse_args(argv)

    arch = validate_arch(args.arch) if args.arch else detect_arch()
    kernels = list(KERNEL_SPECS.keys()) if args.kernel == "all" else [args.kernel]
    for k in kernels:
        path = build_library(k, arch=arch, out_dir=args.out_dir, force=args.force)
        print(f"built {k} ({arch}): {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
