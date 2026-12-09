"""Verify the ser-hack environment: CUDA, GPU, fp16 autocast, and that every dependency imports.

Exits non-zero if any check fails.
"""

from __future__ import annotations

import importlib
import platform
import sys
import traceback

# (import name, distribution name shown to the user)
PACKAGES = [
    ("torch", "torch"),
    ("torchaudio", "torchaudio"),
    ("transformers", "transformers"),
    ("librosa", "librosa"),
    ("soundfile", "soundfile"),
    ("parselmouth", "praat-parselmouth"),
    ("speechbrain", "speechbrain"),
    ("funasr", "funasr"),
    ("faster_whisper", "faster-whisper"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("pyarrow", "pyarrow"),
    ("scipy", "scipy"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("tqdm", "tqdm"),
    ("yaml", "pyyaml"),
    ("pytest", "pytest"),
    ("serhack", "ser-hack (editable)"),
]

failures: list[str] = []


def check(name: str, fn) -> None:
    try:
        detail = fn()
        print(f"  [ OK ] {name}" + (f": {detail}" if detail else ""))
    except Exception as e:  # noqa: BLE001 - report every failure, keep going
        failures.append(name)
        print(f"  [FAIL] {name}: {type(e).__name__}: {e}")
        if "-v" in sys.argv:
            traceback.print_exc()


def version_of(module) -> str:
    return getattr(module, "__version__", None) or getattr(module, "VERSION", None) or "?"


def main() -> int:
    print(f"Python {sys.version.split()[0]} on {platform.system()} {platform.release()} ({sys.executable})")

    print("\nCUDA")
    import torch

    def cuda_visible():
        if not torch.cuda.is_available():
            raise RuntimeError("torch.cuda.is_available() is False")
        return f"torch {torch.__version__}, CUDA runtime {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()}"

    def gpu_name():
        props = torch.cuda.get_device_properties(0)
        return f"{props.name} ({props.total_memory / 2**30:.1f} GiB, sm_{props.major}{props.minor})"

    def fp16_autocast():
        a = torch.randn(1024, 1024, device="cuda")
        b = torch.randn(1024, 1024, device="cuda")
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            c = a @ b
        if c.dtype != torch.float16:
            raise RuntimeError(f"autocast produced {c.dtype}, expected float16")
        ref = a @ b
        rel = ((c.float() - ref).norm() / ref.norm()).item()
        if not torch.isfinite(c).all() or rel > 1e-2:
            raise RuntimeError(f"fp16 result off by relative error {rel:.2e}")
        torch.cuda.synchronize()
        return f"1024x1024 matmul -> {c.dtype}, rel. error vs fp32 {rel:.1e}"

    check("CUDA visible", cuda_visible)
    if torch.cuda.is_available():
        check("GPU", gpu_name)
        check("fp16 autocast", fp16_autocast)

    print("\nPackages")
    for mod_name, dist in PACKAGES:
        check(dist, lambda m=mod_name: version_of(importlib.import_module(m)))

    print()
    if failures:
        print(f"FAILED: {', '.join(failures)}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
