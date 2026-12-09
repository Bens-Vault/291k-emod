"""Audio I/O: mono float32 loading, 16 kHz resampling, peak-safe normalization, saving, caching.

Loudness is a prosodic cue in this project (it's one of the things the agent edits), so nothing
here rescales audio unless the caller asks for it explicitly. ``load_audio`` and ``save_audio``
keep the original level. ``save_audio`` only attenuates a signal that would otherwise clip.
"""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from tqdm import tqdm

TARGET_SR = 16_000
_EPS = 1e-9


def to_mono(x: np.ndarray) -> np.ndarray:
    """Average channels. Accepts (n,), (n, channels) as returned by soundfile."""
    x = np.asarray(x)
    if x.ndim == 1:
        return x
    if x.ndim != 2:
        raise ValueError(f"expected 1-D or 2-D audio, got shape {x.shape}")
    return x.mean(axis=1)


def resample(x: np.ndarray, orig_sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    """Band-limited resampling (soxr HQ). Returns float32; a no-op when the rates match."""
    x = np.asarray(x, dtype=np.float32)
    if orig_sr == target_sr or x.size == 0:
        return x
    return librosa.resample(x, orig_sr=orig_sr, target_sr=target_sr, res_type="soxr_hq").astype(np.float32)


def peak_normalize(x: np.ndarray, peak: float = 0.95) -> np.ndarray:
    """Scale so that max |x| == ``peak``. Silent (all-zero) input is returned unchanged."""
    if not 0 < peak <= 1:
        raise ValueError("peak must be in (0, 1]")
    x = np.asarray(x, dtype=np.float32)
    current = float(np.max(np.abs(x))) if x.size else 0.0
    if current < _EPS:
        return x
    return (x * (peak / current)).astype(np.float32)


def prevent_clipping(x: np.ndarray, max_peak: float = 0.999) -> np.ndarray:
    """Attenuate only if max |x| exceeds ``max_peak`` (e.g. resampler overshoot). Never amplifies."""
    x = np.asarray(x, dtype=np.float32)
    current = float(np.max(np.abs(x))) if x.size else 0.0
    if current <= max_peak:
        return x
    return (x * (max_peak / current)).astype(np.float32)


def load_audio(path: str | Path, target_sr: int | None = TARGET_SR) -> tuple[np.ndarray, int]:
    """Load ``path`` as mono float32 in [-1, 1], resampled to ``target_sr`` (None = keep native)."""
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = to_mono(x)
    if target_sr is not None and sr != target_sr:
        x, sr = resample(x, sr, target_sr), target_sr
    return np.ascontiguousarray(x, dtype=np.float32), sr


def save_audio(path: str | Path, x: np.ndarray, sr: int, subtype: str = "PCM_16") -> Path:
    """Write mono audio, creating parent directories. Clipping-protected, level otherwise preserved."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), prevent_clipping(to_mono(x)), sr, subtype=subtype)
    return path


def _cache_one(src: Path, dst: Path, target_sr: int, overwrite: bool) -> str:
    if dst.exists() and not overwrite:
        return "skipped"
    x, sr = load_audio(src, target_sr=target_sr)
    if x.size == 0:
        return "empty"
    save_audio(dst, x, sr)
    return "written"


def cache_resampled(
    pairs: Iterable[tuple[str | Path, str | Path]],
    target_sr: int = TARGET_SR,
    overwrite: bool = False,
    workers: int = 8,
) -> dict[str, int]:
    """Write a 16 kHz mono copy of each ``(src, dst)`` pair. Returns counts per outcome."""
    pairs = [(Path(s), Path(d)) for s, d in pairs]
    counts = {"written": 0, "skipped": 0, "empty": 0}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = pool.map(lambda p: _cache_one(p[0], p[1], target_sr, overwrite), pairs)
        for outcome in tqdm(futures, total=len(pairs), desc=f"cache {target_sr // 1000} kHz", unit="clip"):
            counts[outcome] += 1
    return counts
