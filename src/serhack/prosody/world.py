"""WORLD-vocoder renderer for the same edit parameters as the PSOLA module (a second renderer, to separate
PSOLA-specific artefacts from prosody).

``edit_world(wav, params)`` applies ``EditParams`` exactly as ``serhack.prosody.edit`` does, except that pitch and tempo
are realised by WORLD analysis / modification / synthesis instead of Praat PSOLA:

1. pitch: F0 from Harvest (same 75-600 Hz search range), new F0 = c * (F0 / c) ** pitch_range * 2 ** (shift / 12) with
   c the geometric mean of the voiced F0 (``edit.transform_f0`` / ``edit.f0_center``, shared with PSOLA);
2. tempo: the frame sequence (F0, spectral envelope, aperiodicity) is resampled in time by 1 / tempo;
3-5. energy contour, global gain and clip protection: ``edit.apply_level_edits``, the same code as PSOLA.

Identity parameters return the input unchanged; ``force_resynthesis=True`` runs analysis + synthesis anyway
(the WORLD counterpart of PSOLA identity resynthesis). ``roundtrip_world`` applies an edit and then its inverse.
"""

from __future__ import annotations

import numpy as np

from serhack.prosody.edit import PITCH_CEILING, PITCH_FLOOR, SR, EditParams, apply_level_edits, f0_center, transform_f0
from serhack.prosody.roundtrip import inverse_params, psola_only

FRAME_MS = 5.0


def _resample_frames(x: np.ndarray, n_out: int) -> np.ndarray:
    """Linear interpolation of a frame sequence (frames on axis 0) to ``n_out`` frames."""
    n = x.shape[0]
    if n_out == n:
        return x
    pos = np.linspace(0.0, n - 1, n_out)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    w = (pos - lo).reshape(-1, *([1] * (x.ndim - 1)))
    return x[lo] * (1 - w) + x[hi] * w


def _stretch_f0(f0: np.ndarray, n_out: int) -> np.ndarray:
    """Time-stretch F0 without smearing voiced/unvoiced boundaries: interpolate log F0 through unvoiced gaps, then
    re-apply the (nearest-frame) voicing decision."""
    n = len(f0)
    if n_out == n:
        return f0
    voiced = f0 > 0
    if not voiced.any():
        return np.zeros(n_out)
    idx = np.arange(n)
    logf = np.interp(idx, idx[voiced], np.log(f0[voiced]))
    pos = np.linspace(0.0, n - 1, n_out)
    out = np.exp(np.interp(pos, idx, logf))
    out[~voiced[np.clip(np.round(pos).astype(int), 0, n - 1)]] = 0.0
    return out


def _world(wav: np.ndarray, sr: int, p: EditParams, info: dict) -> np.ndarray:
    import pyworld

    x = np.ascontiguousarray(wav, dtype=np.float64)
    try:
        f0, t = pyworld.harvest(x, sr, f0_floor=PITCH_FLOOR, f0_ceil=PITCH_CEILING, frame_period=FRAME_MS)
        sp = pyworld.cheaptrick(x, f0, t, sr, f0_floor=PITCH_FLOOR)
        ap = pyworld.d4c(x, f0, t, sr)
    except Exception as e:  # noqa: BLE001 - degenerate input
        info["world_failed"] = f"{type(e).__name__}: {e}"
        return wav
    if p.pitch_shift_st != 0 or p.pitch_range != 1:
        c = f0_center(f0)
        if not np.isfinite(c):
            info["f0_failed"] = True  # unvoiced: skip pitch edits, keep tempo
        else:
            f0 = transform_f0(f0, c, p.pitch_range, p.pitch_shift_st)
            info["f0_center_hz"] = c
    n_target = len(x)
    if p.tempo != 1:
        n_frames = max(2, int(round(len(f0) / float(p.tempo))))
        f0, sp, ap = _stretch_f0(f0, n_frames), _resample_frames(sp, n_frames), _resample_frames(ap, n_frames)
        n_target = int(round(len(x) / float(p.tempo)))
    y = pyworld.synthesize(np.ascontiguousarray(f0), np.ascontiguousarray(sp), np.ascontiguousarray(ap), sr, FRAME_MS)
    y = y[:n_target] if len(y) >= n_target else np.pad(y, (0, n_target - len(y)))
    return y.astype(np.float32)


def edit_world_with_info(wav: np.ndarray, params: EditParams, sr: int = SR) -> tuple[np.ndarray, dict]:
    if sr != SR:
        raise ValueError(f"expected {SR} Hz audio, got {sr}")
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    info: dict = {"world": False, "clip_scaled": False}
    if wav.size == 0 or params.is_identity:
        return wav.copy(), info
    out = wav
    if params.needs_psola:  # "needs resynthesis": pitch, tempo or forced
        out = _world(out, sr, params, info)
        info["world"] = "world_failed" not in info
    return apply_level_edits(out, params, sr, info), info


def edit_world(wav: np.ndarray, params: EditParams, sr: int = SR) -> np.ndarray:
    return edit_world_with_info(wav, params, sr)[0]


def roundtrip_world(wav: np.ndarray, p: EditParams, sr: int = SR) -> np.ndarray:
    """Edit then inverse with WORLD (two analysis/synthesis passes, net prosody ~unchanged); pitch/range/tempo only."""
    fwd = psola_only(p)
    return edit_world(edit_world(wav, fwd, sr), inverse_params(fwd), sr)
