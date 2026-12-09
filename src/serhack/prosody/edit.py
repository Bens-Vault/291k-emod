"""Deterministic rule-based prosody editing with Praat (parselmouth) PSOLA.

``edit(wav, params) -> wav`` applies, in order:

1. pitch (PSOLA via a Praat Manipulation object; skipped when F0 edits are identity):
   new F0 = c * (F0 / c) ** pitch_range * 2 ** (pitch_shift_st / 12), where c is the geometric mean
   of the utterance's pitch-tier points. pitch_range scales semitone deviations around the mean.
2. tempo: one constant duration-tier point of 1 / tempo (1.25 means 25% faster), same resynthesis.
3. energy_contour: the dB intensity contour is scaled around its speech-frame mean by applying a
   smooth time-varying gain of (k - 1) * (I(t) - mean) dB, clamped to [-24, +12] dB.
4. gain_db: a global level change.
5. clip protection: attenuate only if the peak exceeds 0.999. Large positive gains therefore
   saturate; measure the applied level with ``serhack.prosody.measure``.

Edits are deterministic: Praat's RNG is seeded from ``params.seed`` before each PSOLA run.
Identity parameters return the input unchanged. Set ``force_resynthesis=True`` to run PSOLA anyway,
which measures the resynthesis artefact on its own. If F0 analysis finds no voiced frames, pitch
edits are skipped and tempo still applies; if the Manipulation itself fails, only gain and energy
edits apply. ``edit_with_info`` reports which of these happened.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import parselmouth
from parselmouth.praat import call, run

from serhack.utils.audio import prevent_clipping

SR = 16_000
PITCH_FLOOR, PITCH_CEILING = 75.0, 600.0
ENERGY_GAIN_LIMITS_DB = (-24.0, 12.0)
SPEECH_FRAME_RANGE_DB = 30.0  # intensity frames within this of the max count as speech for the mean
GAIN_SMOOTH_S = 0.05


@dataclass(frozen=True)
class EditParams:
    pitch_shift_st: float = 0.0
    pitch_range: float = 1.0
    tempo: float = 1.0
    gain_db: float = 0.0
    energy_contour: float = 1.0
    force_resynthesis: bool = False
    seed: int = 0  # seeds Praat's RNG: PSOLA places pseudo-periods in unvoiced stretches at random

    def __post_init__(self) -> None:
        if self.pitch_range < 0:
            raise ValueError("pitch_range must be >= 0")
        if self.tempo <= 0:
            raise ValueError("tempo must be > 0")
        if self.energy_contour < 0:
            raise ValueError("energy_contour must be >= 0")

    @property
    def needs_psola(self) -> bool:
        return self.force_resynthesis or self.pitch_shift_st != 0 or self.pitch_range != 1 or self.tempo != 1

    @property
    def is_identity(self) -> bool:
        return not self.needs_psola and self.gain_db == 0 and self.energy_contour == 1

    def as_dict(self) -> dict:
        return asdict(self)


def f0_center(f0_hz: np.ndarray) -> float:
    """Pitch-range centre: the geometric mean of the voiced F0 values (shared by the PSOLA and WORLD renderers)."""
    v = np.asarray(f0_hz, dtype=float)
    v = v[v > 0]
    return float(np.exp(np.mean(np.log(v)))) if v.size else float("nan")


def transform_f0(f0_hz: np.ndarray, center: float, pitch_range: float, pitch_shift_st: float) -> np.ndarray:
    """new F0 = c * (F0 / c) ** pitch_range * 2 ** (pitch_shift_st / 12) on voiced values (0 stays 0). The PSOLA path
    applies the same expression as a Praat pitch-tier formula."""
    f0 = np.asarray(f0_hz, dtype=float)
    out = np.zeros_like(f0)
    v = f0 > 0
    out[v] = center * (f0[v] / center) ** float(pitch_range) * 2.0 ** (float(pitch_shift_st) / 12.0)
    return out


def _sound(wav: np.ndarray, sr: int) -> parselmouth.Sound:
    return parselmouth.Sound(np.asarray(wav, dtype=np.float64), sampling_frequency=sr)


def _psola(wav: np.ndarray, sr: int, p: EditParams, info: dict) -> np.ndarray:
    # Praat's overlap-add resynthesis is stochastic in unvoiced parts; a fixed seed makes edits reproducible.
    run(f"random_initializeWithSeedUnsafelyButPredictably ({int(p.seed)})")
    snd = _sound(wav, sr)
    try:
        manip = call(snd, "To Manipulation", 0.01, PITCH_FLOOR, PITCH_CEILING)
    except Exception as e:  # noqa: BLE001 - Praat raises generic errors on degenerate input
        info["psola_failed"] = f"{type(e).__name__}: {e}"
        return wav
    pitch_edit = p.pitch_shift_st != 0 or p.pitch_range != 1
    if pitch_edit:
        tier = call(manip, "Extract pitch tier")
        n = int(call(tier, "Get number of points"))
        values = np.array([call(tier, "Get value at index", i) for i in range(1, n + 1)], dtype=float)
        values = values[values > 0]
        if values.size == 0:
            info["f0_failed"] = True  # unvoiced: skip pitch edits, keep tempo
        else:
            c = f0_center(values)
            factor = float(2.0 ** (float(p.pitch_shift_st) / 12.0))  # plain floats: numpy 2 reprs as np.float64(...)
            call(tier, "Formula", f"{c!r} * (self / {c!r}) ^ {float(p.pitch_range)!r} * {factor!r}")
            call([tier, manip], "Replace pitch tier")
            info["f0_center_hz"] = c
    if p.tempo != 1:
        dt = call("Create DurationTier", "dur", snd.xmin, snd.xmax)
        call(dt, "Add point", float(snd.xmin), float(1.0 / float(p.tempo)))
        call([manip, dt], "Replace duration tier")
    out = call(manip, "Get resynthesis (overlap-add)")
    if int(round(out.sampling_frequency)) != sr:
        raise RuntimeError(f"resynthesis changed sample rate to {out.sampling_frequency}")
    return out.values[0].astype(np.float32)


def _energy_contour(wav: np.ndarray, sr: int, k: float, info: dict) -> np.ndarray:
    snd = _sound(wav, sr)
    try:
        intensity = snd.to_intensity(minimum_pitch=100.0, time_step=0.01)
    except Exception as e:  # noqa: BLE001 - too short for an intensity analysis
        info["energy_failed"] = f"{type(e).__name__}: {e}"
        return wav
    level = intensity.values[0]
    times = intensity.xs()
    if level.size < 2 or not np.isfinite(level).any():
        info["energy_failed"] = "no intensity frames"
        return wav
    speech = level >= np.nanmax(level) - SPEECH_FRAME_RANGE_DB
    center = float(np.nanmean(level[speech]))
    gain_db = np.clip((k - 1.0) * (level - center), *ENERGY_GAIN_LIMITS_DB)
    win = max(1, int(round(GAIN_SMOOTH_S / 0.01)))
    if win > 1:
        gain_db = np.convolve(np.pad(gain_db, (win // 2, win - 1 - win // 2), mode="edge"), np.ones(win) / win, mode="valid")
    t = np.arange(len(wav)) / sr
    curve = np.interp(t, times, gain_db, left=gain_db[0], right=gain_db[-1])
    info["energy_center_db"] = center
    return (wav * 10.0 ** (curve / 20.0)).astype(np.float32)


def apply_level_edits(out: np.ndarray, params: EditParams, sr: int, info: dict) -> np.ndarray:
    """Steps 3-5 (energy contour, global gain, clip protection), shared by every renderer."""
    if params.energy_contour != 1:
        out = _energy_contour(out, sr, float(params.energy_contour), info)
    if params.gain_db != 0:
        out = out * np.float32(10.0 ** (params.gain_db / 20.0))
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    protected = prevent_clipping(out)
    info["clip_scaled"] = peak > 0.999
    return protected.astype(np.float32)


def edit_with_info(wav: np.ndarray, params: EditParams, sr: int = SR) -> tuple[np.ndarray, dict]:
    """Apply ``params`` to a mono float waveform at ``sr``. Returns (edited wav, info flags)."""
    if sr != SR:
        raise ValueError(f"expected {SR} Hz audio, got {sr}")
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    info: dict = {"psola": False, "clip_scaled": False}
    if wav.size == 0 or params.is_identity:
        return wav.copy(), info
    out = wav
    if params.needs_psola:
        out = _psola(out, sr, params, info)
        info["psola"] = "psola_failed" not in info
    return apply_level_edits(out, params, sr, info), info


def edit(wav: np.ndarray, params: EditParams, sr: int = SR) -> np.ndarray:
    return edit_with_info(wav, params, sr)[0]
