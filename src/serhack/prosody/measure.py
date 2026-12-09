"""Prosody measurements on a 16 kHz mono waveform (Praat via parselmouth).

Pitch: two-pass, speaker-adaptive autocorrelation pitch at 10 ms steps (De Looze & Hirst 2008;
Hirst 2011). Pass 1 uses 75-600 Hz. Pass 2 uses floor = 0.75 x Q1 and ceiling = 1.5 x Q3 of the pass-1 F0.
A fixed 75-600 Hz range let octave jumps and creak inflate neutral CREMA-D F0 ranges to ~13 st, and made
the range depend on the energy edits. The two-pass range gives ~7.7 st for neutral. Semitones are relative
to 100 Hz.
  f0_mean_st     mean of voiced frames in semitones
  f0_range_st    5th-95th percentile spread in semitones (robust to octave errors)
  f0_sd_st       standard deviation in semitones
  voiced_fraction  voiced frames / all frames
Intensity: Praat intensity (dB), 10 ms steps. "Speech" frames lie within 30 dB of the maximum.
  intensity_mean_db, intensity_range_db (5th-95th percentile spread over speech frames), rms_db
Rate:
  duration_s, speech_duration_s
  nuclei: syllable nuclei after de Jong & Wempe (2009), simplified. Intensity peaks within 25 dB of the
          maximum, separated by dips of at least 2 dB, and voiced at the peak.
  syllable_rate = nuclei / duration_s; articulation_rate = nuclei / speech_duration_s
"""

from __future__ import annotations

import numpy as np
import parselmouth

SR = 16_000
PITCH_FLOOR, PITCH_CEILING, STEP = 75.0, 600.0, 0.01
SPEECH_RANGE_DB = 30.0
NUCLEI_RANGE_DB = 25.0
NUCLEI_MIN_DIP_DB = 2.0

FIELDS = ("duration_s", "speech_duration_s", "f0_mean_st", "f0_range_st", "f0_sd_st", "voiced_fraction",
          "intensity_mean_db", "intensity_range_db", "rms_db", "nuclei", "syllable_rate", "articulation_rate")


def _semitones(hz: np.ndarray) -> np.ndarray:
    return 12.0 * np.log2(hz / 100.0)


def _nuclei(level: np.ndarray, voiced_at) -> int:
    """Count intensity peaks that pass the dip and voicing tests."""
    if level.size < 3:
        return 0
    thresh = np.nanmax(level) - NUCLEI_RANGE_DB
    peaks = [i for i in range(1, level.size - 1)
             if level[i] >= level[i - 1] and level[i] > level[i + 1] and level[i] >= thresh]
    kept: list[int] = []
    for i in peaks:
        if kept:
            dip = min(level[kept[-1]], level[i]) - np.min(level[kept[-1]:i + 1])
            if dip < NUCLEI_MIN_DIP_DB:
                if level[i] > level[kept[-1]]:
                    kept[-1] = i  # same syllable: keep the higher peak
                continue
        kept.append(i)
    return int(sum(voiced_at(i) for i in kept))


def measure(wav: np.ndarray, sr: int = SR) -> dict:
    wav = np.asarray(wav, dtype=np.float64).reshape(-1)
    out = dict.fromkeys(FIELDS, np.nan)
    out["duration_s"] = wav.size / sr
    if wav.size < int(0.1 * sr) or not np.any(wav):
        out["nuclei"] = 0
        return out
    rms = float(np.sqrt(np.mean(wav ** 2)))
    out["rms_db"] = 20.0 * np.log10(max(rms, 1e-10))
    snd = parselmouth.Sound(wav, sampling_frequency=sr)

    pitch = snd.to_pitch(time_step=STEP, pitch_floor=PITCH_FLOOR, pitch_ceiling=PITCH_CEILING)
    f0 = pitch.selected_array["frequency"]
    first = f0[f0 > 0]
    if first.size >= 10:  # second, speaker-adaptive pass
        floor = max(0.75 * float(np.percentile(first, 25)), 40.0)
        ceiling = min(1.5 * float(np.percentile(first, 75)), 900.0)
        if ceiling > floor * 1.5:
            pitch = snd.to_pitch(time_step=STEP, pitch_floor=floor, pitch_ceiling=ceiling)
            f0 = pitch.selected_array["frequency"]
    voiced = f0 > 0
    out["voiced_fraction"] = float(voiced.mean()) if f0.size else 0.0
    if voiced.sum() >= 3:
        st = _semitones(f0[voiced])
        out["f0_mean_st"] = float(st.mean())
        out["f0_sd_st"] = float(st.std())
        out["f0_range_st"] = float(np.percentile(st, 95) - np.percentile(st, 5))

    intensity = snd.to_intensity(minimum_pitch=100.0, time_step=STEP)
    level = intensity.values[0]
    times = intensity.xs()
    if level.size:
        speech = level >= np.nanmax(level) - SPEECH_RANGE_DB
        out["intensity_mean_db"] = float(np.mean(level[speech]))
        out["intensity_range_db"] = float(np.percentile(level[speech], 95) - np.percentile(level[speech], 5))
        out["speech_duration_s"] = float(speech.sum() * STEP)

        def voiced_at(i: int) -> bool:
            v = pitch.get_value_at_time(times[i])
            return bool(np.isfinite(v) and v > 0)

        n = _nuclei(level, voiced_at)
        out["nuclei"] = n
        out["syllable_rate"] = n / out["duration_s"]
        out["articulation_rate"] = n / out["speech_duration_s"] if out["speech_duration_s"] > 0 else np.nan
    return out
