"""Round-trip PSOLA edits: apply an edit, then its inverse. Net prosody is ~unchanged, but the audio carries the
processing artefacts of two PSOLA passes (an artefact-only control).

Only the PSOLA knobs are round-tripped: pitch shift s -> -s, pitch range r -> 1/r, tempo t -> 1/t. Gain and
energy contour are exact gain operations and are dropped (forced to identity) in both passes. Pitch range
scales semitone deviations around the geometric-mean F0. After the forward pass that centre moves by exactly
s semitones, so the inverse range/shift returns F0 to the original contour, up to re-analysis error.
"""

from __future__ import annotations

import numpy as np

from serhack.prosody.edit import EditParams, edit


def psola_only(p: EditParams) -> EditParams:
    return EditParams(pitch_shift_st=p.pitch_shift_st, pitch_range=p.pitch_range, tempo=p.tempo, seed=p.seed)


def inverse_params(p: EditParams) -> EditParams:
    if p.pitch_range == 0 or p.tempo == 0:
        raise ValueError("pitch_range and tempo must be non-zero to invert")
    return EditParams(pitch_shift_st=-p.pitch_shift_st, pitch_range=1.0 / p.pitch_range, tempo=1.0 / p.tempo, seed=p.seed)


def roundtrip(wav: np.ndarray, p: EditParams, sr: int = 16_000) -> np.ndarray:
    fwd = psola_only(p)
    return edit(edit(wav, fwd, sr), inverse_params(fwd), sr)
