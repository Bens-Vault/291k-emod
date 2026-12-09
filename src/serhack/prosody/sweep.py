"""Rule-based prosody sweep design: one-knob sweeps, a coarse factorial, and literature presets.

Every setting has a stable ``setting_id``. ``identity`` is the unedited clip. ``resynth`` is PSOLA
with identity parameters, which isolates the resynthesis artefact from the edits themselves.

Presets follow the vocal-cue profiles in Juslin & Laukka (2003, Psychol. Bull. 129(5)) and
Scherer (2003): anger and happiness have higher F0 level, wider F0 range and faster rate; anger
also has higher intensity and more intensity variation. Sadness has lower F0, a narrower range,
slower rate, and lower, flatter intensity. Gain is only part of the anger/sad presets. The
magnitudes are our choice, picked to span mild to strong within the one-knob ranges.
"""

from __future__ import annotations

import itertools

from serhack.prosody.edit import EditParams

KNOBS = ("pitch_shift_st", "pitch_range", "tempo", "gain_db", "energy_contour")
DEFAULTS = {"pitch_shift_st": 0.0, "pitch_range": 1.0, "tempo": 1.0, "gain_db": 0.0, "energy_contour": 1.0}

ONE_KNOB = {
    "pitch_shift_st": [-6, -4, -2, 0, 2, 4, 6, 8],
    "pitch_range": [0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3],
    "tempo": [0.7, 0.8, 0.9, 1, 1.1, 1.25, 1.4],
    "gain_db": [-9, -6, -3, 0, 3, 6, 9],
    "energy_contour": [0.5, 0.75, 1, 1.5, 2, 2.5],
}

FACTORIAL = {
    "pitch_shift_st": [-3, 0, 4],
    "pitch_range": [0.6, 1, 1.8],
    "tempo": [0.85, 1, 1.2],
    "energy_contour": [0.7, 1, 1.6],
}

PRESETS = {
    "angry": {
        "mild": dict(pitch_shift_st=2, pitch_range=1.3, tempo=1.05, energy_contour=1.2, gain_db=2),
        "medium": dict(pitch_shift_st=4, pitch_range=1.6, tempo=1.12, energy_contour=1.5, gain_db=4),
        "strong": dict(pitch_shift_st=6, pitch_range=2.0, tempo=1.2, energy_contour=1.8, gain_db=6),
    },
    "happy": {
        "mild": dict(pitch_shift_st=2, pitch_range=1.3, tempo=1.05),
        "medium": dict(pitch_shift_st=4, pitch_range=1.6, tempo=1.1),
        "strong": dict(pitch_shift_st=6, pitch_range=2.0, tempo=1.15),
    },
    "sad": {
        "mild": dict(pitch_shift_st=-1, pitch_range=0.8, tempo=0.92, energy_contour=0.85, gain_db=-2),
        "medium": dict(pitch_shift_st=-2, pitch_range=0.6, tempo=0.85, energy_contour=0.7, gain_db=-4),
        "strong": dict(pitch_shift_st=-3, pitch_range=0.4, tempo=0.75, energy_contour=0.55, gain_db=-6),
    },
}


def _fmt(v: float) -> str:
    return f"{v:g}".replace("-", "m").replace(".", "p")


def settings() -> list[dict]:
    """All sweep settings: setting_id, family, knob (one-knob only), and the 5 knob values."""
    out: list[dict] = [{"setting_id": "identity", "family": "identity", "knob": None, **DEFAULTS},
                       {"setting_id": "resynth", "family": "resynth", "knob": None, **DEFAULTS}]
    for knob, values in ONE_KNOB.items():
        for v in values:
            if v == DEFAULTS[knob]:
                continue
            out.append({"setting_id": f"{knob}={_fmt(v)}", "family": "one_knob", "knob": knob, **{**DEFAULTS, knob: float(v)}})
    for combo in itertools.product(*FACTORIAL.values()):
        p = {**DEFAULTS, **dict(zip(FACTORIAL, map(float, combo)))}
        if p == DEFAULTS:
            continue  # same as identity
        sid = "fact:" + ",".join(f"{k.split('_')[0]}{_fmt(p[k])}" for k in FACTORIAL)
        out.append({"setting_id": sid, "family": "factorial", "knob": None, **p})
    for emotion, levels in PRESETS.items():
        for level, kv in levels.items():
            out.append({"setting_id": f"preset:{emotion}:{level}", "family": f"preset_{emotion}", "knob": None,
                        **{**DEFAULTS, **{k: float(v) for k, v in kv.items()}}})
    ids = [s["setting_id"] for s in out]
    assert len(ids) == len(set(ids)), "duplicate setting ids"
    return out


def params_for(setting: dict) -> EditParams:
    return EditParams(**{k: setting[k] for k in KNOBS}, force_resynthesis=setting["setting_id"] == "resynth")
