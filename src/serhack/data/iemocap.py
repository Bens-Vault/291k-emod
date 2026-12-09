"""IEMOCAP: metadata from the standard release layout, 4-class mapping, session-based splits.

Layout: ``SessionN/dialog/EmoEvaluation/<dialog>.txt`` holds one header line per utterance::

    [6.2901 - 8.2357]	Ses01F_impro01_F000	neu	[2.5000, 2.5000, 2.5000]

and the audio is at ``SessionN/sentences/wav/<dialog>/<utterance>.wav``. The last field of the
utterance id (``F000`` / ``M012``) gives the speaker's gender. Each session has one female and one
male actor, so speaker = session + gender (e.g. ``Ses01F``).
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import soundfile as sf
from tqdm import tqdm

from serhack.utils.log import get_logger

log = get_logger(__name__)

SESSIONS = (1, 2, 3, 4, 5)
FOUR_CLASS = {"neu": "neutral", "hap": "happy", "exc": "happy", "ang": "angry", "sad": "sad"}
FOUR_CLASS_LABELS = ("neutral", "happy", "angry", "sad")

_LINE_RE = re.compile(
    r"^\[(?P<start>[\d.]+)\s*-\s*(?P<end>[\d.]+)\]\s+(?P<utt>Ses\S+)\s+(?P<label>\w+)\s+"
    r"\[(?P<val>[\d.]+),\s*(?P<act>[\d.]+),\s*(?P<dom>[\d.]+)\]"
)


def parse_utterance_id(utt_id: str) -> dict:
    """``Ses01F_impro01_F000`` -> session, dialog, speaker, gender, mode."""
    m = re.match(r"^Ses(\d{2})[FM]_", utt_id)
    if m is None:
        raise ValueError(f"not an IEMOCAP utterance id: {utt_id!r}")
    dialog, turn = utt_id.rsplit("_", 1)
    gender = turn[0]
    if gender not in "FM":
        raise ValueError(f"cannot read speaker gender from {utt_id!r}")
    session = int(m.group(1))
    if "impro" in dialog:
        mode = "improvised"
    elif "script" in dialog:
        mode = "scripted"
    else:
        raise ValueError(f"cannot tell improvised/scripted from {utt_id!r}")
    return {"session": session, "dialog": dialog, "speaker": f"Ses{session:02d}{gender}", "gender": gender, "mode": mode}


def parse_emo_evaluation(path: str | Path) -> list[dict]:
    """Utterance header lines of one EmoEvaluation file (annotator detail lines are skipped)."""
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = _LINE_RE.match(line.strip())
            if m is None:
                continue
            rows.append({
                "utt_id": m["utt"],
                "start": float(m["start"]),
                "end": float(m["end"]),
                "label": m["label"],
                "valence": float(m["val"]),
                "activation": float(m["act"]),
                "dominance": float(m["dom"]),
            })
    return rows


def build_metadata(root: str | Path, sessions: tuple[int, ...] = SESSIONS, probe_audio: bool = True) -> pd.DataFrame:
    """One row per labelled utterance: path, session, speaker, gender, mode, label, V/A/D, times."""
    root = Path(root)
    rows = []
    for s in sessions:
        eval_dir = root / f"Session{s}" / "dialog" / "EmoEvaluation"
        if not eval_dir.is_dir():
            raise FileNotFoundError(f"IEMOCAP EmoEvaluation folder not found: {eval_dir}")
        for txt in sorted(eval_dir.glob("Ses*.txt")):
            for r in parse_emo_evaluation(txt):
                ids = parse_utterance_id(r["utt_id"])
                wav = root / f"Session{s}" / "sentences" / "wav" / ids["dialog"] / f"{r['utt_id']}.wav"
                rows.append({**r, **ids, "path": str(wav.resolve())})
    df = pd.DataFrame(rows)
    if probe_audio:
        durations, rates = [], []
        for p in tqdm(df["path"], desc="scan IEMOCAP", unit="utt"):
            try:
                info = sf.info(p)
                durations.append(info.frames / info.samplerate)
                rates.append(info.samplerate)
            except (RuntimeError, OSError):
                durations.append(float("nan"))
                rates.append(pd.NA)
        df["duration"] = durations
        df["sample_rate"] = rates
        df["exists"] = df["duration"].notna()
        if not df["exists"].all():
            log.warning("%d IEMOCAP utterances have no readable WAV", int((~df["exists"]).sum()))
    cols = ["utt_id", "path", "session", "speaker", "gender", "mode", "dialog", "label",
            "valence", "activation", "dominance", "start", "end"]
    extra = [c for c in ("duration", "sample_rate", "exists") if c in df]
    return df[cols + extra].sort_values("utt_id").reset_index(drop=True)


def to_four_class(meta: pd.DataFrame) -> pd.DataFrame:
    """Keep neutral / happy (+excited) / angry / sad; drop every other label."""
    out = meta[meta["label"].isin(FOUR_CLASS)].copy()
    out["label4"] = pd.Categorical(out["label"].map(FOUR_CLASS), categories=list(FOUR_CLASS_LABELS))
    return out.reset_index(drop=True)


def session_split(meta: pd.DataFrame, test_session: int = 5, dev_session: int | None = None) -> pd.Series:
    """Default split: ``test_session`` is test, ``dev_session`` (optional) is dev, the rest train."""
    if dev_session == test_session:
        raise ValueError("dev_session and test_session must differ")
    split = pd.Series("train", index=meta.index, name="split")
    split[meta["session"] == test_session] = "test"
    if dev_session is not None:
        split[meta["session"] == dev_session] = "dev"
    return split


def loso_folds(meta: pd.DataFrame) -> dict[int, pd.Series]:
    """Leave-one-session-out: {held-out session: split Series} for every session present."""
    return {s: session_split(meta, test_session=s) for s in sorted(meta["session"].unique())}
