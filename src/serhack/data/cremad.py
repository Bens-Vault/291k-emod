"""CREMA-D: metadata, crowd perception votes, acted references, speaker-disjoint splits.

Filenames follow ``ActorID_SentenceCode_Emotion_Level.wav`` (e.g. ``1001_DFA_ANG_XX.wav``). Only
sentence IEO was recorded at graded intensities (LO/MD/HI); every other sentence uses XX.

Crowd votes (audio-only, queryType == 1) come from the first of these that exists:

1. ``processedResults/tabulatedVotes.csv``: the official per-clip distribution.
2. ``finishedResponses.csv`` + ``finishedEmoResponses.csv``: raw ratings, tabulated here the same way
   as the official ``processFinishedResponses.R`` / ``tabulateVotesV2.r``. Responses whose first click
   took over 10 s are dropped, then counts, agreement (majority share) and majority are computed,
   with ties joined by ':'.
3. ``processedResults/summaryTable.csv``: majority vote only (no distribution).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

from serhack.utils.log import get_logger

log = get_logger(__name__)

EMOTIONS = ("ANG", "DIS", "FEA", "HAP", "NEU", "SAD")
LEVELS = ("LO", "MD", "HI", "XX")
SENTENCES = ("IEO", "TIE", "IOM", "IWW", "TAI", "MTI", "IWL", "ITH", "DFA", "ITS", "TSI", "WSI")
# Sentence texts from the CREMA-D README (used as WER references).
SENTENCE_TEXT = {
    "IEO": "It's eleven o'clock",
    "TIE": "That is exactly what happened",
    "IOM": "I'm on my way to the meeting",
    "IWW": "I wonder what this is about",
    "TAI": "The airplane is almost full",
    "MTI": "Maybe tomorrow it will be cold",
    "IWL": "I would like a new alarm clock",
    "ITH": "I think I have a doctor's appointment",
    "DFA": "Don't forget a jacket",
    "ITS": "I think I've seen this before",
    "TSI": "The surface is slick",
    "WSI": "We'll stop in a couple of minutes",
}
# One-letter codes used in the crowd-rating files.
VOTE_LETTER = {"A": "ANG", "D": "DIS", "F": "FEA", "H": "HAP", "N": "NEU", "S": "SAD"}

_FILENAME_RE = re.compile(r"^(?P<actor>\d{4})_(?P<sentence>[A-Z]{3})_(?P<emotion>[A-Z]{3})_(?P<level>[A-Z]{2})$")


@dataclass(frozen=True)
class ClipName:
    actor_id: int
    sentence: str
    emotion: str
    level: str

    @property
    def clip_id(self) -> str:
        return f"{self.actor_id}_{self.sentence}_{self.emotion}_{self.level}"


def parse_filename(name: str | Path) -> ClipName:
    """Parse a CREMA-D clip name (with or without directory/extension). Raises ValueError if malformed."""
    stem = Path(str(name)).stem if str(name).lower().endswith((".wav", ".mp3", ".flv")) else Path(str(name)).name
    m = _FILENAME_RE.match(stem)
    if m is None:
        raise ValueError(f"not a CREMA-D clip name: {name!r}")
    sentence, emotion, level = m["sentence"], m["emotion"], m["level"]
    if sentence not in SENTENCES:
        raise ValueError(f"unknown sentence code {sentence!r} in {name!r}")
    if emotion not in EMOTIONS:
        raise ValueError(f"unknown emotion code {emotion!r} in {name!r}")
    if level not in LEVELS:
        raise ValueError(f"unknown level code {level!r} in {name!r}")
    return ClipName(int(m["actor"]), sentence, emotion, level)


# --------------------------------------------------------------------------------------------------
# Metadata
# --------------------------------------------------------------------------------------------------

def scan_audio(root: str | Path, subdir: str = "AudioWAV") -> pd.DataFrame:
    """One row per WAV: path, clip_id, actor_id, sentence, emotion, level, duration, sample_rate."""
    audio_dir = Path(root) / subdir
    if not audio_dir.is_dir():
        raise FileNotFoundError(f"CREMA-D audio folder not found: {audio_dir}")
    rows = []
    for path in tqdm(sorted(audio_dir.glob("*.wav")), desc="scan CREMA-D", unit="clip"):
        try:
            c = parse_filename(path)
        except ValueError:
            log.warning("skipping unrecognised file %s", path.name)
            continue
        try:
            info = sf.info(str(path))
            frames, sr, channels = info.frames, info.samplerate, info.channels
        except (RuntimeError, OSError):  # unreadable header -> flagged invalid below
            frames, sr, channels = 0, 0, 0
        rows.append({
            "clip_id": c.clip_id,
            "path": str(path.resolve()),
            "actor_id": c.actor_id,
            "sentence": c.sentence,
            "emotion": c.emotion,
            "level": c.level,
            "duration": frames / sr if sr else 0.0,
            "sample_rate": sr,
            "channels": channels,
        })
    df = pd.DataFrame(rows)
    df["is_valid"] = df["duration"] > 0
    return df


def load_demographics(root: str | Path) -> pd.DataFrame | None:
    """``VideoDemographics.csv`` -> actor_id, age, sex, race, ethnicity. None if the file is absent."""
    path = Path(root) / "VideoDemographics.csv"
    if not path.is_file():
        log.warning("VideoDemographics.csv not found; actor demographics unavailable")
        return None
    demo = pd.read_csv(path).rename(columns={
        "ActorID": "actor_id", "Age": "age", "Sex": "sex", "Race": "race", "Ethnicity": "ethnicity",
    })
    demo["actor_id"] = demo["actor_id"].astype(int)
    return demo


def _finalize_votes(counts: pd.DataFrame) -> pd.DataFrame:
    """counts: index clip_id, columns ANG..SAD -> add n, proportions, agreement, majority (ties ':')."""
    counts = counts.reindex(columns=list(EMOTIONS), fill_value=0).astype(int)
    n = counts.sum(axis=1)
    out = counts.add_prefix("aud_votes_")
    out["aud_n_votes"] = n
    for e in EMOTIONS:
        out[f"aud_p_{e}"] = counts[e] / n.where(n > 0)
    top = counts.max(axis=1)
    out["aud_agreement"] = top / n.where(n > 0)
    out["aud_majority"] = [
        ":".join(e for e in EMOTIONS if row[e] == t) if t > 0 else None
        for (_, row), t in zip(counts.iterrows(), top)
    ]
    return out


def tabulate_votes_from_raw(
    responses: pd.DataFrame,
    emo_responses: pd.DataFrame | None = None,
    max_first_response_ms: float = 10_000,
    query_type: int = 1,
) -> pd.DataFrame:
    """Tabulate per-clip votes from ``finishedResponses.csv``, following processFinishedResponses.R.

    ``emo_responses`` (``finishedEmoResponses.csv``) gives the first-click time of each question; those
    slower than ``max_first_response_ms`` are dropped (matched on sessionNums, queryType, questNum).
    """
    r = responses
    if emo_responses is not None:
        slow = emo_responses[pd.to_numeric(emo_responses["ttr"], errors="coerce") > max_first_response_ms]
        slow_keys = set(zip(slow["sessionNums"], slow["queryType"], slow["questNum"]))
        keep = [k not in slow_keys for k in zip(r["sessionNums"], r["queryType"], r["questNum"])]
        r = r[keep]
    r = r[(r["queryType"] == query_type) & r["clipName"].str.match(_FILENAME_RE.pattern)]
    r = r.assign(emotion=r["respEmo"].map(VOTE_LETTER))
    counts = r.groupby(["clipName", "emotion"]).size().unstack(fill_value=0)
    out = _finalize_votes(counts)
    out["aud_mean_level"] = r.groupby("clipName")["respLevel"].apply(lambda s: pd.to_numeric(s, errors="coerce").mean())
    out.index.name = "clip_id"
    return out


def _votes_from_tabulated(path: Path) -> pd.DataFrame:
    """Voice rows of the official tabulatedVotes.csv (row names are queryType*100000 + clipNum)."""
    t = pd.read_csv(path)
    first = t.columns[0]
    if first.startswith("Unnamed") or first == "":
        qtype = pd.to_numeric(t[first], errors="coerce") // 100_000
        t = t[qtype == 1]
    else:
        n_files = t["fileName"].nunique()
        if len(t) != 3 * n_files:
            raise ValueError(f"cannot identify voice-only rows in {path}")
        t = t.iloc[:n_files]
    counts = t.set_index("fileName")[list(VOTE_LETTER)].rename(columns=VOTE_LETTER)
    out = _finalize_votes(counts)
    if "meanEmoResp" in t:
        out["aud_mean_level"] = t.set_index("fileName")["meanEmoResp"]
    out.index.name = "clip_id"
    return out


def load_crowd_votes(root: str | Path, max_first_response_ms: float = 10_000) -> tuple[pd.DataFrame | None, str]:
    """Audio-only crowd votes per clip and a short string naming the source used."""
    root = Path(root)
    tabulated = root / "processedResults" / "tabulatedVotes.csv"
    summary = root / "processedResults" / "summaryTable.csv"
    raw = root / "finishedResponses.csv"
    raw_emo = root / "finishedEmoResponses.csv"

    if tabulated.is_file():
        return _votes_from_tabulated(tabulated), "processedResults/tabulatedVotes.csv"
    if raw.is_file():
        responses = pd.read_csv(raw, index_col=0, dtype={"respLevel": str, "ttr": str})
        emo = pd.read_csv(raw_emo, index_col=0, dtype={"ttr": str}) if raw_emo.is_file() else None
        if emo is None:
            log.warning("finishedEmoResponses.csv missing; slow responses cannot be filtered")
        src = "finishedResponses.csv (tabulated as in processFinishedResponses.R)"
        return tabulate_votes_from_raw(responses, emo, max_first_response_ms), src
    if summary.is_file():
        s = pd.read_csv(summary)
        out = pd.DataFrame({
            "clip_id": s["FileName"],
            "aud_majority": s["VoiceVote"].astype(str).map(lambda v: ":".join(VOTE_LETTER.get(x, x) for x in v.split(":"))),
        }).set_index("clip_id")
        return out, "processedResults/summaryTable.csv (majority only)"
    log.warning("no CREMA-D crowd-rating files found; skipping perception votes")
    return None, "none"


def build_metadata(root: str | Path, max_first_response_ms: float = 10_000) -> tuple[pd.DataFrame, dict]:
    """Full CREMA-D metadata table (audio + demographics + audio-only votes) and provenance info."""
    df = scan_audio(root)
    info: dict = {"n_clips": len(df), "n_invalid": int((~df["is_valid"]).sum())}

    demo = load_demographics(root)
    if demo is not None:
        df = df.merge(demo, on="actor_id", how="left")
    info["demographics"] = demo is not None

    votes, source = load_crowd_votes(root, max_first_response_ms)
    if votes is not None:
        df = df.merge(votes, left_on="clip_id", right_index=True, how="left")
    info["votes_source"] = source
    info["n_clips_with_votes"] = int(df["aud_majority"].notna().sum()) if votes is not None else 0
    return df, info


def save_metadata(df: pd.DataFrame, cache_dir: str | Path, name: str = "cremad_metadata") -> Path:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_dir / f"{name}.parquet", index=False)
    df.to_csv(cache_dir / f"{name}.csv", index=False)
    return cache_dir / f"{name}.parquet"


# --------------------------------------------------------------------------------------------------
# Crowd soft labels
# --------------------------------------------------------------------------------------------------

# CREMA-D emotion code -> recognizer target, in TARGETS order (neutral, happy, angry, sad).
SOFT_LABEL_CODES = ("NEU", "HAP", "ANG", "SAD")


def crowd_soft_labels(meta: pd.DataFrame, min_mass: float = 0.5) -> pd.DataFrame:
    """Audio-only vote distribution restricted to {neutral, happy, angry, sad}, renormalised.

    Returns clip_id, q_neutral, q_happy, q_angry, q_sad, mass4 (share of all votes that fell in those
    four classes) and ``keep`` (mass4 >= min_mass and at least one vote). q_* are NaN for clips with
    no votes in the four classes.
    """
    if "aud_n_votes" not in meta:
        raise ValueError("metadata has no audio-only vote columns (aud_votes_*)")
    counts = meta[[f"aud_votes_{c}" for c in SOFT_LABEL_CODES]].to_numpy(dtype=float)
    n = meta["aud_n_votes"].to_numpy(dtype=float)
    in4 = counts.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        q = counts / in4[:, None]
        mass = np.where(n > 0, in4 / n, 0.0)
    out = pd.DataFrame({"clip_id": meta["clip_id"].to_numpy()})
    for j, t in enumerate(("neutral", "happy", "angry", "sad")):
        out[f"q_{t}"] = np.where(in4 > 0, q[:, j], np.nan)
    out["mass4"] = mass
    out["keep"] = (mass >= min_mass) & (in4 > 0)
    return out


# --------------------------------------------------------------------------------------------------
# Acted references
# --------------------------------------------------------------------------------------------------

def acted_references(
    meta: pd.DataFrame,
    emotions: tuple[str, ...] = ("ANG", "HAP", "SAD"),
    valid_only: bool = True,
) -> pd.DataFrame:
    """For every NEU clip, the same actor's same-sentence clips in ``emotions``.

    Returns a long table (one row per neutral/reference pair): neutral_clip_id, actor_id, sentence,
    ref_emotion, ref_level, ref_clip_id, neutral_path, ref_path. Sentence IEO yields up to three
    references per emotion (LO/MD/HI); filter on ``ref_level`` to pick one.
    """
    m = meta[meta["is_valid"]] if valid_only and "is_valid" in meta else meta
    neu = m.loc[m["emotion"] == "NEU", ["clip_id", "actor_id", "sentence", "path"]]
    refs = m.loc[m["emotion"].isin(emotions), ["clip_id", "actor_id", "sentence", "emotion", "level", "path"]]
    pairs = neu.merge(refs, on=["actor_id", "sentence"], suffixes=("_neu", "_ref"))
    pairs = pairs.rename(columns={
        "clip_id_neu": "neutral_clip_id", "clip_id_ref": "ref_clip_id", "path_neu": "neutral_path",
        "path_ref": "ref_path", "emotion": "ref_emotion", "level": "ref_level",
    })
    cols = ["neutral_clip_id", "actor_id", "sentence", "ref_emotion", "ref_level", "ref_clip_id", "neutral_path", "ref_path"]
    return pairs[cols].sort_values(["neutral_clip_id", "ref_emotion", "ref_level"]).reset_index(drop=True)


def reference_coverage(
    meta: pd.DataFrame,
    emotions: tuple[str, ...] = ("ANG", "HAP", "SAD"),
    valid_only: bool = True,
) -> pd.DataFrame:
    """One row per NEU clip with the number of references per emotion and ``complete`` (all present)."""
    m = meta[meta["is_valid"]] if valid_only and "is_valid" in meta else meta
    neu = m.loc[m["emotion"] == "NEU", ["clip_id", "actor_id", "sentence"]].set_index("clip_id")
    pairs = acted_references(meta, emotions, valid_only)
    n = pairs.groupby(["neutral_clip_id", "ref_emotion"]).size().unstack(fill_value=0)
    n = n.reindex(index=neu.index, columns=list(emotions), fill_value=0).add_prefix("n_")
    out = neu.join(n)
    out["complete"] = (out[[f"n_{e}" for e in emotions]] > 0).all(axis=1)
    out.index.name = "neutral_clip_id"
    return out.reset_index()


# --------------------------------------------------------------------------------------------------
# Speaker-disjoint split
# --------------------------------------------------------------------------------------------------

def _allocate(n: int, ratios: dict[str, float]) -> dict[str, int]:
    """Integer counts per split that sum to ``n`` (largest-remainder rounding, in ratio order)."""
    names = list(ratios)
    total = sum(ratios.values())
    exact = [n * ratios[k] / total for k in names]
    counts = [int(np.floor(x)) for x in exact]
    for i in sorted(range(len(names)), key=lambda i: exact[i] - counts[i], reverse=True)[: n - sum(counts)]:
        counts[i] += 1
    return dict(zip(names, counts))


def make_actor_splits(
    actors: pd.DataFrame,
    ratios: dict[str, float] | None = None,
    seed: int = 0,
    stratify_by: str | None = "sex",
) -> dict[str, list[int]]:
    """Deterministically assign actors to splits, stratified on ``stratify_by`` when that column exists.

    ``actors`` needs an ``actor_id`` column (one row per actor). Returns {split: sorted actor ids}.
    """
    ratios = ratios or {"train": 0.70, "dev": 0.15, "test": 0.15}
    actors = actors.drop_duplicates("actor_id").sort_values("actor_id")
    rng = np.random.default_rng(seed)
    if stratify_by and stratify_by in actors and actors[stratify_by].notna().all():
        groups = [g["actor_id"].to_numpy() for _, g in actors.groupby(stratify_by, sort=True)]
    else:
        groups = [actors["actor_id"].to_numpy()]
    splits: dict[str, list[int]] = {k: [] for k in ratios}
    for ids in groups:
        ids = rng.permutation(ids)
        start = 0
        for name, k in _allocate(len(ids), ratios).items():
            splits[name].extend(int(a) for a in ids[start:start + k])
            start += k
    return {k: sorted(v) for k, v in splits.items()}


def save_splits(splits: dict[str, list[int]], path: str | Path, **provenance) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**provenance, "n_actors": {k: len(v) for k, v in splits.items()}, "splits": splits}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_splits(path: str | Path) -> dict[str, list[int]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["splits"]


def attach_split(meta: pd.DataFrame, splits: dict[str, list[int]]) -> pd.DataFrame:
    actor_to_split = {a: name for name, ids in splits.items() for a in ids}
    return meta.assign(split=meta["actor_id"].map(actor_to_split))


def cache_paths_16k(meta: pd.DataFrame, cache_dir: str | Path) -> pd.Series:
    """Location of each clip's 16 kHz copy under ``<cache_dir>/cremad_16k/``."""
    base = Path(cache_dir) / "cremad_16k"
    return meta["clip_id"].map(lambda c: str((base / f"{c}.wav").resolve()))
