"""IEMOCAP generalization sets, per-annotator soft labels and transcripts.

Sets (scripts/prepare_iemocap_gen.py writes them to data_cache/iemocap_gen/):
  sources  Session 5 neutral utterances, duration in [1.5, 6] s, capped at 250 with an equal quota per speaker
           (125 each; a speaker with fewer contributes all of theirs), sampled with a fixed seed
  train    Sessions 1-4 neutral utterances, same duration filter (RL training clips)
  refs     every Session 5 utterance labelled angry / happy (happy + excited) / sad, same duration filter.
           References are SPEAKER-MATCHED but NOT TEXT-MATCHED: a source clip's reference is any utterance of
           the same speaker with the target label (IEMOCAP has no parallel sentences across emotions).
Utterances whose transcript is only non-speech tokens are dropped from every set. Columns follow the CREMA-D clip tables used by the RL code: clip_id (= utt_id), actor_id (= speaker id, a str
like "Ses05F"), sentence (None), path_16k (the release WAV, already 16 kHz mono), plus ref_text (transcript).

Annotator soft labels: the categorical lines of the EmoEvaluation files (``C-E2:<TAB>Neutral;<TAB>()``).
Only the external evaluators (C-E*) are used; the actors' self-evaluations (C-F*, C-M*) are skipped. Each
annotator has weight 1, split equally over the labels they gave. The 4-class distribution q renormalises the
mass on neutral / happy (+excited) / angry / sad; ``mass4`` is that mass's share of all votes.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS4 = ("neutral", "happy", "angry", "sad")
ANNOTATOR_MAP = {"neutral": "neutral", "neutral state": "neutral", "happiness": "happy", "excited": "happy",
                 "anger": "angry", "sadness": "sad"}
REF_LABEL4 = {"angry": "angry", "happy": "happy", "sad": "sad"}
_UTT_RE = re.compile(r"^\[[\d.]+\s*-\s*[\d.]+\]\s+(?P<utt>Ses\S+)\s+")
_ANN_RE = re.compile(r"^C-(?P<ann>[A-Z]+\d*):\s*(?P<labels>[^(]*)")
_TRANS_RE = re.compile(r"^(?P<utt>Ses\d{2}[FM]_\S+)\s+\[[\d.]+-[\d.]+\]:\s*(?P<text>.*)$")


def parse_annotator_votes(path: str | Path, external_only: bool = True) -> dict[str, list[tuple[str, list[str]]]]:
    """{utt_id: [(annotator, [labels]), ...]} from one EmoEvaluation file."""
    votes: dict[str, list[tuple[str, list[str]]]] = {}
    current = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            m = _UTT_RE.match(line)
            if m:
                current = m["utt"]
                votes[current] = []
                continue
            m = _ANN_RE.match(line)
            if m is None or current is None:
                continue
            ann = m["ann"]
            if external_only and not ann.startswith("E"):
                continue
            labels = [x.strip() for x in m["labels"].split(";") if x.strip()]
            if labels:
                votes[current].append((ann, labels))
    return votes


def soft_labels(votes: dict[str, list[tuple[str, list[str]]]]) -> pd.DataFrame:
    """Per utterance: q_<class> (4-class, renormalised), mass4, n_annotators."""
    rows = []
    for utt, anns in votes.items():
        mass = dict.fromkeys(TARGETS4, 0.0)
        total = 0.0
        for _, labels in anns:
            w = 1.0 / len(labels)
            for lab in labels:
                total += w
                c = ANNOTATOR_MAP.get(lab.lower())
                if c is not None:
                    mass[c] += w
        m4 = sum(mass.values())
        row = {"utt_id": utt, "n_annotators": len(anns), "mass4": m4 / total if total else np.nan}
        row.update({f"q_{c}": (mass[c] / m4 if m4 else np.nan) for c in TARGETS4})
        rows.append(row)
    return pd.DataFrame(rows)


def annotator_soft_labels(root: str | Path, sessions=(1, 2, 3, 4, 5)) -> pd.DataFrame:
    votes = {}
    for s in sessions:
        for txt in sorted((Path(root) / f"Session{s}" / "dialog" / "EmoEvaluation").glob("Ses*.txt")):
            votes.update(parse_annotator_votes(txt))
    return soft_labels(votes)


def clean_transcript(text: str) -> str:
    """Drop bracketed non-speech tokens ([LAUGHTER], [BREATHING], <...>) before WER."""
    text = re.sub(r"\[[^\]]*\]|<[^>]*>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def transcripts(root: str | Path, sessions=(1, 2, 3, 4, 5)) -> dict[str, str]:
    out = {}
    for s in sessions:
        for txt in sorted((Path(root) / f"Session{s}" / "dialog" / "transcriptions").glob("Ses*.txt")):
            with open(txt, encoding="utf-8", errors="replace") as f:
                for line in f:
                    m = _TRANS_RE.match(line.strip())
                    if m:
                        out[m["utt"]] = clean_transcript(m["text"])
    return out


def _clip_table(df: pd.DataFrame, texts: dict[str, str]) -> pd.DataFrame:
    return pd.DataFrame({"clip_id": df["utt_id"].to_numpy(), "actor_id": df["speaker"].to_numpy(), "sentence": None,
                         "path_16k": df["path"].to_numpy(), "duration": df["duration"].to_numpy(),
                         "session": df["session"].to_numpy(), "label": df["label"].to_numpy(),
                         "ref_text": [texts.get(u, "") for u in df["utt_id"]]})


def build_sets(meta: pd.DataFrame, texts: dict[str, str], cap: int = 250, dmin: float = 1.5, dmax: float = 6.0,
               seed: int = 0, test_session: int = 5) -> dict[str, pd.DataFrame]:
    # utterances whose transcript is only non-speech tokens ([BREATHING]) are dropped: WER is undefined for them
    ok = meta["exists"].astype(bool) & meta["duration"].between(dmin, dmax) & meta["utt_id"].map(lambda u: bool(texts.get(u)))
    neu = meta[ok & (meta["label"] == "neu")]
    test = neu[neu["session"] == test_session]
    speakers = sorted(test["speaker"].unique())
    quota = cap // len(speakers)
    rng = np.random.default_rng(seed)
    picked = []
    for spk in speakers:
        g = test[test["speaker"] == spk].sort_values("utt_id")
        take = min(quota, len(g))
        picked.append(g.iloc[np.sort(rng.choice(len(g), size=take, replace=False))])
    sources = pd.concat(picked).sort_values("utt_id")
    train = neu[neu["session"] != test_session].sort_values("utt_id")
    four = meta["label"].map({"ang": "angry", "hap": "happy", "exc": "happy", "sad": "sad"})
    refs = meta[ok & (meta["session"] == test_session) & four.notna()].assign(target=four).sort_values("utt_id")
    out = {"sources": _clip_table(sources, texts), "train": _clip_table(train, texts),
           "refs": _clip_table(refs, texts).assign(target=refs["target"].to_numpy())}
    return {k: v.reset_index(drop=True) for k, v in out.items()}


def speaker_refs(refs: pd.DataFrame, speaker: str, target: str) -> pd.DataFrame:
    """References for a source clip: the same speaker's utterances labelled ``target`` (not text-matched)."""
    if target not in REF_LABEL4:
        raise ValueError(f"target must be one of {sorted(REF_LABEL4)}")
    return refs[(refs["actor_id"] == speaker) & (refs["target"] == target)]


def gen_dir(data_cache: Path) -> Path:
    return Path(data_cache) / "iemocap_gen"


def load_set(name: str) -> pd.DataFrame:
    from serhack.config import load_paths

    path = gen_dir(load_paths().data_cache) / f"{name}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing; run scripts/prepare_iemocap_gen.py")
    return pd.read_parquet(path)
