"""Load scored items (any manifest + shard root) and add the derived metrics used across analyses.

Derived columns, all relative to each item's unedited neutral clip (the sweep's ``identity`` items):
  d_utmos, d_dnsmos_ovrl     naturalness change
  spk_sim                    ECAPA cosine to the unedited clip
  crowd_mean__p_<t>          mean of the two CREMA-D crowd judges
  audeering_msp_dim__low_arousal
  plaus_<t>                  prosody plausibility (train-actor fit; serhack.prosody.plausibility)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from serhack.config import load_paths
from serhack.utils.shards import ShardStore

SCORERS = ("prosody", "w2v2_heads", "e2v_heads", "odyssey", "audeering", "utmos", "dnsmos", "whisper", "ecapa", "hard_wavlm", "hard_w2v2")
TARGETS3 = ("happy", "angry", "sad")


def sweep_root() -> Path:
    """The sweep's results dir: unedited baselines and acted references are fixed inputs, so scratch runs
    (SERHACK_RESULTS) fall back to the repository's real results directory."""
    from serhack.config import repo_root

    for root in (load_paths().results, repo_root() / "results"):
        if (root / "sweep" / "items_scored.parquet").is_file():
            return root / "sweep"
    raise FileNotFoundError("sweep results not found; run sweep_analyze.py first")


def sweep_items() -> pd.DataFrame:
    return pd.read_parquet(sweep_root() / "items_scored.parquet")


def sweep_baseline() -> pd.DataFrame:
    """Unedited neutral clips (sweep identity items), indexed by neutral_clip_id."""
    items = sweep_items()
    return items[items["setting_id"] == "identity"].set_index("neutral_clip_id")


def identity_embeddings() -> dict[str, np.ndarray]:
    ecapa = ShardStore(sweep_root() / "shards" / "ecapa").read()
    ecapa = ecapa[ecapa["item_id"].str.startswith("identity|")]
    return {i.split("|", 1)[1]: np.asarray(e, dtype=np.float32) for i, e in zip(ecapa["item_id"], ecapa["spk_emb"])}


def add_plausibility(df: pd.DataFrame) -> pd.DataFrame:
    from serhack.prosody.plausibility import fit_plausibility

    paths = load_paths()
    src = paths.data_cache / "prosody" / "cremad_prosody.parquet"
    if not src.is_file() or "speech_duration_s" not in df or ("corpus" in df and (df["corpus"] == "iemocap").all()):
        return df  # plausibility is fit on CREMA-D actors and sentences only
    train = set(json.loads((paths.data_cache / "splits" / "cremad_splits.json").read_text(encoding="utf-8"))["splits"]["train"])
    norm, gauss = fit_plausibility(pd.read_parquet(src), train)
    z = norm.transform(df)
    for t in TARGETS3:
        df[f"plaus_{t}"] = gauss.distance(z, t)
    return df


def load_scored(manifest: pd.DataFrame, shard_root: Path, base: pd.DataFrame | None = None,
                embeddings: dict | None = None) -> pd.DataFrame:
    df = manifest.copy()
    for s in SCORERS:
        part = ShardStore(Path(shard_root) / s).read()
        if not part.empty:
            df = df.merge(part, on="item_id", how="left")
    base = sweep_baseline() if base is None else base
    for q in ("utmos", "dnsmos_ovrl"):
        if q in df:
            df[f"d_{q}"] = df[q].to_numpy() - base[q].reindex(df["neutral_clip_id"]).to_numpy()
    if "spk_emb" in df:
        emb = identity_embeddings() if embeddings is None else embeddings
        sims = []
        for c, e in zip(df["neutral_clip_id"], df["spk_emb"]):
            b = emb.get(c)
            if e is None or b is None or (isinstance(e, float) and np.isnan(e)):
                sims.append(np.nan)
                continue
            a = np.asarray(e, dtype=np.float32)
            sims.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))))
        df["spk_sim"] = sims
        df = df.drop(columns="spk_emb")
    for t in TARGETS3:
        cols = [f"cremad_crowd_judge_{b}__p_{t}" for b in ("wav2vec2_base", "emotion2vec_base")]
        if all(c in df for c in cols):
            df[f"crowd_mean__p_{t}"] = df[cols].mean(axis=1)
    if "audeering_msp_dim__arousal" in df:
        df["audeering_msp_dim__low_arousal"] = 1 - df["audeering_msp_dim__arousal"]
    return add_plausibility(df)


def prosody_change(df: pd.DataFrame, base: pd.DataFrame | None = None) -> pd.DataFrame:
    """Measured prosody relative to the unedited clip."""
    b = (sweep_baseline() if base is None else base).reindex(df["neutral_clip_id"])
    return pd.DataFrame({
        "dF0_mean_st": df["f0_mean_st"].to_numpy() - b["f0_mean_st"].to_numpy(),
        "F0_range_ratio": df["f0_range_st"].to_numpy() / b["f0_range_st"].to_numpy(),
        "duration_ratio": df["duration_s"].to_numpy() / b["duration_s"].to_numpy(),
        "rate_ratio": b["duration_s"].to_numpy() / df["duration_s"].to_numpy(),
        "dIntensity_mean_db": df["intensity_mean_db"].to_numpy() - b["intensity_mean_db"].to_numpy(),
        "intensity_range_ratio": df["intensity_range_db"].to_numpy() / b["intensity_range_db"].to_numpy(),
    }, index=df.index)
