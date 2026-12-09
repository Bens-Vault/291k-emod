"""IEMOCAP generalization stores and loaders (the IEMOCAP counterparts of the CREMA-D sweep baseline).

  base   unedited Session 5 source clips (setting "identity") + speaker-matched references (kind "ref"),
         scored with every scorer: <work>/iemocap_base/manifest.parquet, results/generalization/base/shards/
  eval   RL edits on the source clips (serhack.rl.evalset, corpus="iemocap"): G1 zero-shot CREMA-D policies
         (runs' eval_map_iemocap.parquet) and G2 IEMOCAP-trained runs (eval_map.parquet)
References are speaker-matched, NOT text-matched: an acted reference value for a source clip is the mean over
its speaker's Session 5 utterances labelled with the target.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from serhack.analysis import load_scored
from serhack.config import load_paths, rl_work_dir
from serhack.data.iemocap_gen import load_set
from serhack.utils.shards import ShardStore

CORPUS = "iemocap"


def base_dirs() -> tuple[Path, Path]:
    return rl_work_dir() / "iemocap_base", load_paths().results / "generalization" / "base" / "shards"


def base_manifest() -> pd.DataFrame:
    src, refs = load_set("sources"), load_set("refs")
    common = dict(family="base", knob=None, pitch_shift_st=0.0, pitch_range=1.0, tempo=1.0, gain_db=0.0, energy_contour=1.0,
                  sentence=None, ref_level=None, corpus=CORPUS)
    a = pd.DataFrame({"item_id": "identity|" + src["clip_id"], "kind": "identity", "setting_id": "identity", "clip_id": src["clip_id"],
                      "neutral_clip_id": src["clip_id"], "actor_id": src["actor_id"], "target": None, "source_path": src["path_16k"],
                      "path": src["path_16k"], "ref_text": src["ref_text"], **common})
    b = pd.DataFrame({"item_id": "ref|" + refs["clip_id"], "kind": "ref", "setting_id": "ref", "clip_id": refs["clip_id"],
                      "neutral_clip_id": None, "actor_id": refs["actor_id"], "target": refs["target"], "source_path": refs["path_16k"],
                      "path": refs["path_16k"], "ref_text": refs["ref_text"], **common})
    return pd.concat([a, b], ignore_index=True)


def identity_embeddings() -> dict[str, np.ndarray]:
    _, shards = base_dirs()
    e = ShardStore(shards / "ecapa").read()
    e = e[e["item_id"].str.startswith("identity|")]
    return {i.split("|", 1)[1]: np.asarray(v, dtype=np.float32) for i, v in zip(e["item_id"], e["spk_emb"])}


def load_base() -> pd.DataFrame:
    """Scored base items (unedited sources and references); d_* columns are NaN, spk_sim is vs the source."""
    work, shards = base_dirs()
    man = pd.read_parquet(work / "manifest.parquet")
    empty = pd.DataFrame(columns=["utmos", "dnsmos_ovrl"], dtype=float)
    return load_scored(man, shards, base=empty, embeddings=identity_embeddings())


def baseline() -> pd.DataFrame:
    """Unedited source clips, indexed by neutral_clip_id (the IEMOCAP counterpart of sweep_baseline())."""
    b = load_base()
    return b[b["kind"] == "identity"].set_index("neutral_clip_id")


def references() -> pd.DataFrame:
    b = load_base()
    return b[b["kind"] == "ref"].reset_index(drop=True)


def speaker_matched_ref(col: str, target: str, clip_speakers: pd.Series, refs: pd.DataFrame | None = None) -> float:
    """Acted reference level for a set of source clips: per speaker, the mean of ``col`` over that speaker's
    ``target`` references, averaged with each source clip's weight (not text-matched)."""
    refs = references() if refs is None else refs
    per_spk = refs[refs["target"] == target].groupby("actor_id")[col].mean()
    return float(per_spk.reindex(clip_speakers.to_numpy()).mean())


def load_eval(base: pd.DataFrame | None = None) -> pd.DataFrame:
    from serhack.rl.evalset import eval_dirs

    work, shards = eval_dirs(CORPUS)
    man = work / "manifest.parquet"
    if not man.is_file():
        return pd.DataFrame()
    return load_scored(pd.read_parquet(man), shards, base=baseline() if base is None else base, embeddings=identity_embeddings())
