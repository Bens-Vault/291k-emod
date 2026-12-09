"""Build dataset metadata, splits and the 16 kHz CREMA-D cache under data_cache/.

Outputs:
  data_cache/cremad_metadata.{parquet,csv}   one row per clip (+ demographics, audio-only votes, split)
  data_cache/cremad_references.{parquet,csv} NEU clip -> same-actor/sentence ANG/HAP/SAD clips
  data_cache/splits/cremad_splits.json       speaker-disjoint train/dev/test actors
  data_cache/cremad_16k/*.wav                mono 16 kHz copies (level preserved)
  data_cache/iemocap_metadata.{parquet,csv}  one row per labelled utterance (+ label4, split)
"""

from __future__ import annotations

import argparse
import json

from serhack.config import load_data_config, load_paths
from serhack.data import cremad, iemocap
from serhack.utils.audio import cache_resampled
from serhack.utils.log import get_logger

log = get_logger("prepare_data")


def prepare_cremad(paths, cfg, cache_audio: bool, overwrite: bool, workers: int) -> None:
    c = cfg["cremad"]
    meta, info = cremad.build_metadata(paths.cremad_root, c["vote_max_first_response_ms"])
    log.info("CREMA-D: %d clips (%d empty), votes from %s", info["n_clips"], info["n_invalid"], info["votes_source"])

    actors = meta[["actor_id"] + (["sex"] if "sex" in meta else [])].drop_duplicates("actor_id")
    stratify = c["stratify_by"] if c["stratify_by"] in actors else None
    splits = cremad.make_actor_splits(actors, c["split_ratios"], cfg["seed"], stratify)
    split_path = cremad.save_splits(
        splits, paths.data_cache / "splits" / "cremad_splits.json",
        dataset="CREMA-D", seed=cfg["seed"], ratios=c["split_ratios"], stratify_by=stratify,
    )
    log.info("splits -> %s %s", split_path.name, {k: len(v) for k, v in splits.items()})
    meta = cremad.attach_split(meta, splits)

    meta["path_16k"] = cremad.cache_paths_16k(meta, paths.data_cache)
    if cache_audio:
        todo = meta[meta["is_valid"]]
        counts = cache_resampled(zip(todo["path"], todo["path_16k"]), cfg["sample_rate"], overwrite, workers)
        log.info("16 kHz cache: %s", counts)
    meta.loc[~meta["is_valid"], "path_16k"] = None

    cremad.save_metadata(meta, paths.data_cache, "cremad_metadata")
    refs = cremad.acted_references(meta, tuple(c["reference_emotions"]))
    refs.to_parquet(paths.data_cache / "cremad_references.parquet", index=False)
    refs.to_csv(paths.data_cache / "cremad_references.csv", index=False)
    (paths.data_cache / "cremad_build_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def prepare_iemocap(paths, cfg) -> None:
    c = cfg["iemocap"]
    meta = iemocap.build_metadata(paths.iemocap_root)
    meta["label4"] = meta["label"].map(iemocap.FOUR_CLASS)
    meta["split"] = iemocap.session_split(meta, c["test_session"], c["dev_session"])
    meta.to_parquet(paths.data_cache / "iemocap_metadata.parquet", index=False)
    meta.to_csv(paths.data_cache / "iemocap_metadata.csv", index=False)
    log.info("IEMOCAP: %d utterances, %d in the 4-class set", len(meta), int(meta["label4"].notna().sum()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-audio-cache", action="store_true", help="skip writing 16 kHz copies")
    ap.add_argument("--overwrite", action="store_true", help="rewrite existing 16 kHz copies")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", choices=["cremad", "iemocap"])
    args = ap.parse_args()

    paths, cfg = load_paths(), load_data_config()
    paths.data_cache.mkdir(parents=True, exist_ok=True)
    if args.only in (None, "cremad"):
        prepare_cremad(paths, cfg, not args.no_audio_cache, args.overwrite, args.workers)
    if args.only in (None, "iemocap"):
        prepare_iemocap(paths, cfg)


if __name__ == "__main__":
    main()
