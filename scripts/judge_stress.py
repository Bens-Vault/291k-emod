"""Judge stress test: do the recognizers still read ACTED emotion after artefact-only PSOLA processing?

The F1 loudness-matched round trips (edit, then inverse: two PSOLA passes, net prosody ~unchanged, RMS-matched to
the original) are applied to the acted ANG / HAP / SAD / NEU clips of the CREMA-D test actors. Settings: identity
resynthesis, the 9 single-knob round trips and the 6 combination round trips (seed-0 clean final actions), plus
``orig`` = the unprocessed clip, scored by the same code path.

  render   -> <work>/judge_stress/manifest.parquet + audio; prosody shards in results/judge_stress/shards/prosody
  score    -> sweep_score_all.py on that manifest (crowd judges + every reward model; resumable)
  analyze  -> results/final/v2/judge_stress_*.csv (accuracy vs intended / crowd, confusion change, growth with size)

No training, no new data: only test-actor clips already in the local CREMA-D mirror.
"""

from __future__ import annotations

import pyarrow  # noqa: F401  (import before torch on this machine)

import argparse
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from roundtrip_control import _render, settings  # noqa: E402

from serhack.config import load_paths, rl_work_dir  # noqa: E402
from serhack.rl.env import KNOBS  # noqa: E402
from serhack.utils.log import get_logger  # noqa: E402
from serhack.utils.shards import ShardStore  # noqa: E402

log = get_logger("judge_stress")
EMOTIONS = ("NEU", "HAP", "ANG", "SAD")
SCORERS = ("w2v2_heads", "e2v_heads", "audeering", "odyssey")


def stress_settings() -> list[dict]:
    """F1 settings without the wide Odyssey/angry action (rt_rl): resynth, 9 single-knob, 6 combinations."""
    return [s for s in settings(matched=True) if s["setting"] != "rt_rl"]


def acted_clips() -> pd.DataFrame:
    paths = load_paths()
    meta = pd.read_parquet(paths.data_cache / "cremad_metadata.parquet")
    return meta[(meta["split"] == "test") & meta["is_valid"] & meta["emotion"].isin(EMOTIONS)].reset_index(drop=True)


def render(max_clips: int, workers: int) -> None:
    work = rl_work_dir() / "judge_stress"
    clips = acted_clips()
    if max_clips:
        clips = clips.groupby("emotion").head(max_clips)
    sets = stress_settings()
    rows, tasks = [], []
    ident = dict(zip(KNOBS, (0.0, 1.0, 1.0, 0.0, 1.0)))
    for _, c in clips.iterrows():  # unprocessed originals, scored through the same path
        rows.append({"item_id": f"orig|{c['clip_id']}", "kind": "orig", "setting_id": "orig", "family": "orig", "knob": None, **ident,
                     "clip_id": c["clip_id"], "neutral_clip_id": c["clip_id"], "actor_id": int(c["actor_id"]), "sentence": c["sentence"],
                     "target": None, "ref_level": c["level"], "emotion": c["emotion"], "source_path": c["path_16k"], "path": c["path_16k"]})
    for s in sets:
        for _, c in clips.iterrows():
            item_id = f"{s['setting']}|{c['clip_id']}"
            dst = str((work / "audio" / s["setting"] / f"{c['clip_id']}.wav").resolve())
            rows.append({"item_id": item_id, "kind": "edit", "setting_id": s["setting"], "family": s["kind"], "knob": None,
                         **{k: s["params"].get(k, d) for k, d in ident.items()}, "clip_id": c["clip_id"], "neutral_clip_id": c["clip_id"],
                         "actor_id": int(c["actor_id"]), "sentence": c["sentence"], "target": None, "ref_level": c["level"],
                         "emotion": c["emotion"], "source_path": c["path_16k"], "path": dst})
            tasks.append((item_id, c["path_16k"], dst, s["kind"], s["params"], s.get("force", False), True))
    work.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(work / "manifest.parquet", index=False)
    (work / "settings.json").write_text(json.dumps(sets, indent=2), encoding="utf-8")
    store = ShardStore(load_paths().results / "judge_stress" / "shards" / "prosody")
    done = store.done_keys()
    tasks = [t for t in tasks if t[0] not in done]
    log.info("%d items (%d settings + orig x %d clips), %d to render", len(rows), len(sets), len(clips), len(tasks))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for s in range(0, len(tasks), 600):
            store.write(pd.DataFrame(list(pool.map(_render, tasks[s:s + 600], chunksize=8))))
            log.info("rendered %d/%d", min(s + 600, len(tasks)), len(tasks))


def score(cooldown: float) -> int:
    paths = load_paths()
    man = rl_work_dir() / "judge_stress" / "manifest.parquet"
    cmd = [sys.executable, str(ROOT / "scripts" / "sweep_score_all.py"), "--manifest", str(man),
           "--shards", str(paths.results / "judge_stress" / "shards"), "--logs", str(paths.results / "judge_stress" / "logs"),
           "--cooldown", str(cooldown), "--only", *SCORERS]
    return subprocess.run(cmd, cwd=ROOT).returncode


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["render", "score", "analyze"])
    ap.add_argument("--max-clips", type=int, default=0, help="per emotion (testing)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cooldown", type=float, default=20.0)
    args = ap.parse_args()
    if args.step == "render":
        render(args.max_clips, args.workers)
        return 0
    if args.step == "score":
        return score(args.cooldown)
    from reanalysis_v2 import judge_stress_analysis  # noqa: E402 - analysis lives with the other v2 tables

    judge_stress_analysis()
    return 0


if __name__ == "__main__":
    sys.exit(main())
