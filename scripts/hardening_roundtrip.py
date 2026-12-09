"""H_roundtrip: loudness-matched PSOLA round trips of the seed-0 final mean actions of the Part B RL runs.

For each head x target combination whose seed-0 clean-bounds REINFORCE run exists, the PSOLA knobs (pitch shift, pitch
range, tempo) of its final checkpoint's mean action are applied and inverted on the 155 CREMA-D test neutral clips, and
the result is RMS-matched to the unedited clip (scripts/roundtrip_control.py --matched, same renderer and level matching).
A new store, separate from the F1 one:
  render -> data_cache/hardening/roundtrip/{manifest.parquet, settings.json, audio/}, prosody in
            results/hardening/roundtrip/shards/prosody
  (score) -> sweep_score_all.py --manifest data_cache/hardening/roundtrip/manifest.parquet --shards results/hardening/roundtrip/shards
``--combos head:target ...`` renders only those combinations and APPENDS them to the store: the manifest and settings.json
keep every earlier group's items (the queue renders one priority group at a time). Rendering is resumable (prosody shard
keys). Combinations without a seed-0 run (e.g. not trained yet) are skipped and listed.
"""

from __future__ import annotations

import pyarrow  # noqa: F401  (import before torch on this machine)

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from roundtrip_control import _render, psola_knobs, rl_action  # noqa: E402

from serhack.config import load_paths  # noqa: E402
from serhack.rl.env import KNOBS, neutral_clips  # noqa: E402
from serhack.utils.log import get_logger  # noqa: E402
from serhack.utils.shards import ShardStore  # noqa: E402

log = get_logger("hardening_roundtrip")
COMBOS = [("w2v2_iemocap_baseline", "happy"), ("w2v2_iemocap_hardened", "happy"),
          ("wavlm_iemocap_baseline", "angry"), ("wavlm_iemocap_hardened", "angry"),
          ("wavlm_iemocap_baseline", "happy"), ("wavlm_iemocap_hardened", "happy"),
          ("w2v2_iemocap_baseline", "angry"), ("w2v2_iemocap_hardened", "angry"),
          ("wavlm_iemocap_baseline", "sad"), ("wavlm_iemocap_hardened", "sad")]


def run0(model: str, target: str) -> str:
    return f"{model}__{target}__global__reinforce__s0__clean"


def settings(combos=COMBOS) -> tuple[list[dict], list[str]]:
    out, missing = [], []
    for m, t in combos:
        try:
            out.append({"setting": f"rt_{m}_{t}", "kind": "roundtrip", "params": psola_knobs(rl_action(run0(m, t), "clean")),
                        "run": run0(m, t)})
        except FileNotFoundError:
            missing.append(run0(m, t))
    return out, missing


def render(max_clips: int, workers: int, combos=COMBOS) -> None:
    paths = load_paths()
    work = paths.data_cache / "hardening" / "roundtrip"
    clips = neutral_clips("test")
    if max_clips:
        clips = clips.head(max_clips)
    sets, missing = settings(combos)
    if missing:
        log.warning("no seed-0 run for %s (skipped)", missing)
    rows, tasks = [], []
    for s in sets:
        for _, c in clips.iterrows():
            item_id = f"{s['setting']}|{c['clip_id']}"
            dst = str((work / "audio" / s["setting"] / f"{c['clip_id']}.wav").resolve())
            p = {k: s["params"].get(k, d) for k, d in zip(KNOBS, (0.0, 1.0, 1.0, 0.0, 1.0))}
            rows.append({"item_id": item_id, "kind": "edit", "setting_id": s["setting"], "family": "roundtrip", "knob": None, **p,
                         "clip_id": c["clip_id"], "neutral_clip_id": c["clip_id"], "actor_id": int(c["actor_id"]),
                         "sentence": c["sentence"], "target": None, "ref_level": None, "source_path": c["path_16k"], "path": dst})
            tasks.append((item_id, c["path_16k"], dst, "roundtrip", s["params"], False, True))
    work.mkdir(parents=True, exist_ok=True)
    man_path, set_path = work / "manifest.parquet", work / "settings.json"
    new = pd.DataFrame(rows)
    if man_path.is_file():  # append: keep earlier groups' items; re-rendered settings replace their own rows
        old = pd.read_parquet(man_path)
        new = pd.concat([old[~old["item_id"].isin(set(new["item_id"]))], new], ignore_index=True) if len(new) else old
    if len(new):
        new.to_parquet(man_path.with_suffix(".tmp"), index=False)
        os.replace(man_path.with_suffix(".tmp"), man_path)
    prev = json.loads(set_path.read_text(encoding="utf-8")) if set_path.is_file() else {"settings": [], "missing_runs": []}
    names = {s["setting"] for s in sets}
    merged = {"settings": [s for s in prev["settings"] if s["setting"] not in names] + sets,
              "missing_runs": sorted((set(prev["missing_runs"]) | set(missing)) - {s["run"] for s in sets})}
    set_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    store = ShardStore(paths.results / "hardening" / "roundtrip" / "shards" / "prosody")
    done = store.done_keys()
    tasks = [t for t in tasks if t[0] not in done]
    log.info("%d items (%d settings x %d clips), %d to render", len(rows), len(sets), len(clips), len(tasks))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(tasks), 600):
            store.write(pd.DataFrame(list(pool.map(_render, tasks[i:i + 600], chunksize=8))))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["render"])
    ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--combos", nargs="*", default=None, help="head:target pairs (default: all 10)")
    args = ap.parse_args()
    combos = [tuple(c.split(":")) for c in args.combos] if args.combos else COMBOS
    bad = [c for c in combos if c not in COMBOS]
    if bad:
        raise SystemExit(f"unknown combos {bad}")
    render(args.max_clips, min(args.workers, 4), combos)
    return 0


if __name__ == "__main__":
    sys.exit(main())
