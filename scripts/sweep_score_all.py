"""Run every sweep scorer in its own process, one after another, with a cool-down between them.

Each scorer is resumable, so this can be re-run after a crash and it continues where it stopped.
Logs go to results/sweep/logs/<scorer>.log.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from serhack.config import load_paths
from serhack.utils.gpu import gpu_status
from serhack.utils.log import get_logger

log = get_logger("sweep_score_all")
ORDER = ("w2v2_heads", "e2v_heads", "audeering", "odyssey", "utmos", "ecapa", "whisper", "dnsmos")
EXTRA = ("hard_wavlm", "hard_w2v2")  # Part B hardening heads: run only when named with --only


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="*", choices=ORDER + EXTRA)
    ap.add_argument("--cooldown", type=float, default=90.0, help="seconds between scorers")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--manifest", default=None, help="passed to sweep_score.py")
    ap.add_argument("--shards", default=None, help="passed to sweep_score.py")
    ap.add_argument("--logs", default=None, help="log dir (default results/sweep/logs)")
    args = ap.parse_args()
    logs = Path(args.logs) if args.logs else load_paths().results / "sweep" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).with_name("sweep_score.py")
    failed = []
    for i, name in enumerate(args.only or ORDER):
        if i:
            log.info("cool-down %.0f s (GPU %s)", args.cooldown, gpu_status())
            time.sleep(args.cooldown)
        cmd = [sys.executable, str(script), "--scorer", name] + (["--limit", str(args.limit)] if args.limit else [])
        cmd += (["--manifest", args.manifest] if args.manifest else []) + (["--shards", args.shards] if args.shards else [])
        log.info("start %s", name)
        t0 = time.time()
        with open(logs / f"{name}.log", "a", encoding="utf-8") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
        log.info("%s exited %d after %.0f s", name, rc, time.time() - t0)
        if rc != 0:
            failed.append(name)
    if failed:
        log.error("failed: %s (re-run to resume)", failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
