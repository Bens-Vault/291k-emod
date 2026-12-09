"""Run the experiment queue unattended (resumable).

* Jobs run in order. A job's commands run as separate processes; any failure marks the job FAILED (traceback
  in its log) and the queue continues with the next job.
* <results>/queue/<job>/DONE marks finished jobs, which are skipped on restart. Unfinished or FAILED jobs are
  re-run, and every command resumes from its own saved state (RL runs from their last checkpoint, scoring
  from its shards).
* After every job: <results>/queue_status.json (status, wall time, peak GPU memory, max GPU temperature,
  attempts) and a line in <results>/queue.log.
* Jobs marked ``cancelled: true`` in the queue file are never run; they are reported as CANCELLED.
* A lock file prevents two queues at once. On Windows the process asks the OS not to sleep while it runs
  (SetThreadExecutionState). This does not change power settings, and closing the lid may still suspend.

  python scripts/run_queue.py              run / resume
  python scripts/run_queue.py --status     print a progress summary
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from serhack.config import load_paths, rl_work_dir  # noqa: E402
from serhack.utils.gpu import gpu_status  # noqa: E402


class GpuMonitor(threading.Thread):
    def __init__(self, period: float = 15.0) -> None:
        super().__init__(daemon=True)
        self.period, self.max_temp, self.peak_mem = period, None, None
        self._halt = threading.Event()  # not "_stop": that name is used internally by threading.Thread

    def run(self) -> None:
        while not self._halt.is_set():
            s = gpu_status()
            if s:
                self.max_temp = max(self.max_temp or 0, s["temp_c"])
                self.peak_mem = max(self.peak_mem or 0, s["mem_mib"])
            self._halt.wait(self.period)

    def stop(self) -> None:
        self._halt.set()


def keep_awake(on: bool) -> None:
    if os.name != "nt":
        return
    import ctypes

    # ES_DISPLAY_REQUIRED as well: on this Modern Standby laptop ES_SYSTEM_REQUIRED alone does not prevent standby
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x00000001, 0x00000002
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ((ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED) if on else 0))


def pid_alive(pid: int) -> bool:
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        # PIDs are reused: a stale lock must not be honoured because some unrelated process now has that PID
        return any(str(pid) in line.split() and line.lower().startswith("python") for line in out.splitlines())
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def expand(cmd: list[str], subs: dict[str, str]) -> list[str]:
    out = []
    for a in cmd:
        for k, v in subs.items():
            a = a.replace("{" + k + "}", v)
        out.append(a)
    return out


class Queue:
    def __init__(self, queue_file: Path, cooldown: float) -> None:
        self.paths = load_paths()
        self.spec = yaml.safe_load(queue_file.read_text(encoding="utf-8"))
        self.cooldown = cooldown
        self.root = self.paths.results / "queue"
        self.status_file = self.paths.results / "queue_status.json"
        self.log_file = self.paths.results / "queue.log"
        self.subs = {"py": sys.executable, "results": str(self.paths.results), "work": str(rl_work_dir(self.paths)),
                     "root": str(ROOT), "cache": str(self.paths.data_cache)}
        self.status = json.loads(self.status_file.read_text(encoding="utf-8")) if self.status_file.is_file() else {}

    def log(self, msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def save_status(self) -> None:
        tmp = self.status_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.status, indent=2), encoding="utf-8")
        os.replace(tmp, self.status_file)

    def job_dir(self, job_id: str) -> Path:
        return self.root / job_id

    def is_done(self, job_id: str) -> bool:
        return (self.job_dir(job_id) / "DONE").is_file()

    def run_job(self, job: dict) -> str:
        d = self.job_dir(job["id"])
        d.mkdir(parents=True, exist_ok=True)
        (d / "FAILED").unlink(missing_ok=True)
        mon = GpuMonitor()
        mon.start()
        t0 = time.time()
        state, err = "DONE", None
        try:
            with open(d / "job.log", "a", encoding="utf-8") as logf:
                for cmd in job["cmds"]:
                    cmd = expand(cmd, self.subs)
                    logf.write(f"\n### {time.strftime('%H:%M:%S')} $ {' '.join(cmd)}\n")
                    logf.flush()
                    rc = subprocess.run(cmd, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT).returncode
                    if rc != 0:
                        raise RuntimeError(f"command exited {rc}: {' '.join(cmd[:4])} ...")
        except Exception:  # noqa: BLE001 - never let one job stop the queue
            state, err = "FAILED", traceback.format_exc()
            (d / "FAILED").write_text(err, encoding="utf-8")
            with open(d / "job.log", "a", encoding="utf-8") as logf:
                logf.write("\n" + err)
        finally:
            mon.stop()
        if state == "DONE":
            (d / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
        prev = self.status.get(job["id"], {})
        self.status[job["id"]] = {"status": state, "group": job.get("group"), "wall_s": round(time.time() - t0, 1),
                                  "peak_gpu_mem_mib": mon.peak_mem, "max_gpu_temp_c": mon.max_temp,
                                  "attempts": prev.get("attempts", 0) + 1, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                                  "error": err.strip().splitlines()[-1] if err else None}
        self.save_status()
        self.log(f"{job['id']}: {state} in {time.time() - t0:.0f} s (GPU max {mon.max_temp} C, peak {mon.peak_mem} MiB)")
        return state

    def run(self) -> int:
        jobs = self.spec["jobs"]
        cancelled = [j for j in jobs if j.get("cancelled")]
        todo = [j for j in jobs if not self.is_done(j["id"]) and not j.get("cancelled")]
        self.log(f"queue start: {len(jobs)} jobs, {len(jobs) - len(todo) - len(cancelled)} already done, "
                 + (f"{len(cancelled)} cancelled, " if cancelled else "") + f"{len(todo)} to run")
        for j in jobs:
            entry = self.status.setdefault(j["id"], {})
            if j.get("cancelled"):
                entry.update(status="CANCELLED", group=j.get("group"), error=j.get("cancel_reason"))
            elif self.is_done(j["id"]):
                entry["status"] = "DONE"
            elif entry.get("status") != "FAILED":  # keep FAILED visible until the retry runs
                entry["status"] = "PENDING"
        self.save_status()
        failed = 0
        for k, job in enumerate(todo):
            self.status[job["id"]]["status"] = "RUNNING"
            self.save_status()
            self.log(f"{job['id']}: start ({k + 1}/{len(todo)})")
            failed += self.run_job(job) == "FAILED"
            if k < len(todo) - 1 and self.cooldown:
                time.sleep(self.cooldown)
        self.log(f"queue end: {failed} failed")
        return 1 if failed else 0


def print_status(q: Queue) -> None:
    rows = []
    for j in q.spec["jobs"]:
        s = q.status.get(j["id"], {})
        st = "CANCELLED" if j.get("cancelled") else "DONE" if q.is_done(j["id"]) else s.get("status", "PENDING")
        err = j.get("cancel_reason") if j.get("cancelled") else s.get("error")
        rows.append((j["id"], st, s.get("wall_s"), s.get("max_gpu_temp_c"), err, j.get("group", "")))
    counts = {k: sum(r[1] == k for r in rows) for k in ("DONE", "RUNNING", "FAILED", "PENDING", "CANCELLED")}
    print(f"{counts}  (log: {q.log_file})")
    for r in rows:
        print(f"  {r[1]:9s} {r[5]:17s} {r[0]:40s} {'' if r[2] is None else f'{r[2] / 60:6.1f} min'}"
              f"{'' if r[3] is None else f'  GPU max {r[3]:.0f} C'}{'  ' + r[4] if r[4] else ''}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queue", default=str(ROOT / "configs" / "queue.yaml"))
    ap.add_argument("--cooldown", type=float, default=60.0, help="seconds between jobs")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()
    q = Queue(Path(args.queue), args.cooldown)
    if args.status:
        print_status(q)
        return 0
    lock = q.paths.results / "queue.lock"
    if lock.is_file():
        pid = int(lock.read_text().strip() or 0)
        if pid and pid_alive(pid):
            print(f"queue already running (pid {pid}); remove {lock} if that is wrong")
            return 2
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(str(os.getpid()))
    keep_awake(True)
    try:
        return q.run()
    finally:
        keep_awake(False)
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
