"""GPU status logging and a thermal pause for long jobs on a laptop GPU.

This machine has hit CLOCK_WATCHDOG_TIMEOUT (0x101) bugchecks under sustained load, so long jobs
log temperature and pause when the GPU runs hot.
"""

from __future__ import annotations

import shutil
import subprocess
import time


def gpu_status() -> dict | None:
    """Temperature (C), utilisation (%), memory used (MiB) from nvidia-smi, or None if unavailable."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=temperature.gpu,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5, check=True).stdout.strip().splitlines()[0]
        temp, util, mem = (float(v) for v in out.split(","))
        return {"temp_c": temp, "util_pct": util, "mem_mib": mem}
    except (subprocess.SubprocessError, ValueError, IndexError, OSError):
        return None


def thermal_pause(log=None, max_c: float = 83.0, resume_c: float = 72.0, poll_s: float = 10.0) -> float:
    """If the GPU is at/above ``max_c``, wait until it cools to ``resume_c``. Returns seconds waited."""
    status = gpu_status()
    if status is None or status["temp_c"] < max_c:
        return 0.0
    start = time.time()
    if log:
        log.warning("GPU at %.0f C; pausing until %.0f C", status["temp_c"], resume_c)
    while status is not None and status["temp_c"] > resume_c:
        time.sleep(poll_s)
        status = gpu_status()
    return time.time() - start
