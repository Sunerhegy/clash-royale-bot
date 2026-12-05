"""Load brake: keeps CPU and GPU permanently under a limit (default 80 %).

The most expensive part is troop detection. It runs on the CPU (DETECTOR_DEVICE = "cpu", because the GPU has
only a few hundred MiB free while the emulator renders several Android profiles), needs about 1.4 s per frame,
and runs once per account. PyTorch takes all cores by default, so several processes add up to 100 %.

Two layers:

1. HARD LIMIT, once at start (`starten`):
   - CPU affinity to a share of the cores. A core the process may not run on cannot be saturated by it.
   - Limited PyTorch threads; more threads than cores makes detection slower, not faster.
   - Process priority below normal so the PC stays usable (Windows prefers foreground windows).

2. SOFT CONTROL, continuously (`bremse`):
   The hard limit only covers our own processes. Most of the load comes from the emulator itself (measured
   20.5 % CPU and 34 % GPU with NO bot running). If the total load still goes over the limit, `bremse` lengthens
   the pauses in the game loop and in detection until it is below again. The bot slows down but keeps playing.

Measured system-wide, not only the own process: the limit is for the machine.
"""

from __future__ import annotations

import os
import threading
import time

CPU_GRENZE = 80.0
GPU_GRENZE = 80.0

# Share of the cores our processes may use at all.
#
# The limit is the MACHINE under 80 %, and the machine runs more than the bot: the emulator alone needs about
# 14 %, window management and the rest another 8 %. With 0.8 the sum went over (94 % peak). The controller alone
# is not enough: it measures with two seconds of delay and catches the average, not the peaks.
#
# 0.6 means 14 of 24 cores, so three bots together use at most 58 % of the machine. Plus emulator and rest it
# stays under 80 % without the controller stepping in; the controller stays as a second layer.
KERN_ANTEIL = 0.6

# Percentage points above the limit at which the brake is fully applied.
#
# With 20 the gain was too small (83.4 % measured instead of 80; three points gave only 15 % braking). With 8 the
# same three points give 37 % (0.68 s), and from 88 % the full brake applies.
#
# Upper bound stays safe: full brake adds 1.8 s, with 1.4 s compute a cycle of 3.2 s, still under the 4 s after
# which a detection result is discarded as too old.
_SPANNE = 8.0

# How often to re-measure. More often does not help: load changes every second anyway and every
# measurement costs something.
_MESSABSTAND = 2.0

_zustand = {"cpu": 0.0, "gpu": 0.0, "stand": 0.0}
_messthread: threading.Thread | None = None
_lock = threading.Lock()


def _gpu_ablesen():
    """GPU usage in percent, or None if not readable."""
    try:
        import pynvml
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        return float(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
    except Exception:  # noqa: BLE001 -- without GPU measurement only the CPU is throttled
        return None


def _messschleife() -> None:
    import psutil

    try:
        import pynvml
        pynvml.nvmlInit()
    except Exception:  # noqa: BLE001
        pass

    psutil.cpu_percent(interval=None)  # discard the first measurement (always 0)
    while True:
        try:
            cpu = psutil.cpu_percent(interval=_MESSABSTAND)
            gpu = _gpu_ablesen()
            with _lock:
                _zustand["cpu"] = cpu
                if gpu is not None:
                    _zustand["gpu"] = gpu
                _zustand["stand"] = time.time()
        except Exception:  # noqa: BLE001 -- the measuring thread must never die
            time.sleep(_MESSABSTAND)


def _messung_starten() -> None:
    global _messthread
    if _messthread is not None:
        return
    _messthread = threading.Thread(target=_messschleife, daemon=True)
    _messthread.start()


def starten(bezeichnung: str = "", torch_threads: int | None = None) -> str:
    """Set a hard upper limit. Returns a line for the log.

    Call exactly once at the start of every bot/training process.
    """
    meldungen = []

    try:
        import psutil
        p = psutil.Process()
        kerne = psutil.cpu_count() or 1
        erlaubt = max(1, int(kerne * KERN_ANTEIL))

        try:
            p.cpu_affinity(list(range(erlaubt)))
            meldungen.append(f"{erlaubt}/{kerne} Kerne")
        except Exception as fehler:  # noqa: BLE001 -- e.g. not allowed in containers
            meldungen.append(f"Kernbindung nicht moeglich ({fehler})")

        try:
            p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            meldungen.append("Prioritaet unter Normal")
        except Exception:  # noqa: BLE001
            pass
    except Exception as fehler:  # noqa: BLE001
        meldungen.append(f"psutil nicht verfuegbar ({fehler})")
        erlaubt = 4

    # Three bots share the allowed cores. Without this limit every PyTorch call starts as many threads as the
    # machine has cores, so three bots run three times as many threads as cores.
    threads = torch_threads if torch_threads is not None else max(2, erlaubt // 3)
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    try:
        import torch
        torch.set_num_threads(threads)
        meldungen.append(f"{threads} Rechenthreads")
    except Exception:  # noqa: BLE001
        pass

    _messung_starten()
    name = bezeichnung or "Prozess"
    return f"LASTBREMSE {name}: " + ", ".join(meldungen) + \
           f" | Ziel: CPU<={CPU_GRENZE:.0f}% GPU<={GPU_GRENZE:.0f}%"


def auslastung() -> tuple[float, float]:
    """Zuletzt gemessene (CPU, GPU) in Prozent."""
    with _lock:
        return _zustand["cpu"], _zustand["gpu"]


def ueberlast() -> float:
    """How far over the limit are we? 0.0 = below, 1.0 = far above."""
    cpu, gpu = auslastung()
    ueber = max(cpu - CPU_GRENZE, gpu - GPU_GRENZE, 0.0)
    return min(1.0, ueber / _SPANNE)


def bremse(basis: float, hoechstens: float = 0.5) -> float:
    """Sleep `basis` seconds, plus extra when load is too high.

    `hoechstens` is the maximum extra. Keep it small for the game loop (it must react to the game); for troop
    detection it may be large: it is the most expensive part, and a two-second-old detection is still usable.

    Returns the actual extra (for logging/diagnosis).
    """
    aufschlag = ueberlast() * hoechstens
    if basis + aufschlag > 0:
        time.sleep(basis + aufschlag)
    return aufschlag
