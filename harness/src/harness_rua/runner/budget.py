"""Cooperative POSIX deadline for the direct debugging path; pools enforce hard kill."""

import signal
import threading
import time
from contextlib import contextmanager


class EpisodeBudgetExceeded(TimeoutError):
    code = "EXC_EPISODE_BUDGET"

    def __init__(self):
        super().__init__("Episode wall-clock budget exceeded")


@contextmanager
def episode_deadline(seconds):
    supported = (
        hasattr(signal, "setitimer") and threading.current_thread() is threading.main_thread()
    )
    if not supported:
        yield
        return
    started = time.monotonic()
    previous_handler = signal.getsignal(signal.SIGALRM)

    def expired(signum, frame):
        raise EpisodeBudgetExceeded()

    signal.signal(signal.SIGALRM, expired)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0] > 0:
            signal.setitimer(
                signal.ITIMER_REAL,
                max(0.001, previous_timer[0] - (time.monotonic() - started)),
                previous_timer[1],
            )


@contextmanager
def episode_working_directory(directory):
    """MuJoCo's native diagnostic file uses CWD; isolate it per serial worker episode."""
    import os
    from pathlib import Path

    previous = Path.cwd()
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    os.chdir(directory)
    try:
        yield
    finally:
        os.chdir(previous)
