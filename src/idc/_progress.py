"""Progress messages of the high-level API, sent through the ``idc`` logger."""
from __future__ import annotations

from contextlib import contextmanager
import logging
import threading
import time

logger = logging.getLogger("idc")


@contextmanager
def progress_logging(verbose: bool):
    """Yield a function that logs one INFO line (a no-op when ``verbose`` is false).

    The caller's logging configuration is used when there is one. Otherwise the lines go to ``sys.stderr`` through a
    handler that is attached only while the block runs, so importing or calling idc leaves logging as it was.
    """
    if not verbose:
        yield lambda message: None
        return
    level, handler = logger.level, None
    if level == logging.NOTSET:
        logger.setLevel(logging.INFO)
    if not logger.hasHandlers():
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    try:
        yield logger.info
    finally:
        if handler is not None:
            logger.removeHandler(handler)
        logger.setLevel(level)


class StepCounter:
    """Logs ``<name>: <step> k/total (<what>) done in <time>``; k counts finished steps, from any thread."""

    def __init__(self, log, name: str, step: str, total: int):
        self._log, self._name, self._step, self._total = log, name, step, total
        self._done, self._lock = 0, threading.Lock()

    def finished(self, what: str, start: float, status: str = "done") -> None:
        with self._lock:
            self._done += 1
            self._log(f"{self._name}: {self._step} {self._done}/{self._total} ({what}) {status} in "
                      f"{duration(time.perf_counter() - start)}")


def duration(seconds: float) -> str:
    return f"{seconds:.1f} s" if seconds < 60 else f"{seconds / 60:.1f} min"
