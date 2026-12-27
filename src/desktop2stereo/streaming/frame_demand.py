"""Capture pacing for a stream encoder that shares the GPU with stereo inference."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable


class FrameDemand:
    """Tell the capture loop when the encoder can use another frame.

    Frames captured faster than the client plays or the encoder keeps up with
    cost GPU time and are then thrown away, which slows the encoder further.
    """

    def __init__(self, backlogged: Callable[[], bool], *, clock=time.perf_counter) -> None:
        self._backlogged = backlogged
        self._clock = clock
        self._changed = threading.Condition()
        self._interval = 0.0
        self._next_at = 0.0
        self._pacing = False

    @property
    def pacing(self) -> bool:
        """Whether capture follows this demand, so frames already arrive on cadence."""
        return self._interval > 0.0 and self._pacing

    def open(self, fps: float) -> None:
        with self._changed:
            self._interval = 1.0 / max(1.0, float(fps))
            self._next_at = 0.0
            self._pacing = False
            self._changed.notify_all()

    def close(self) -> None:
        with self._changed:
            self._interval = 0.0
            self._changed.notify_all()

    def wait(self, timeout: float) -> bool:
        """Wait until a frame is wanted; False when `timeout` passes first."""
        with self._changed:
            deadline = self._clock() + timeout
            while self._interval > 0.0:
                now = self._clock()
                backlogged = self._backlogged()
                if not backlogged and now >= self._next_at:
                    return True
                if now >= deadline:
                    return False
                wake_at = deadline if backlogged else min(deadline, self._next_at)
                self._changed.wait(max(0.0, wake_at - now))
            return True

    def captured(self) -> None:
        with self._changed:
            self._pacing = True
            # Keep the average rate through jitter, without a burst after a pause.
            self._next_at = max(self._next_at + self._interval, self._clock())

    def backlog_cleared(self) -> None:
        with self._changed:
            self._changed.notify_all()
