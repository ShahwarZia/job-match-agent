"""The time budget of one match run, shared by the agent and the pipeline."""

import time
from collections.abc import Callable


class Budget:
    """The run's clock: seconds since the start, and whether the time budget
    is spent. Every step checks it before it starts something new."""

    def __init__(
        self, seconds: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._seconds = seconds
        self._clock = clock
        self._start = clock()

    def elapsed(self) -> float:
        return self._clock() - self._start

    def left(self) -> float:
        return self._seconds - self.elapsed()

    def spent(self) -> bool:
        return self.left() <= 0
