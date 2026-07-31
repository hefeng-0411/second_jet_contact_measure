"""Signal handlers that only set a thread-safe host flag."""

from __future__ import annotations

import signal
import threading


class StopSignal:
    def __init__(self) -> None:
        self._event = threading.Event()
        self.signal_number: int | None = None

    @property
    def requested(self) -> bool:
        return self._event.is_set()

    def _handle(self, signal_number: int, _frame: object) -> None:
        self.signal_number = signal_number
        self._event.set()

    def install(self) -> None:
        for value in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(value, self._handle)
