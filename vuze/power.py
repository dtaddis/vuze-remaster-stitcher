"""Keep the PC from going to sleep while work is running.

    with keep_awake():
        render(...)

Nested and concurrent holders are counted; the PC may sleep again once the last one has been released
for GRACE seconds (so the gap between two queued renders doesn't let an idle PC drop off). The display
can still turn off: only system sleep is held off. Windows only; elsewhere this does nothing.
"""
from __future__ import annotations

import contextlib
import os
import threading

GRACE = 60.0

_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001


class _Awake:
    """SetThreadExecutionState applies to the thread that calls it, for as long as that thread lives, so
    one long-lived thread owns the request and the holders just count up and down."""

    def __init__(self):
        self.count = 0
        self.cv = threading.Condition()
        self.thread: threading.Thread | None = None

    def acquire(self):
        with self.cv:
            self.count += 1
            if self.thread is None and os.name == "nt":
                self.thread = threading.Thread(target=self._run, name="keep-awake", daemon=True)
                self.thread.start()
            self.cv.notify_all()

    def release(self):
        with self.cv:
            self.count = max(0, self.count - 1)
            self.cv.notify_all()

    @property
    def held(self) -> bool:
        return self.count > 0

    def _run(self):
        import ctypes
        set_state = ctypes.windll.kernel32.SetThreadExecutionState
        set_state.restype = ctypes.c_uint32
        set_state.argtypes = [ctypes.c_uint32]
        awake = False
        with self.cv:
            while True:
                if self.count > 0 and not awake:
                    set_state(_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED)
                    awake = True
                elif self.count == 0 and awake:
                    # let go only once it has stayed idle for GRACE seconds
                    if not self.cv.wait_for(lambda: self.count > 0, timeout=GRACE):
                        set_state(_ES_CONTINUOUS)
                        awake = False
                    continue
                self.cv.wait()


_awake = _Awake()


@contextlib.contextmanager
def keep_awake():
    _awake.acquire()
    try:
        yield
    finally:
        _awake.release()


def is_held() -> bool:
    return _awake.held
