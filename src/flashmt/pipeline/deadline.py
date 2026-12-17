"""Bound the caller's wait and the amount of outstanding backend work."""

from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore
from time import monotonic


class DeadlineExceeded(TimeoutError):
    pass


class BackendBusy(RuntimeError):
    pass


class DeadlineRunner:
    def __init__(self, translate, *, workers, seconds):
        if not 0 < seconds <= 3:
            raise ValueError("deadline must be in (0, 3] seconds")
        self._translate = translate
        self._seconds = seconds
        self._slots = BoundedSemaphore(workers)
        self._pool = ThreadPoolExecutor(max_workers=workers)

    def __call__(self, text):
        end = monotonic() + self._seconds
        if not self._slots.acquire(blocking=False):
            raise BackendBusy("all backend workers are occupied")
        try:
            future = self._pool.submit(self._translate, text)
        except BaseException:
            self._slots.release()
            raise
        future.add_done_callback(lambda _: self._slots.release())
        try:
            value = future.result(timeout=max(0.0, end - monotonic()))
        except TimeoutError as exc:
            future.cancel()
            raise DeadlineExceeded("translation deadline exceeded") from exc
        if monotonic() >= end:
            raise DeadlineExceeded("translation deadline exceeded")
        return value

    def __enter__(self):
        return self

    def __exit__(self, *_):
        # An already-running native/network call may finish later. It retains
        # its slot until then, and its output is never sent back to the caller.
        self._pool.shutdown(wait=False, cancel_futures=True)
