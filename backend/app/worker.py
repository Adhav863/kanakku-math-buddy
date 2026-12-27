"""Run maths in a separate process with a time limit.

Some integrals keep SymPy busy for minutes. Python can't stop a thread, but it
can stop a process, so one hard question can't freeze the server.
"""
import multiprocessing as mp
import threading

from .config import settings
from .maths import MathError


class MathsWorker:
    def __init__(self, processes: int = 2):
        self.processes = processes
        self.pool = None
        self.lock = threading.Lock()

    def _get_pool(self):
        with self.lock:
            if self.pool is None:
                self.pool = mp.get_context("spawn").Pool(self.processes)
            return self.pool

    def run(self, function, *args, timeout: float | None = None):
        pool = self._get_pool()
        try:
            return pool.apply_async(function, args).get(timeout or settings.maths_timeout)
        except mp.TimeoutError:
            with self.lock:
                if self.pool is pool:  # another request may have replaced it already
                    self.pool = None
            pool.terminate()
            raise MathError("That took too long to work out. Try a simpler form") from None


worker = MathsWorker()
