"""Allocation budgets, directory ownership and safe interruption requests."""

import fcntl
import signal
import time
from contextlib import contextmanager

from dora_spectral.training import Budget


@contextmanager
def budget_signals(budget):
    """Request a safe stop on SIGINT/SIGTERM, then restore the caller's handlers."""
    handlers = {number: signal.getsignal(number) for number in (signal.SIGTERM, signal.SIGINT)}
    try:
        for number in handlers:
            signal.signal(number, lambda signum, frame: setattr(budget, "cancelled", True))
        yield
    finally:
        for number, handler in handlers.items():
            signal.signal(number, handler)


@contextmanager
def session(directory, wall_hours):
    """Own the output directory and provide per-run budgets from one allocation."""
    directory.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + wall_hours * 3600

    def next_budget():
        budget = Budget(max(0, deadline - time.monotonic()))
        budget.check(reserve=120)
        return budget

    with (directory / "experiment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield next_budget
