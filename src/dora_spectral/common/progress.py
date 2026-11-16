"""Throttled progress lines so long generation passes are visibly alive, not hung."""

import os
import sys
import time

DEFAULT_INTERVAL = 30.0


def default_interval():
    """Allow cluster jobs to lengthen the reporting interval without code changes."""
    try:
        seconds = float(os.environ.get("DORA_PROGRESS_SECONDS", DEFAULT_INTERVAL))
    except ValueError:
        return DEFAULT_INTERVAL
    return seconds if seconds >= 0 else DEFAULT_INTERVAL


def format_duration(seconds):
    hours, remainder = divmod(int(seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    return f"{minutes}m{seconds:02d}s" if minutes else f"{seconds}s"


class Progress:
    """Report completed items no more often than interval, plus one final summary."""

    def __init__(self, label, total, *, interval=None, stream=None, clock=time.monotonic):
        self.label, self.total = label, total
        self.interval = default_interval() if interval is None else interval
        self.stream, self.clock = stream, clock
        self.started = self.reported = clock()
        self.done = 0

    def emit(self, message):
        print(f"[{self.label}] {message}", file=self.stream or sys.stdout, flush=True)

    def advance(self, count=1):
        """Count finished items; print on the interval boundary or at completion."""
        if self.total <= 0:
            return
        self.done += count
        now = self.clock()
        if self.done < self.total and now - self.reported < self.interval:
            return
        self.reported = now
        elapsed = now - self.started
        rate = self.done / elapsed if elapsed > 0 else 0
        parts = [
            f"{self.done}/{self.total} ({100 * self.done / self.total:.0f}%)",
            f"{rate:.1f}/s" if rate else "measuring rate",
            f"elapsed {format_duration(elapsed)}",
        ]
        if self.done < self.total and rate:
            parts.append(f"eta {format_duration((self.total - self.done) / rate)}")
        self.emit(" · ".join(parts))
