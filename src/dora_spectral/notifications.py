"""Optional best-effort stage alerts. Absent credentials disable them silently.

Alerts are a convenience for long unattended allocations. They are never required:
delivery failures are reported but never change an experiment's outcome or exit status,
and no analysis or report depends on them.
"""

import contextlib
import json
import os
import re
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

from dora_spectral.common.progress import format_duration

CONFIG = Path("configs/telegram.local.json")
TOKEN_PATTERN = re.compile(r"[0-9]+:[A-Za-z0-9_-]+")


def credentials(path=None):
    """Read a bot token and chat ID from the environment, else a Git-ignored local file.

    Returns None when alerts are not configured. Failure messages never echo the
    configuration contents, because those contents include the bot token.
    """
    token, chat_id = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        try:
            settings = json.loads(Path(CONFIG if path is None else path).read_text())
            token, chat_id = settings["bot_token"], settings["chat_id"]
        except FileNotFoundError:
            return None
        except Exception:
            print("[alerts] cannot read valid credentials; alerts disabled.", file=sys.stderr)
            return None
    if not isinstance(token, str) or not TOKEN_PATTERN.fullmatch(token):
        print("[alerts] invalid bot token; alerts disabled.", file=sys.stderr)
        return None
    if type(chat_id) not in (str, int) or not str(chat_id).strip():
        print("[alerts] invalid chat ID; alerts disabled.", file=sys.stderr)
        return None
    return token, str(chat_id)


def send(settings, text, *, timeout=10):
    """Deliver one short message; report failure without revealing the token."""
    token, chat_id = settings
    try:
        request = Request(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data=json.dumps({"chat_id": chat_id, "text": text}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
        if not isinstance(result, dict) or result.get("ok") is not True:
            raise ValueError("rejected")
    except Exception:
        # The exception can carry the request URL, and the URL carries the token.
        print("[alerts] delivery failed; experiment result unchanged.", file=sys.stderr)
        return False
    print("[alerts] sent.", flush=True)
    return True


class Stage:
    """One stage invocation's reported outcome and duration."""

    def __init__(self, label, clock=time.monotonic):
        self.label, self.clock = label, clock
        self.started = clock()
        self.outcome = "complete"

    def message(self):
        return f"{self.label}: {self.outcome} after {format_duration(self.clock() - self.started)}."


@contextlib.contextmanager
def stage_alerts(label, *, path=None, sender=send, clock=time.monotonic):
    """Send one alert when a stage invocation finishes, stops, or fails.

    Set stage.outcome to describe an expected stop, such as an allocation boundary.
    """
    settings = credentials(path)
    stage = Stage(label, clock)
    try:
        yield stage
    except BaseException as error:
        stage.outcome = f"failed ({type(error).__name__})"
        raise
    finally:
        if settings is not None:
            try:
                sender(settings, stage.message())
            except Exception:
                # Raising here would replace the stage's own exception with a delivery error.
                print("[alerts] delivery failed; experiment result unchanged.", file=sys.stderr)


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Check optional stage-alert delivery.")
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args(argv)
    settings = credentials(args.config)
    if settings is None:
        print(
            "Alerts are not configured. Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID, or copy "
            f"configs/telegram.example.json to {args.config}.",
            file=sys.stderr,
        )
        return 1
    return 0 if send(settings, "dora-spectral-init: alert delivery test.") else 1


if __name__ == "__main__":
    raise SystemExit(main())
