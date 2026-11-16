import pytest

from dora_spectral.common.io import write_json
from dora_spectral.common.progress import Progress, format_duration
from dora_spectral.notifications import Stage, credentials, stage_alerts

TOKEN = "123456:AAHbogusTokenValue_-x"


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    return tmp_path / "telegram.local.json"


def test_absent_configuration_disables_alerts_without_output(config, capsys):
    assert credentials(config) is None
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    "settings",
    [
        {"bot_token": "not-a-token", "chat_id": "5"},
        {"bot_token": TOKEN, "chat_id": "  "},
        {"bot_token": TOKEN},
        {"bot_token": TOKEN, "chat_id": []},
    ],
)
def test_invalid_credentials_disable_alerts_and_never_echo_contents(config, capsys, settings):
    write_json(config, settings)
    assert credentials(config) is None
    message = capsys.readouterr().err
    assert "disabled" in message
    assert TOKEN not in message and "not-a-token" not in message


def test_valid_file_and_environment_precedence(config, monkeypatch):
    write_json(config, {"bot_token": TOKEN, "chat_id": 77})
    assert credentials(config) == (TOKEN, "77")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "999:ZZZ_env")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "12")
    assert credentials(config) == ("999:ZZZ_env", "12")


def test_alert_reports_completion_interruption_and_failure(config):
    write_json(config, {"bot_token": TOKEN, "chat_id": "5"})
    sent = []

    def sender(settings, text):
        sent.append(text)
        return True

    with stage_alerts("metamathqa tune (outputs)", path=config, sender=sender):
        pass
    with stage_alerts("metamathqa tune (outputs)", path=config, sender=sender) as stage:
        stage.outcome = "stopped at the allocation boundary"
    with pytest.raises(RuntimeError):
        with stage_alerts("metamathqa tune (outputs)", path=config, sender=sender):
            raise RuntimeError("secret detail")
    outcomes = [text.split(": ", 1)[1] for text in sent]
    assert outcomes[0].startswith("complete after")
    assert outcomes[1].startswith("stopped at the allocation boundary after")
    assert outcomes[2].startswith("failed (RuntimeError) after")
    assert all(text.startswith("metamathqa tune (outputs): ") for text in sent)
    assert not any("secret detail" in text or TOKEN in text for text in sent)


def test_unconfigured_alerts_send_nothing_but_still_raise(config):
    sent = []

    def sender(settings, text):
        sent.append(text)

    with stage_alerts("rank-sensitivity run (ranks)", path=config, sender=sender):
        pass
    with pytest.raises(ValueError):
        with stage_alerts("rank-sensitivity run (ranks)", path=config, sender=sender):
            raise ValueError("boom")
    assert sent == []


def test_delivery_failure_does_not_mask_the_stage_outcome(config, capsys):
    write_json(config, {"bot_token": TOKEN, "chat_id": "5"})

    def sender(settings, text):
        raise OSError("network down")

    # A broken sender must not convert a successful stage into a failure.
    with stage_alerts("metamathqa test (outputs)", path=config, sender=sender):
        pass
    assert "delivery failed" in capsys.readouterr().err
    # Nor may it replace the stage's own exception, which is the one worth seeing.
    with pytest.raises(ValueError, match="real training error"):
        with stage_alerts("metamathqa test (outputs)", path=config, sender=sender):
            raise ValueError("real training error")


def test_stage_message_uses_an_injected_clock():
    times = iter([100.0, 100.0 + 3725])
    stage = Stage("label", lambda: next(times))
    assert stage.message() == "label: complete after 1h02m."


@pytest.mark.parametrize(
    "seconds,expected", [(0, "0s"), (45, "45s"), (90, "1m30s"), (3600, "1h00m"), (7325, "2h02m")]
)
def test_duration_formatting(seconds, expected):
    assert format_duration(seconds) == expected


def test_progress_throttles_then_always_reports_completion():
    now = [0.0]
    lines = []

    class Sink:
        def write(self, text):
            if text.strip():
                lines.append(text.strip())

        def flush(self):
            pass

    progress = Progress("generate A-S-s101", 8, interval=10, stream=Sink(), clock=lambda: now[0])
    for _ in range(3):
        now[0] += 1
        progress.advance(2)
    assert lines == []  # Inside the interval, a long pass stays quiet.
    now[0] += 20
    progress.advance(1)
    assert len(lines) == 1
    assert "7/8 (88%)" in lines[0] and "eta" in lines[0]
    now[0] += 1
    progress.advance(1)
    assert len(lines) == 2
    assert "8/8 (100%)" in lines[1] and "eta" not in lines[1]


def test_progress_ignores_an_empty_pass():
    progress = Progress("generate", 0)
    progress.advance(1)
    assert progress.done == 0


def test_progress_interval_is_configurable(monkeypatch):
    from dora_spectral.common import progress as module

    monkeypatch.setenv("DORA_PROGRESS_SECONDS", "300")
    assert module.default_interval() == 300
    monkeypatch.setenv("DORA_PROGRESS_SECONDS", "nonsense")
    assert module.default_interval() == module.DEFAULT_INTERVAL
