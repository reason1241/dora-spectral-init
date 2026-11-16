import pytest

from dora_spectral.common.conditions import DEFAULT_CONDITIONS, condition_settings
from dora_spectral.common.schedules import resolve_steps, tracking_settings


def test_step_markers_are_sorted_and_deduplicated():
    assert resolve_steps(["final", 25, 0, "epochs", 25], 609, 203) == [0, 25, 203, 406, 609]


def test_tracking_schedules_keep_fixed_subsets_and_epoch_endpoints():
    schedule = tracking_settings(
        {
            "tracking": {
                "loss": {"steps": [0, 10, 25, 50, 100, "epochs", "final"], "examples": 500},
            }
        },
        609,
        203,
    )
    assert schedule["loss"] == {"steps": [0, 10, 25, 50, 100, 203, 406, 609], "examples": 500}
    assert schedule["accuracy"] == {"steps": [], "examples": 128}
    assert tracking_settings({}, 6, 2, available=10) == {
        "accuracy": {"steps": [], "examples": 10},
        "loss": {"steps": [], "examples": 10},
    }


@pytest.mark.parametrize(
    "tracking,match",
    [
        ({"loss": {"steps": [610]}}, "measurement step"),
        ({"accuracy": {"steps": [0], "examples": 501}}, "examples"),
    ],
)
def test_invalid_tracking_schedules(tracking, match):
    with pytest.raises(ValueError, match=match):
        tracking_settings({"tracking": tracking}, 609, 203)


def test_default_condition_scope():
    assert condition_settings({}) == list(DEFAULT_CONDITIONS)


@pytest.mark.parametrize("conditions", [[], "A-S", ["A-S", "A-S"], ["unknown"], [None]])
def test_invalid_condition_lists(conditions):
    with pytest.raises(ValueError, match="conditions"):
        condition_settings({"conditions": conditions})
