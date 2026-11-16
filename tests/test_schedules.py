import pytest

from dora_spectral.common.schedules import resolve_steps


def test_step_markers_are_sorted_and_deduplicated():
    assert resolve_steps(["final", 25, 0, "epochs", 25], 609, 203) == [0, 25, 203, 406, 609]


@pytest.mark.parametrize("value", [610, -1, "unknown"])
def test_out_of_range_or_unknown_steps(value):
    with pytest.raises(ValueError, match="invalid measurement step"):
        resolve_steps([value], 609, 203)
