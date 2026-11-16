import pytest

from dora_spectral.common.conditions import DEFAULT_CONDITIONS
from dora_spectral.reporting.statistics import summarize_contrasts


def test_seed_intervals_use_seed_blocks_and_bootstrap_is_paired():
    pytest.importorskip("scipy")
    import numpy as np

    correct = np.zeros((3, 8, 4))
    correct[:, 2, :] = [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0]]
    result = summarize_contrasts(correct, resamples=200)
    assert result["J"]["seed_values_pp"] == [25, 50, 75]
    assert abs(result["J"]["paired_seed_t_95_pp"][1] - (50 + 4.3026527297 * 25 / np.sqrt(3))) < 1e-6
    repeated = summarize_contrasts(correct, resamples=200)
    assert result == repeated
    with_two_way = summarize_contrasts(correct, resamples=200, two_way=True)
    assert (
        result["J"]["paired_question_bootstrap_95_pp"]
        == with_two_way["J"]["paired_question_bootstrap_95_pp"]
    )
    with pytest.raises(ValueError, match="three complete"):
        summarize_contrasts(correct[:2], resamples=100)



def test_reduced_contrasts_match_full_and_respect_condition_order():
    pytest.importorskip("scipy")
    import numpy as np

    correct = np.random.default_rng(10).integers(0, 2, (3, 8, 10))
    full = summarize_contrasts(correct, resamples=100, two_way=True)
    reduced = summarize_contrasts(
        correct[:, :4], conditions=DEFAULT_CONDITIONS[:4], resamples=100, two_way=True
    )
    assert reduced == {name: full[name] for name in ("delta_A", "delta_D", "J")}
    order = [3, 1, 0, 2]
    reordered = summarize_contrasts(
        correct[:, order],
        conditions=[DEFAULT_CONDITIONS[i] for i in order],
        resamples=100,
        two_way=True,
    )
    assert reordered == reduced
    assert summarize_contrasts(correct[:, 6:], conditions=["L0", "D0"], resamples=100) == {}

