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
    with pytest.raises(ValueError, match="three complete"):
        summarize_contrasts(correct[:2], resamples=100)


def test_reduced_contrasts_match_full_and_respect_condition_order():
    pytest.importorskip("scipy")
    import numpy as np

    correct = np.random.default_rng(10).integers(0, 2, (3, 8, 10))
    full = summarize_contrasts(correct, resamples=100)
    reduced = summarize_contrasts(correct[:, :4], conditions=DEFAULT_CONDITIONS[:4], resamples=100)
    assert reduced == {name: full[name] for name in ("delta_A", "delta_D", "J")}
    order = [3, 1, 0, 2]
    reordered = summarize_contrasts(
        correct[:, order],
        conditions=[DEFAULT_CONDITIONS[i] for i in order],
        resamples=100,
    )
    assert reordered == reduced
    assert summarize_contrasts(correct[:, 6:], conditions=["L0", "D0"], resamples=100) == {}


def test_direct_attached_minus_detached_and_scipy_percentile():
    import numpy as np
    from scipy.stats import bootstrap

    from dora_spectral.reporting.statistics import contrast_arrays

    correct = np.random.default_rng(5).integers(0, 2, (3, 8, 20))
    contrasts = contrast_arrays(correct, DEFAULT_CONDITIONS)
    np.testing.assert_array_equal(
        contrasts["attached_minus_detached_S"], correct[:, 4] - correct[:, 2]
    )
    np.testing.assert_array_equal(
        contrasts["attached_minus_detached_R"], correct[:, 5] - correct[:, 3]
    )
    result = summarize_contrasts(correct, resamples=200)
    values = np.stack([v.mean(axis=0) for v in contrasts.values()]) * 100
    expected = bootstrap(
        (values,),
        np.mean,
        axis=-1,
        vectorized=True,
        method="percentile",
        n_resamples=200,
        batch=128,
        rng=np.random.default_rng(722),
    ).confidence_interval
    for index, name in enumerate(contrasts):
        np.testing.assert_allclose(
            result[name]["paired_question_bootstrap_95_pp"],
            [expected.low[index], expected.high[index]],
        )


def test_all_declared_contrasts_known_values_and_zero_seed_variance():
    import numpy as np

    counts = [3, 1, 2, 1, 4, 0, 2, 2]
    correct = np.tile([[int(i < count) for i in range(4)] for count in counts], (3, 1, 1))
    expected = {
        "delta_A": 50,
        "delta_D": 25,
        "delta_E": 100,
        "J": -25,
        "I": 75,
        "attached_minus_detached_S": 50,
        "attached_minus_detached_R": -25,
        "exact_vs_additive": 50,
    }
    result = summarize_contrasts(correct, resamples=100)
    assert {name: record["mean_pp"] for name, record in result.items()} == expected
    assert all(row["paired_seed_t_95_pp"] == [row["mean_pp"]] * 2 for row in result.values())
    order = [7, 2, 5, 1, 0, 6, 4, 3]
    assert (
        summarize_contrasts(
            correct[:, order], conditions=[DEFAULT_CONDITIONS[i] for i in order], resamples=100
        )
        == result
    )


def test_exact_vs_additive_has_its_own_interval_not_the_sum_of_I_and_J():
    """The mean is I + J, but the interval must be estimated from the paired values."""
    pytest.importorskip("scipy")
    import numpy as np

    from dora_spectral.reporting.statistics import contrast_arrays

    correct = np.random.default_rng(11).integers(0, 2, (4, 8, 25))
    contrasts = contrast_arrays(correct, DEFAULT_CONDITIONS)
    gap_e = correct[:, 4] - correct[:, 5]
    gap_a = correct[:, 0] - correct[:, 1]
    np.testing.assert_array_equal(contrasts["exact_vs_additive"], gap_e - gap_a)
    result = summarize_contrasts(correct, resamples=200)
    record = result["exact_vs_additive"]
    assert abs(record["mean_pp"] - (result["I"]["mean_pp"] + result["J"]["mean_pp"])) < 1e-9
    # Adding the interval bounds of I and J would overstate the width.
    added = [
        result["I"]["paired_seed_t_95_pp"][index] + result["J"]["paired_seed_t_95_pp"][index]
        for index in (0, 1)
    ]
    width = record["paired_seed_t_95_pp"][1] - record["paired_seed_t_95_pp"][0]
    assert 0 < width < added[1] - added[0]
    assert not record["primary"]
