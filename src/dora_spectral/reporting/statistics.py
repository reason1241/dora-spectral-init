"""Paired initialization and attached-versus-detached accuracy comparisons."""

import math

import numpy as np
from scipy.stats import bootstrap, t

from dora_spectral.common.conditions import DEFAULT_CONDITIONS


def contrast_arrays(correct, conditions=DEFAULT_CONDITIONS):
    """Return per-seed, per-question differences for the declared condition order."""
    values = dict(zip(conditions, np.asarray(correct, dtype=float).transpose(1, 0, 2), strict=True))
    gaps = {
        rule: values[f"{rule}-S"] - values[f"{rule}-R"]
        for rule in ("A", "D", "E")
        if {f"{rule}-S", f"{rule}-R"}.issubset(values)
    }
    result = {f"delta_{rule}": gap for rule, gap in gaps.items()}
    if {"A", "D"}.issubset(gaps):
        result["J"] = gaps["D"] - gaps["A"]
    if {"D", "E"}.issubset(gaps):
        result["I"] = gaps["E"] - gaps["D"]
        for initialization in ("S", "R"):
            result[f"attached_minus_detached_{initialization}"] = (
                values[f"E-{initialization}"] - values[f"D-{initialization}"]
            )
    if {"A", "E"}.issubset(gaps):
        # Algebraically I + J, but reported directly so it carries its own interval.
        result["exact_vs_additive"] = gaps["E"] - gaps["A"]
    return result


def interval_interpretation(lower, upper, margin):
    if lower > margin or upper < -margin:
        return "practically meaningful difference"
    if lower > -margin and upper < margin:
        return "practically small in this setting"
    if lower > 0 or upper < 0:
        return "detectable; practical size uncertain"
    return "inconclusive"


def summarize_contrasts(
    correct, margin=2, resamples=10000, seed=722, conditions=DEFAULT_CONDITIONS
):
    """Report paired-seed t intervals and question-conditional percentile intervals.

    correct has shape [seed, condition, question]. Seed intervals condition on test
    questions; question bootstrap intervals condition on the fitted seed models.
    """
    correct = np.asarray(correct)
    if (
        correct.ndim != 3
        or correct.shape[0] < 3
        or correct.shape[1] != len(conditions)
        or not correct.shape[2]
        or len(set(conditions)) != len(conditions)
    ):
        raise ValueError("need at least three complete paired seed blocks and distinct conditions")
    if (
        not np.isin(correct, [0, 1]).all()
        or not math.isfinite(margin)
        or margin <= 0
        or resamples < 100
    ):
        raise ValueError("invalid outcomes, margin, or bootstrap count")
    contrasts = contrast_arrays(correct, conditions)
    if not contrasts:
        return {}
    names = list(contrasts)
    per_question = np.stack([contrasts[name].mean(axis=0) for name in names]) * 100
    intervals = bootstrap(
        (per_question,),
        np.mean,
        axis=-1,
        vectorized=True,
        method="percentile",
        n_resamples=resamples,
        batch=128,
        rng=np.random.default_rng(seed),
    ).confidence_interval
    critical = t.ppf(0.975, correct.shape[0] - 1)
    result = {}
    for index, name in enumerate(names):
        values = contrasts[name].mean(axis=1) * 100
        mean, sd = float(values.mean()), float(values.std(ddof=1))
        half_width = float(critical * sd / math.sqrt(len(values)))
        lower, upper = mean - half_width, mean + half_width
        result[name] = {
            "mean_pp": mean,
            "seed_sd_pp": sd,
            "seed_values_pp": values.tolist(),
            "paired_seed_t_95_pp": [lower, upper],
            "paired_question_bootstrap_95_pp": [
                float(intervals.low[index]),
                float(intervals.high[index]),
            ],
            "interpretation": interval_interpretation(lower, upper, margin),
            "primary": name == "J",
        }
    return result
