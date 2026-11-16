"""Calculate paired accuracy contrasts and confidence intervals.

Outcomes have shape [seed, condition, question]; differences are reported in
percentage points. Seeds and questions must already be paired by the caller.
"""

import math

import numpy as np

from dora_spectral.common.conditions import DEFAULT_CONDITIONS, condition_settings


def contrast_arrays(correct, conditions=DEFAULT_CONDITIONS):
    values = {condition: correct[:, index, :] for index, condition in enumerate(conditions)}
    gaps = {
        rule: values[f"{rule}-S"] - values[f"{rule}-R"]
        for rule in ("A", "D", "E")
        if {f"{rule}-S", f"{rule}-R"}.issubset(values)
    }
    result = {f"delta_{rule}": gaps[rule] for rule in ("A", "D") if rule in gaps}
    if {"A", "D"}.issubset(gaps):
        result["J"] = gaps["D"] - gaps["A"]
    if "E" in gaps:
        result["delta_E"] = gaps["E"]
        if "D" in gaps:
            result["I"] = gaps["E"] - gaps["D"]
        if "A" in gaps:
            result["exact_vs_additive"] = gaps["E"] - gaps["A"]
    return result


def interval_interpretation(lower, upper, margin):
    if lower > margin or upper < -margin:
        return "practically meaningful interaction"
    if lower > -margin and upper < margin:
        return "practically small in this setting"
    if lower > 0 or upper < 0:
        return "detectable; practical size uncertain"
    return "inconclusive"


def summarize_contrasts(
    correct, margin=2, resamples=10000, seed=722, two_way=False, conditions=DEFAULT_CONDITIONS
):
    from scipy.stats import t

    conditions = condition_settings({"conditions": list(conditions)})
    if (
        correct.ndim != 3
        or correct.shape[0] < 3
        or correct.shape[1] != len(conditions)
        or correct.shape[2] == 0
    ):
        raise ValueError(
            "need at least three complete paired seed blocks and the configured conditions"
        )
    if (
        not np.isin(correct, [0, 1]).all()
        or not math.isfinite(margin)
        or margin <= 0
        or resamples < 100
    ):
        raise ValueError("invalid outcomes, margin, or bootstrap count")
    contrasts = contrast_arrays(correct.astype(np.float64), conditions)
    if not contrasts:
        return {}
    rng = np.random.default_rng(seed)
    seed_rng = np.random.default_rng(seed + 1)
    names = list(contrasts)
    per_question = np.stack([contrasts[name].mean(axis=0) for name in names])
    item_samples = np.empty((len(names), resamples))
    two_samples = np.empty_like(item_samples) if two_way else None
    for start in range(0, resamples, 128):
        stop = min(resamples, start + 128)
        questions = rng.integers(0, correct.shape[2], size=(stop - start, correct.shape[2]))
        item_samples[:, start:stop] = per_question[:, questions].mean(axis=-1) * 100
        if two_way:
            for offset, question_ids in enumerate(questions):
                seeds = seed_rng.integers(0, correct.shape[0], size=correct.shape[0])
                for index, name in enumerate(names):
                    two_samples[index, start + offset] = (
                        contrasts[name][seeds][:, question_ids].mean() * 100
                    )
    result = {}
    critical = float(t.ppf(0.975, correct.shape[0] - 1))
    for index, name in enumerate(names):
        seed_values = contrasts[name].mean(axis=1) * 100
        mean, sd = float(seed_values.mean()), float(seed_values.std(ddof=1))
        half_width = critical * sd / math.sqrt(len(seed_values))
        lower, upper = mean - half_width, mean + half_width
        result[name] = {
            "mean_pp": mean,
            "seed_sd_pp": sd,
            "seed_values_pp": seed_values.tolist(),
            "paired_seed_t_95_pp": [lower, upper],
            "paired_question_bootstrap_95_pp": np.quantile(
                item_samples[index], [0.025, 0.975]
            ).tolist(),
            "interpretation": interval_interpretation(lower, upper, margin),
            "primary": name == "J",
        }
        if two_way:
            result[name]["two_way_bootstrap_95_pp"] = np.quantile(
                two_samples[index], [0.025, 0.975]
            ).tolist()
    return result


