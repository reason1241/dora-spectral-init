"""Configuration and search validation for fixed-rank studies."""

import math

from dora_spectral.common.conditions import DEFAULT_CONDITIONS as DEFAULT_CONDITIONS
from dora_spectral.common.conditions import condition_settings
from dora_spectral.common.schedules import resolve_steps, tracking_settings


def study_mode(config):
    mode = config.get("study_mode", "search")
    if mode not in ("search", "fixed"):
        raise ValueError("study_mode must be 'search' or 'fixed'")
    if mode == "fixed":
        settings = search_settings(config)
        for condition in condition_settings(config):
            controlled = condition not in ("L0", "D0")
            rates = settings["learning_rates" if controlled else "baseline_learning_rates"]
            if len(rates) != 1 or (controlled and len(settings["gammas"]) != 1):
                raise ValueError("fixed study_mode requires one LR and gamma per active condition")
    return mode


def search_settings(config):
    """Keep the original grid when reading an older configuration."""
    baseline = [2e-6 * 1000 ** (i / 11) for i in range(12)]
    baseline[0], baseline[-1] = 2e-6, 2e-3
    defaults = {
        "gammas": [0.1, 0.3, 1.0],
        "learning_rates": [2e-5, 1e-4, 5e-4, 2e-3],
        "baseline_learning_rates": baseline,
    }
    supplied = config.get("search", {})
    if not isinstance(supplied, dict) or set(supplied) - defaults.keys():
        raise ValueError("search accepts gammas, learning_rates, and baseline_learning_rates")
    result = {}
    for name, default in defaults.items():
        values = supplied.get(name, default)
        if not isinstance(values, list) or not values:
            raise ValueError(f"search.{name} must be a nonempty list")
        try:
            converted = [float(value) for value in values]
        except (TypeError, ValueError):
            raise ValueError(f"search.{name} must contain positive numbers") from None
        if (
            any(isinstance(v, bool) for v in values)
            or any(not math.isfinite(v) or v <= 0 for v in converted)
            or len(set(converted)) != len(converted)
        ):
            raise ValueError(f"search.{name} must contain distinct finite positive numbers")
        result[name] = converted
    return result


def validate_config(config, horizon=None, epoch_steps=None, available=500):
    if type(config.get("rank")) is not int or config["rank"] <= 0:
        raise ValueError("rank must be a positive integer")
    search_settings(config)
    condition_settings(config)
    study_mode(config)
    if horizon is not None:
        tracking_settings(config, horizon, epoch_steps, available)
        if config.get("diagnostics"):
            resolve_steps(config.get("diagnostic_steps", [0, 1, 10, 50, 100]), horizon, epoch_steps)
