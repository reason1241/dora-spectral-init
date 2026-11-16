from pathlib import Path

import pytest
import yaml

from dora_spectral.common.schedules import resolve_steps, tracking_settings
from dora_spectral.workflows import study
from dora_spectral.workflows.config import (
    DEFAULT_CONDITIONS,
    condition_settings,
    search_settings,
    study_mode,
    validate_config,
)


def test_original_recipe_keeps_the_original_grid():
    config = yaml.safe_load(Path("configs/experiment.yaml").read_text())
    assert search_settings(config) == search_settings({})
    assert config["tracking"] == {}
    assert condition_settings(config) == list(DEFAULT_CONDITIONS)
    assert study_mode(config) == "search"
    assert resolve_steps([0, 25, "epochs", "final"], 609, 203) == [0, 25, 203, 406, 609]


@pytest.mark.parametrize("rank", [0, -1, 1.5, True])
def test_invalid_ranks(rank):
    with pytest.raises(ValueError, match="rank"):
        validate_config({"rank": rank})


@pytest.mark.parametrize("values", [[], [0], [float("nan")], [True], [1, "1"], ["bad"]])
def test_invalid_search_values(values):
    with pytest.raises(ValueError, match="search.gammas"):
        search_settings({"search": {"gammas": values}})


def test_fixed_values_and_bad_schedule():
    config = yaml.safe_load(Path("configs/fixed_gamma.yaml").read_text())
    config["rank"] = 8
    validate_config(config, 609, 203)
    assert search_settings(config)["gammas"] == [1.0]
    assert search_settings({"search": {"learning_rates": ["2e-5"]}})["learning_rates"] == [2e-5]
    config["tracking"]["accuracy"]["steps"] = [610]
    with pytest.raises(ValueError, match="measurement step"):
        validate_config(config, 609, 203)
    config["tracking"]["accuracy"] = {"steps": [0], "examples": 501}
    with pytest.raises(ValueError, match="examples"):
        validate_config(config, 609, 203)


def test_rank_sensitivity_recipe_fixes_both_grids_and_tracks_early_development_loss():
    config = yaml.safe_load(Path("configs/rank_sensitivity.yaml").read_text())
    validate_config(config, 609, 203)
    settings = search_settings(config)
    jobs = study.search_jobs({"config": config, "epoch_steps": 203, "tuning_seed": 10, **settings})
    assert jobs == []  # Fixed settings do not need tuning-seed training.
    assert condition_settings(config) == ["A-S", "A-R", "D-S", "D-R"]
    assert study_mode(config) == "fixed"
    assert settings["learning_rates"] == [0.0001]
    assert settings["gammas"] == [1.0]
    schedule = tracking_settings(config, 609, 203)
    assert schedule["loss"] == {"steps": [0, 10, 25, 50, 100, 203, 406, 609], "examples": 500}
    assert schedule["accuracy"]["steps"] == []


@pytest.mark.parametrize("conditions", [[], "A-S", ["A-S", "A-S"], ["unknown"], [None]])
def test_invalid_condition_lists(conditions):
    with pytest.raises(ValueError, match="conditions"):
        validate_config({"rank": 8, "conditions": conditions})


@pytest.mark.parametrize(
    "settings",
    [
        {"study_mode": "unknown"},
        {"study_mode": "fixed"},  # Default grids contain multiple settings.
        {
            "study_mode": "fixed",
            "conditions": ["L0"],
            "search": {"baseline_learning_rates": [0.0001, 0.0002]},
        },
    ],
)
def test_invalid_study_modes_and_ambiguous_fixed_settings(settings):
    with pytest.raises(ValueError, match="study_mode"):
        validate_config({"rank": 8, **settings})
