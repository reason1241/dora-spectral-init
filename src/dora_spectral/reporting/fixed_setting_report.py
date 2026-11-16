"""Reports for completed fixed-setting comparisons."""

from pathlib import Path

from dora_spectral.common.io import read_json, write_csv, write_json
from dora_spectral.common.provenance import record_provenance
from dora_spectral.reporting.comparisons import comparison_report


def analyze_fixed(directory, settings, resamples):
    """Write paired statistics, seed results, and development-loss curves."""
    from dora_spectral.reporting.curves import learning_curve_rows, plot_learning_curves
    from dora_spectral.reporting.results import finished, load_test_results
    from dora_spectral.reporting.statistics import summarize_contrasts
    from dora_spectral.tasks.gsm8k_answers import parse_answer

    test_names = ["BASE"] + [
        f"{condition}-s{seed}"
        for seed in settings["confirmation_seeds"]
        for condition in settings["conditions"]
    ]
    if not all(finished(directory / "test" / name) for name in test_names):
        raise ValueError("all paired test runs must finish before analysis")
    selected = {
        "winners": {
            condition: {
                "learning_rate": settings["config"]["learning_rate"],
                "gamma": settings["config"]["gamma"],
            }
            for condition in settings["conditions"]
        }
    }
    correct, table, _ = load_test_results(
        directory,
        settings,
        selected,
        settings["conditions"],
        parse_answer=parse_answer,
        expected_ids=range(1319),
        identity_path=directory / "settings.json",
    )
    output = directory / "analysis"
    write_json(
        output / "statistics.json",
        {
            "datasets": settings.get("datasets", {}),
            "contrasts": summarize_contrasts(
                correct, conditions=settings["conditions"], resamples=resamples, two_way=True
            ),
            "conditions": list(settings["conditions"]),
            "rank": settings["config"]["rank"],
            "practical_margin_pp": 2,
            "bootstrap_seed": 722,
            "bootstrap_resamples": resamples,
            "confirmation_seeds": list(settings["confirmation_seeds"]),
            "test_count": 1319,
            "base_reference": read_json(directory / "test/BASE/metrics.json"),
        },
    )
    write_csv(output / "seed-results.csv", table)
    curves = learning_curve_rows(directory, settings, selected)
    write_csv(output / "learning-curves.csv", curves)
    (output / "figures").mkdir(exist_ok=True)
    plot_learning_curves(
        curves,
        output / "figures",
        f"fixed γ={settings['gamma']:g}, LR={settings['learning_rate']:g}",
    )
    comparison_report(
        directory,
        output,
        settings["conditions"],
        table,
        read_json(output / "statistics.json")["contrasts"],
        2,
    )
    record_provenance(output, Path(__file__), overwrite=True)
