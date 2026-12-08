"""Check regenerated MetaMathQA results against the committed reference.

Default mode (CPU, seconds), used by claim1_metamathqa.sh:
  1. re-scores every committed GSM8K test generation (predictions.json) with the
     repository's answer parser and checks it against the saved per-run accuracy;
  2. compares each regenerated analysis table/statistics file with results/metamathqa/analysis:
     byte-identical on the machine that produced it; elsewhere, numbers may differ in their
     last floating-point digits (summation order differs across CPUs and math libraries), so
     numeric values are compared with a relative tolerance of 1e-9 and anything else must match;
  3. prints the headline accuracy table and the J / I contrasts.

--rerun ROOT (after claim1_rerun_pair_gpu.sh): compares freshly trained-and-tested runs
in ROOT/test with the committed runs of the same name.
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from dora_spectral.data.gsm8k_answers import score_answer

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results" / "metamathqa"
TABLES = (
    "condition-results.csv",
    "seed-results.csv",
    "contrasts.csv",
    "lr-search.csv",
    "measurements.csv",
    "convergence.csv",
    "statistics.json",
)


def rescore(root):
    """Return (runs checked, mismatches) after re-scoring each run's test predictions."""
    mismatches, runs = [], 0
    for predictions_path in sorted((root / "test").glob("*/predictions.json")):
        run = predictions_path.parent
        predictions = json.loads(predictions_path.read_text())
        metrics = json.loads((run / "metrics.json").read_text())
        # reference_answer is the parsed GSM8K answer; the scorer reads the "#### x" form.
        correct = [
            score_answer(p["text"], f"#### {p['reference_answer']}", p["truncated"])
            for p in predictions
        ]
        accuracy = 100 * sum(correct) / len(correct)
        saved_flags = [p["correct"] for p in predictions]
        if correct != saved_flags or abs(accuracy - metrics["accuracy"]) > 1e-9:
            mismatches.append(f"{run.name}: rescored {accuracy:.4f} vs saved {metrics['accuracy']}")
        runs += 1
    return runs, mismatches


TOLERANCE = 1e-9  # relative; far below any reported digit


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def compare_values(new, old, where, worst):
    """Return a description of the first real difference, or None; track the largest rounding."""
    if isinstance(new, dict) and isinstance(old, dict):
        if new.keys() != old.keys():
            return f"{where}: different keys"
        for key in new:
            problem = compare_values(new[key], old[key], f"{where}.{key}", worst)
            if problem:
                return problem
        return None
    if isinstance(new, list) and isinstance(old, list):
        if len(new) != len(old):
            return f"{where}: different lengths"
        for index, (a, b) in enumerate(zip(new, old, strict=True)):
            problem = compare_values(a, b, f"{where}[{index}]", worst)
            if problem:
                return problem
        return None
    if new == old:
        return None
    a, b = number(new), number(old)
    if a is None or b is None or isinstance(new, bool) or isinstance(old, bool):
        return f"{where}: {new!r} vs {old!r}"
    if not math.isclose(a, b, rel_tol=TOLERANCE, abs_tol=1e-12):
        return f"{where}: {a!r} vs {b!r}"
    worst[0] = max(worst[0], abs(a - b) / max(abs(a), abs(b)))
    return None


def load_table(path):
    if path.suffix == ".json":
        return json.loads(path.read_text())
    with open(path, newline="") as file:
        return list(csv.reader(file))


def compare_tables(regenerated, reference):
    """Return (real differences, files equal only up to floating-point rounding)."""
    differences, rounding = [], []
    for name in TABLES:
        new, old = regenerated / name, reference / name
        if not new.exists():
            differences.append(f"missing regenerated {name}")
        elif new.read_bytes() != old.read_bytes():
            worst = [0.0]
            problem = compare_values(load_table(new), load_table(old), name, worst)
            if problem:
                differences.append(problem)
            else:
                rounding.append(f"{name} (largest relative difference {worst[0]:.1e})")
    figures = sorted(p.name for p in (regenerated / "figures").glob("*.png"))
    expected = sorted(p.name for p in (reference / "figures").glob("*.png"))
    if figures != expected:
        differences.append(f"figure set differs: {figures} vs {expected}")
    return differences, rounding


def headline(analysis):
    print("\nGSM8K test accuracy, mean of 6 paired seeds (report figure 00-condition-accuracy)")
    print(f"{'condition':>9} {'accuracy %':>10} {'seed SD':>8} {'answer NLL':>10} {'locked LR':>9}")
    with open(analysis / "condition-results.csv") as file:
        for row in csv.DictReader(file):
            print(
                f"{row['condition']:>9} {float(row['accuracy_mean']):10.2f} "
                f"{float(row['accuracy_seed_sd']):8.2f} {float(row['answer_nll_mean']):10.4f} "
                f"{float(row['learning_rate']):9.0e}"
            )
    print("\nSpectral-minus-random contrasts, pp (J: report figure 01, I: figure 02)")
    print(f"{'contrast':>26} {'mean':>7} {'95% CI (paired-seed t)':>24}")
    with open(analysis / "contrasts.csv") as file:
        for row in csv.DictReader(file):
            tag = "  <- primary" if row["primary"] == "True" else ""
            interval = f"[{float(row['lower_95_pp']):+.2f}, {float(row['upper_95_pp']):+.2f}]"
            print(f"{row['contrast']:>26} {float(row['mean_pp']):+7.2f} {interval:>24}{tag}")


def correct_flags(run):
    return [p["correct"] for p in json.loads((run / "predictions.json").read_text())]


def compare_rerun(root):
    rows = []
    for metrics_path in sorted((root / "test").glob("*/metrics.json")):
        name = metrics_path.parent.name
        reference = RESULTS / "test" / name
        if name == "BASE" or not (reference / "metrics.json").exists():
            continue
        new = json.loads(metrics_path.read_text())
        old = json.loads((reference / "metrics.json").read_text())
        new_flags = correct_flags(metrics_path.parent)
        old_flags = correct_flags(reference)
        same = sum(a == b for a, b in zip(new_flags, old_flags, strict=True))
        agreement = 100 * same / len(old_flags)
        rows.append((name, new["accuracy"], old["accuracy"], agreement))
    if not rows:
        sys.exit(f"no completed test runs under {root / 'test'}")
    print(f"{'run':>10} {'rerun %':>8} {'paper %':>8} {'diff pp':>8} {'same verdicts':>14}")
    for name, new, old, agreement in rows:
        print(f"{name:>10} {new:8.2f} {old:8.2f} {new - old:+8.2f} {agreement:13.1f}%")
    print(
        "\nGPU training is not bit-deterministic, so expect differences comparable to the"
        "\nper-condition seed SD (~0.4-0.7 pp), not exact equality."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("regenerated", type=Path, nargs="?", help="regenerated analysis directory")
    parser.add_argument("--rerun", type=Path, help="experiment root from claim1_rerun_pair_gpu.sh")
    args = parser.parse_args()
    if args.rerun:
        compare_rerun(args.rerun)
        return
    if args.regenerated is None:
        parser.error("pass the regenerated analysis directory, or --rerun ROOT")
    runs, mismatches = rescore(RESULTS)
    print(f"Re-scored test generations for {runs} runs: {len(mismatches)} mismatches")
    differences, rounding = compare_tables(args.regenerated, RESULTS / "analysis")
    print(f"Compared {len(TABLES)} analysis files: {len(differences)} differences")
    for note in rounding:
        print(f"  identical up to floating-point rounding: {note}")
    for problem in mismatches + differences:
        print(f"  MISMATCH {problem}")
    headline(args.regenerated)
    if mismatches or differences:
        sys.exit(1)
    exact = "" if rounding else " (byte for byte)"
    print(f"\nOK: regenerated tables and statistics are identical to the committed results{exact}.")


if __name__ == "__main__":
    main()
