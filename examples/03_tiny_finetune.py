"""Example 3: all eight conditions end to end on a tiny model (CPU, ~1 min).

For each condition (A-S, A-R, D-S, D-R, E-S, E-R, L0, D0) this:
  1. attaches q/v adapters with `dora_spectral.adapters.model.attach`;
  2. checks the adapted model starts with exactly the pretrained model's predictions;
  3. trains with the same stock Hugging Face Trainer wrapper used in the paper
     (`dora_spectral.training.train`) on a toy task: answer any prompt with a fixed reply;
  4. reports the loss before/after and where the compact PEFT checkpoint was saved.

Run:  .venv/bin/python examples/03_tiny_finetune.py [--steps 30] [--output outputs/examples]
"""

import argparse
import contextlib
import io
import json
import random
import shutil
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _tiny import tiny_model, tiny_tokenizer  # noqa: E402

from dora_spectral.adapters.model import CONDITIONS, attach  # noqa: E402
from dora_spectral.training import Budget, train  # noqa: E402


def toy_rows(count=48, seed=0):
    """Prompt = 4 random tokens, answer = the fixed reply 5 6 7 8 <eos>; loss only on the answer."""
    rng = random.Random(seed)
    reply = [5, 6, 7, 8, 1]
    rows = []
    for _ in range(count):
        prompt = [rng.randrange(9, 32) for _ in range(4)]
        rows.append({"input_ids": prompt + reply, "labels": [-100] * 4 + reply})
    return rows


def mean_loss(model, rows):
    model.eval()
    with torch.no_grad():
        ids = torch.tensor([r["input_ids"] for r in rows])
        labels = torch.tensor([r["labels"] for r in rows])
        return model(ids, labels=labels).loss.item()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--output", type=Path, default=Path("outputs/examples/tiny-finetune"))
    args = parser.parse_args()
    shutil.rmtree(args.output, ignore_errors=True)  # make reruns idempotent
    rows, probe = toy_rows(), torch.tensor([[12, 20, 9, 31, 5, 6, 7, 8]])
    config = {
        "learning_rate": 1e-1,
        "batch_size": 8,
        "microbatch_size": 4,
        "epochs": 10,  # 48 rows / batch 8 = 6 updates per epoch -> 60-step horizon
        "warmup_fraction": 0.03,
    }
    print(f"{'condition':>9} {'rule':>9} {'init':>9} {'start==base':>11} "
          f"{'loss before':>11} {'loss after':>10} {'seconds':>8}")
    for condition, (rule, initialization) in CONDITIONS.items():
        base = tiny_model()
        reference = base.eval()(probe).logits.detach()
        model, audit = attach(base, condition, rank=4, gamma=1.0, seed=101)
        same = torch.allclose(model.eval()(probe).logits, reference, atol=1e-5)
        assert same, f"{condition}: adapted model must start at the pretrained model"
        before = mean_loss(model, rows)
        directory = args.output / condition
        start = time.time()
        with contextlib.redirect_stdout(io.StringIO()):  # Trainer prints one line per step
            summary = train(
                model, rows, config, seed=101, steps=args.steps, directory=directory,
                budget=Budget(3600), metadata={"condition": condition, "audit": audit},
                device="cpu", tokenizer=tiny_tokenizer(),
            )
        after = mean_loss(model, rows)
        assert summary["completed_steps"] == args.steps and after < before
        print(f"{condition:>9} {rule:>9} {initialization:>9} {str(same):>11} "
              f"{before:11.4f} {after:10.4f} {time.time() - start:8.1f}")
    checkpoint = sorted((args.output / "A-S").glob("checkpoint-*"))[-1]
    print(f"\nCompact PEFT checkpoint, e.g.: {checkpoint}")
    print("  " + ", ".join(sorted(p.name for p in checkpoint.iterdir())))
    state = json.loads((args.output / "A-S" / "trainer_state.json").read_text())
    print(f"Trainer history: {len(state['log_history'])} log entries in trainer_state.json")
    print("\nOK: all eight conditions start at the base model and learn.")


if __name__ == "__main__":
    main()
