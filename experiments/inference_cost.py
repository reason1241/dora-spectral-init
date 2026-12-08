"""Measure PyTorch inference latency: base model, unmerged adapter and merged adapter.

Pass a trained Trainer checkpoint, or --untrained CONDITION to benchmark a freshly attached
rank-16 adapter with the paper's settings. Latency depends on the adapter's shapes and
forward rule, not its trained values, so --untrained reproduces the timing claim without
a 9,375-step checkpoint. The prefill logit check is only meaningful for trained adapters.
"""

import argparse
import time
from pathlib import Path
from statistics import median

import numpy as np
import torch

from dora_spectral.adapters.model import attach
from dora_spectral.common.io import read_json, write_json
from dora_spectral.models import load_components, require_gpu
from dora_spectral.notifications import stage_alerts
from dora_spectral.training import load_checkpoint


def measure(operation, *, warmups, repeats, device):
    for _ in range(warmups):
        operation()
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        operation()
        if device == "cuda":
            torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000)

    return {
        "median_ms": median(samples),
        "p95_ms": float(np.percentile(samples, 95)),
        "peak_allocated_mib": (
            torch.cuda.max_memory_allocated() / 1024**2 if device == "cuda" else None
        ),
        "samples_ms": samples,
    }


@torch.inference_mode()
def measure_model(model, inputs, pad_token_id, *, new_tokens, warmups, repeats, device):
    model.eval()

    def prefill():
        return model(**inputs, use_cache=True, logits_to_keep=1).logits

    def generate():
        return model.generate(
            **inputs,
            do_sample=False,
            use_cache=True,
            min_new_tokens=new_tokens,
            max_new_tokens=new_tokens,
            pad_token_id=pad_token_id,
        )

    timing = dict(warmups=warmups, repeats=repeats, device=device)
    prefill_metrics = measure(prefill, **timing)
    generation_metrics = measure(generate, **timing)
    generation_metrics["tokens_per_second"] = (
        1000 * inputs["input_ids"].shape[0] * new_tokens / generation_metrics["median_ms"]
    )
    return {"prefill": prefill_metrics, "generation": generation_metrics}, prefill().float().cpu()


def untrained_metadata(condition, seed):
    """Paper settings for one condition, as a trained run's run.json would record them."""
    from dora_spectral.runs import RunSpec
    from experiments.metamathqa import GAMMA, RANK, SETTINGS

    spec = RunSpec(RANK, seed, condition, learning_rate=0.0, gamma=GAMMA)
    return {"condition": condition, "seed": seed, "config": SETTINGS.config(spec)}


def benchmark(
    checkpoint,
    *,
    batch_size,
    prompt_tokens,
    new_tokens,
    warmups,
    repeats,
    device,
    untrained=None,
    seed=606,
):
    if untrained:
        metadata, step = untrained_metadata(untrained, seed), 0
    else:
        metadata = read_json(checkpoint.parent / "run.json")
        if metadata["backend"] != "peft-controlled-v2":
            raise ValueError("expected a peft-controlled-v2 checkpoint")
        step = int(checkpoint.name.removeprefix("checkpoint-"))
    config = metadata["config"]
    model, tokenizer = load_components(dict(config, gradient_checkpointing=False), device)
    input_ids = torch.randint(
        tokenizer.vocab_size,
        (batch_size, prompt_tokens),
        generator=torch.Generator().manual_seed(0),
    ).to(device)
    inputs = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
    timing = dict(new_tokens=new_tokens, warmups=warmups, repeats=repeats, device=device)
    base, _ = measure_model(model, inputs, tokenizer.pad_token_id, **timing)

    cache = (
        checkpoint.parents[2] / "data/svd" / config["model_revision"] / str(config["rank"])
        if checkpoint
        else None
    )
    model, _ = attach(
        model,
        metadata["condition"],
        config["rank"],
        config["gamma"],
        metadata["seed"],
        cache if cache and cache.is_dir() else None,
    )
    if checkpoint:
        load_checkpoint(checkpoint, model, expected_metadata=metadata, expected_steps=step)
    unmerged, unmerged_logits = measure_model(model, inputs, tokenizer.pad_token_id, **timing)
    with torch.no_grad():
        model = model.merge_and_unload(safe_merge=True)
    merged, merged_logits = measure_model(model, inputs, tokenizer.pad_token_id, **timing)
    if not (unmerged_logits.isfinite().all() and merged_logits.isfinite().all()):
        raise ValueError("nonfinite prefill logits in the adapter comparison")

    return {
        "checkpoint": str(checkpoint) if checkpoint else "untrained",
        "step": step,
        "condition": metadata["condition"],
        "seed": metadata["seed"],
        "rank": config["rank"],
        "model": config["model"],
        "model_revision": config["model_revision"],
        "attention_backend": config["attention_backend"],
        "dtype": str(next(model.parameters()).dtype),
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "torch_version": torch.__version__,
        "workload": dict(batch_size=batch_size, prompt_tokens=prompt_tokens, **timing),
        "prefill_logit_check": {
            "max_abs_difference": (merged_logits - unmerged_logits).abs().max().item(),
            "top_token_agreement": (
                (merged_logits.argmax(-1) == unmerged_logits.argmax(-1)).float().mean().item()
            ),
        },
        "base": base,
        "unmerged": unmerged,
        "merged": merged,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint", type=Path, nargs="?", help="path to a Trainer checkpoint-STEP"
    )
    parser.add_argument(
        "--untrained",
        choices=("A-S", "A-R", "D-S", "D-R", "E-S", "E-R", "L0", "D0"),
        help="benchmark a freshly attached adapter for this condition instead of a checkpoint",
    )
    parser.add_argument("--seed", type=int, default=606, help="adapter seed with --untrained")
    parser.add_argument("--output", type=Path, required=True, help="path for the JSON result")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--prompt-tokens", type=int, default=256)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args(argv)
    if min(args.batch_size, args.prompt_tokens, args.new_tokens, args.warmups, args.repeats) < 1:
        parser.error("batch size, token counts, warmups, and repeats must be positive")
    if (args.checkpoint is None) == (args.untrained is None):
        parser.error("pass exactly one of CHECKPOINT or --untrained CONDITION")
    checkpoint = args.checkpoint.resolve() if args.checkpoint else None
    if checkpoint:
        label = f"{checkpoint.parent.name} {checkpoint.name}"
    else:
        label = f"untrained {args.untrained}"
    with stage_alerts(f"inference {label} ({args.output})"):
        require_gpu()
        result = benchmark(
            checkpoint,
            untrained=args.untrained,
            seed=args.seed,
            batch_size=args.batch_size,
            prompt_tokens=args.prompt_tokens,
            new_tokens=args.new_tokens,
            warmups=args.warmups,
            repeats=args.repeats,
            device="cuda",
        )
        write_json(args.output, result)
    for mode in ("base", "unmerged", "merged"):
        prefill = result[mode]["prefill"]["median_ms"]
        generation = result[mode]["generation"]["median_ms"]
        print(f"{mode:8s}  prefill {prefill:8.2f} ms  generation {generation:8.2f} ms")


if __name__ == "__main__":
    main()
