"""Task-independent NLL and greedy text generation."""

import contextlib
import random

import numpy as np
import torch
from torch.nn import functional as F

from dora_spectral.data.batching import collate


def target_loss(logits, labels):
    """Sum shifted answer-token losses, leaving window normalization to the caller."""
    return F.cross_entropy(
        logits[:, :-1].float().reshape(-1, logits.shape[-1]),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )


def token_count(batch):
    return int((batch["labels"][:, 1:] != -100).sum())


@contextlib.contextmanager
def evaluation_state(model, tokenizer=None):
    """Evaluation must not alter the next training update, including on interruption."""
    modes = [(module, module.training) for module in model.modules()]
    cache = model.config.use_cache
    padding = tokenizer.padding_side if tokenizer is not None else None
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    devices = sorted({p.device.index for p in model.parameters() if p.is_cuda})
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        for module, mode in modes:
            module.training = mode
        model.config.use_cache = cache
        if tokenizer is not None:
            tokenizer.padding_side = padding
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)


@torch.no_grad()
def answer_nll(model, rows, config, budget, device="cuda", *, tokenizer):
    with evaluation_state(model):
        model.eval()
        loss, count = 0.0, 0
        for offset in range(0, len(rows), config["microbatch_size"]):
            budget.check(reserve=30)
            batch = collate(
                [
                    rows[i]
                    for i in range(offset, min(offset + config["microbatch_size"], len(rows)))
                ],
                tokenizer,
                device,
            )
            logits = model(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
            ).logits
            loss += target_loss(logits, batch["labels"]).item()
            count += token_count(batch)
        return loss / count


@torch.no_grad()
def generate_responses(model, tokenizer, prompts, *, max_new_tokens, budget, device="cuda"):
    """Generate one batch of prompts, returning text and truncation information."""
    with evaluation_state(model, tokenizer):
        budget.check(reserve=60)
        model.eval()
        model.config.use_cache = True
        tokenizer.padding_side = "left"
        batch = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
        output = model.generate(
            **batch,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        responses = []
        for tokens in output[:, batch["input_ids"].shape[1] :].tolist():
            ended = tokenizer.eos_token_id in tokens
            if ended:
                tokens = tokens[: tokens.index(tokenizer.eos_token_id)]
            responses.append(
                {
                    "text": tokenizer.decode(tokens, skip_special_tokens=True),
                    "truncated": not ended and len(tokens) >= max_new_tokens,
                    "generated_tokens": len(tokens),
                }
            )
        return responses


def evaluate_run(model, rows, *, evaluate, directory, budget, metadata):
    """Score an initialized model and save its metrics, identity and attempt status."""
    from dora_spectral.common.io import write_json
    from dora_spectral.execution import budget_signals
    from dora_spectral.tracking import record_invocation, write_metadata

    write_metadata(directory, metadata)
    with budget_signals(budget), record_invocation(directory, budget):
        metrics = evaluate(model, rows, directory, budget)
        write_json(directory / "metrics.json", metrics)
    return metrics
