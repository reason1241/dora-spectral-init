"""Explicit Hugging Face model and tokenizer construction."""

import torch


def load_tokenizer(model_id, *, revision):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(
    model_id, *, revision, device="cuda", attention_backend="sdpa", gradient_checkpointing=False
):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        attn_implementation=attention_backend,
    ).to(device)
    model.config.use_cache = False
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model
