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


def require_gpu():
    """Require native BF16 CUDA support for the research training recipe."""
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("run requires a GPU with native BF16 support")


def load_components(config, device="cuda"):
    """Load the tokenizer and base model on the training device."""
    import gc

    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    tokenizer = load_tokenizer(config["model"], revision=config["model_revision"])
    model = load_model(
        config["model"],
        revision=config["model_revision"],
        device=device,
        attention_backend=config["attention_backend"],
        gradient_checkpointing=config["gradient_checkpointing"],
    )
    return model, tokenizer
