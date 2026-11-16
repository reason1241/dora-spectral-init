"""Deterministic tiny models shared by CPU tests."""

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM


def tiny_model(*, tied=False):
    torch.manual_seed(5)
    return Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            attention_dropout=0,
            tie_word_embeddings=tied,
        )
    )


def saved_run(directory):
    """Read model, optimizer, and update number from the latest Trainer checkpoint."""
    import json

    from safetensors.torch import load_file

    from dora_spectral.training import latest_checkpoint

    checkpoint = latest_checkpoint(directory)
    return {
        "model": load_file(checkpoint / "adapter_model.safetensors"),
        "optimizer": torch.load(checkpoint / "optimizer.pt", weights_only=True),
        "step": json.loads((checkpoint / "trainer_state.json").read_text())["global_step"],
    }


def tiny_tokenizer(*, pad_id=0, eos_id=1):
    """Real HF tokenizer for library collation of tiny hand-tokenized examples."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    vocabulary = {f"<{i}>": i for i in range(max(31, pad_id, eos_id) + 1)}
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocabulary, unk_token="<2>")),
        pad_token=f"<{pad_id}>",
        eos_token=f"<{eos_id}>",
        unk_token="<2>",
        padding_side="right",
    )


def adapter_state(model):
    """Inspect each PEFT projection's non-backbone tensors in scientific tests."""
    from peft.tuners.lora.layer import Linear

    return {
        name: {
            key: value
            for key, value in module.state_dict().items()
            if not key.startswith("base_layer.")
        }
        for name, module in model.named_modules()
        if isinstance(module, Linear)
    }
