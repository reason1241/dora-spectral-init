"""Deterministic tiny models shared by CPU tests."""

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM


def tiny_model():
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
        )
    )
