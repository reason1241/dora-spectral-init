"""A tiny, randomly initialized Qwen2 model and tokenizer so the examples run offline on CPU.

The architecture matches Qwen2.5 (the model used in the paper) at toy size, so the
same `attach` / `train` code paths run without downloading any weights.
"""

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

VOCAB = 32


def tiny_model(seed=5, hidden=32, layers=2):
    torch.manual_seed(seed)
    return Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=VOCAB,
            hidden_size=hidden,
            intermediate_size=2 * hidden,
            num_hidden_layers=layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            attention_dropout=0,
            tie_word_embeddings=False,
        )
    )


def tiny_tokenizer(pad_id=0, eos_id=1):
    """A real Hugging Face tokenizer over the toy vocabulary <0> ... <31>."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    vocabulary = {f"<{i}>": i for i in range(VOCAB)}
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocabulary, unk_token="<2>")),
        pad_token=f"<{pad_id}>",
        eos_token=f"<{eos_id}>",
        unk_token="<2>",
        padding_side="right",
    )
