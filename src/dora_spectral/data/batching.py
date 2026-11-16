"""Completion labels and library-managed padding for causal language modeling."""

from transformers import DataCollatorForSeq2Seq


def collate(examples, tokenizer, device="cpu"):
    """Pad tokenized input_ids/labels; return tensors with prompt/padding labels -100."""
    tokenizer.padding_side = "right"
    rows = [{key: row[key] for key in ("input_ids", "labels")} for row in examples]
    return DataCollatorForSeq2Seq(tokenizer, model=None, label_pad_token_id=-100)(rows).to(device)


def encode_completion(tokenizer, prompt: str, completion: str) -> dict:
    """Tokenize prompt/completion; return input_ids and prompt-masked labels with EOS."""
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    target = tokenizer.encode(completion, add_special_tokens=False) + [tokenizer.eos_token_id]
    return {"input_ids": prefix + target, "labels": [-100] * len(prefix) + target}
