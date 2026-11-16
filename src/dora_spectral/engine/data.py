"""Prompt-completion tokenization and causal-language-model batching."""

import torch


def collate(examples: list[dict], pad_id: int, device="cpu") -> dict:
    """Right-pad tokenized examples into a batch.

    Inputs: nonempty examples with matching input_ids/labels lists, pad_id, device.
    Returns: input_ids, labels, attention_mask tensors of shape [batch, max length].

    Example (pad_id=0):
        Input:  [{"input_ids": [1, 2], "labels": [-100, 2]},
                 {"input_ids": [3], "labels": [3]}]
        Return: input_ids=[[1, 2], [3, 0]], labels=[[-100, 2], [3, -100]],
                attention_mask=[[1, 1], [1, 0]] (all tensors).
    """
    length = max(len(row["input_ids"]) for row in examples)
    ids, labels, masks = [], [], []
    for row in examples:
        padding = length - len(row["input_ids"])
        ids.append(row["input_ids"] + [pad_id] * padding)
        labels.append(row["labels"] + [-100] * padding)
        masks.append([1] * len(row["input_ids"]) + [0] * padding)
    return {
        key: torch.tensor(value, dtype=torch.long, device=device)
        for key, value in (("input_ids", ids), ("labels", labels), ("attention_mask", masks))
    }


def encode_completion(tokenizer, prompt: str, completion: str) -> dict:
    """Tokenize prompt/completion strings, mask the prompt, and append EOS.

    Inputs: tokenizer, prompt text, completion text.
    Returns: input_ids and labels lists; prompt labels are -100.
    """
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    target = tokenizer.encode(completion, add_special_tokens=False) + [tokenizer.eos_token_id]
    return {"input_ids": prefix + target, "labels": [-100] * len(prefix) + target}
