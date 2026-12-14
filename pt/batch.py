"""Batching and loss for my LoRA trainer (see pt/SPEC.md sections 3-4)."""
import torch

from data import render


def make_batch(tokenizer, rows, letter_ids_all, device):
    """Turn a list of training rows into padded tensors.

    Each row has 2-4 options; all rows are padded to the batch's largest option count.
    Padded option slots get letter A (unused), valid=False and target 0.
    """
    assert tokenizer.padding_side == "right", "answer positions assume right padding"
    texts = []
    k = 0
    for row in rows:
        texts.append(render(tokenizer, row["messages"]))
        k = max(k, len(row["keys"]))

    enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)

    letter_table = []
    valid_table = []
    target_table = []
    for row in rows:
        n = len(row["keys"])
        letters = []
        valid = []
        target = []
        for i in range(k):
            if i < n:
                letters.append(letter_ids_all[i])
                valid.append(True)
                target.append(float(row["target"][i]))
            else:
                letters.append(letter_ids_all[0])
                valid.append(False)
                target.append(0.0)
        letter_table.append(letters)
        valid_table.append(valid)
        target_table.append(target)

    return {
        "input_ids": enc["input_ids"].to(device),
        "attention_mask": enc["attention_mask"].to(device),
        "letter_ids": torch.tensor(letter_table, device=device),
        "valid": torch.tensor(valid_table, device=device),
        "target": torch.tensor(target_table, device=device),
    }


def masked_log_softmax(logits, valid):
    """Log-probabilities over the valid options only; padded options get probability 0."""
    masked = logits.masked_fill(~valid, -1e9)
    return torch.log_softmax(masked, dim=-1)


def soft_cross_entropy(logp, target, valid):
    """Per-row loss: -sum_k target[k] * logp[k], over valid options."""
    safe_logp = logp.masked_fill(~valid, 0.0)
    return -(target * safe_logp).sum(dim=-1)