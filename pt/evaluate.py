"""Validation metrics for my LoRA trainer (see pt/SPEC.md section 7)."""
import torch

from batch import make_batch, masked_log_softmax, soft_cross_entropy
from model import option_logits


@torch.no_grad()
def evaluate(model, tokenizer, rows, letter_ids_all, device, batch_size=8, progress_every=0):
    """Mean soft cross-entropy, accuracy, and accuracy on decisive rows (target max > 0.9)."""
    was_training = model.training
    model.eval()
    total_ce = 0.0
    correct = 0
    decisive_n = 0
    decisive_correct = 0
    done = 0
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        b = make_batch(tokenizer, chunk, letter_ids_all, device)
        logits, _ = option_logits(model, b["input_ids"], b["attention_mask"], b["letter_ids"])
        logp = masked_log_softmax(logits, b["valid"])
        ce = soft_cross_entropy(logp, b["target"], b["valid"])
        total_ce += ce.sum().item()

        pred = logp.argmax(dim=-1)
        gold = b["target"].argmax(dim=-1)
        hits = pred == gold
        correct += hits.sum().item()

        decisive = b["target"].max(dim=-1).values > 0.9
        decisive_n += decisive.sum().item()
        decisive_correct += (hits & decisive).sum().item()

        done += len(chunk)
        if progress_every and done % progress_every < batch_size:
            print(f"  evaluated {done}/{len(rows)}  running ce {total_ce / done:.4f}  acc {correct / done:.4f}", flush=True)

    if was_training:
        model.train()
    n = len(rows)
    return {
        "ce": total_ce / n,
        "acc": correct / n,
        "acc_decisive": decisive_correct / max(1, decisive_n),
        "n": n,
        "n_decisive": decisive_n,
    }