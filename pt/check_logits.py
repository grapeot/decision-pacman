"""Check 2: my option-letter logits (hidden state x output-layer rows) vs the model's own logits."""
import sys

import torch
from transformers import AutoTokenizer

sys.path.insert(0, "pt")
from data import letter_token_ids, load_rows, render
from model import load_model, option_logits, pick_device

NAME = "Qwen/Qwen3.5-0.8B"
device = pick_device()
print("device:", device)

tok = AutoTokenizer.from_pretrained(NAME)
tok.padding_side = "right"
model = load_model(NAME, device)
model.eval()

# Pick two validation rows whose prompts have different token lengths.
candidates = load_rows("data/sft_v1/val.jsonl", limit=50)
chosen = []
texts = []
lengths = []
for row in candidates:
    text = render(tok, row["messages"])
    n = len(tok(text, add_special_tokens=False)["input_ids"])
    if n not in lengths:
        chosen.append(row)
        texts.append(text)
        lengths.append(n)
    if len(chosen) == 2:
        break
print("prompt lengths:", lengths)

k = 0
for row in chosen:
    k = max(k, len(row["keys"]))
letters = letter_token_ids(tok, k)


def encode(text_list):
    batch = tok(text_list, return_tensors="pt", padding=True, add_special_tokens=False)
    return batch["input_ids"].to(device), batch["attention_mask"].to(device)


def letter_tensor(n_rows):
    table = []
    for _ in range(n_rows):
        table.append(letters)
    return torch.tensor(table, device=device)


with torch.no_grad():
    # 2a: one row at a time, no padding. The last position is the answer position,
    # so my projection must match the model's own last-position logits.
    single = []
    for i in range(2):
        ids, mask = encode([texts[i]])
        mine, own_last = option_logits(model, ids, mask, letter_tensor(1))
        own = own_last[0, letters].float()
        diff = (mine[0] - own).abs().max().item()
        print(f"2a row {i}: mine {mine[0].tolist()}")
        print(f"2a row {i}: own  {own.tolist()}  max|diff| {diff:.4f}")
        single.append(mine[0])

    # 2b: both rows in one right-padded batch. Each row must match its single-row result.
    ids, mask = encode(texts)
    mine, own_last = option_logits(model, ids, mask, letter_tensor(2))
    for i in range(2):
        diff = (mine[i] - single[i]).abs().max().item()
        print(f"2b batched row {i}: max|diff| vs single-row {diff:.4f}")

    # 2c: the naive approach, the model's own last-position logits, is wrong for the shorter row.
    short = 0
    if lengths[1] < lengths[0]:
        short = 1
    naive = own_last[short, letters].float()
    print(f"2c naive logits for the shorter row: {naive.tolist()}")
    print(f"2c max|diff| naive vs correct: {(naive - single[short]).abs().max().item():.4f}")

    # Untrained model's probabilities over the valid options vs the oracle target.
    n_valid = len(chosen[0]["keys"])
    probs = torch.softmax(single[0][:n_valid], dim=0)
    print("keys:       ", chosen[0]["keys"])
    print("model probs:", probs.tolist())
    print("target:     ", chosen[0]["target"])