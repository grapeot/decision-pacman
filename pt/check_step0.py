"""Check 3: untrained model on the first N val rows. Target for N=2000: ce 1.4233, acc 0.296 (author's MLX log)."""
import sys
import time

from transformers import AutoTokenizer

sys.path.insert(0, "pt")
from data import letter_token_ids, load_rows
from evaluate import evaluate
from model import load_model, pick_device

NAME = "Qwen/Qwen3.5-0.8B"
n_rows = int(sys.argv[1]) if len(sys.argv) > 1 else 16
batch_size = int(sys.argv[2]) if len(sys.argv) > 2 else 8

device = pick_device()
print("device:", device, "| rows:", n_rows, "| batch size:", batch_size, flush=True)

tok = AutoTokenizer.from_pretrained(NAME)
tok.padding_side = "right"
model = load_model(NAME, device)
letters = letter_token_ids(tok, 26)
rows = load_rows("data/sft_v1/val.jsonl", limit=n_rows)

started = time.time()
result = evaluate(model, tok, rows, letters, device, batch_size=batch_size, progress_every=200)
elapsed = time.time() - started
print("result:", result)
print(f"elapsed {elapsed:.0f} s, {elapsed / n_rows:.2f} s per row")