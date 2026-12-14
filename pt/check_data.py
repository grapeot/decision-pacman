"""Check 1: my rendered prompt must match the author's trainer byte for byte."""
import sys

from transformers import AutoTokenizer

sys.path.insert(0, "pt")
from data import letter_token_ids, load_rows, render

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
row = load_rows("data/sft_v1/train.jsonl", limit=1)[0]
text = render(tok, row["messages"])

log = open("repro/results/1d1_train.log").read()
start = log.index("example prompt:\n") + len("example prompt:\n")
end = log.index("projection check", start)
expected = log[start:end]

if expected.startswith(text) and expected[len(text):].strip() == "":
    print("prompt: MATCH")
else:
    print("prompt: MISMATCH")
    limit = min(len(text), len(expected))
    first_diff = limit
    for i in range(limit):
        if text[i] != expected[i]:
            first_diff = i
            break
    print("first difference at character", first_diff)
    print("mine:    ", repr(text[max(0, first_diff - 40):first_diff + 40]))
    print("expected:", repr(expected[max(0, first_diff - 40):first_diff + 40]))

ids = letter_token_ids(tok, 4)
print("letter ids A-D:", ids)
print('" A" encodes to', tok.encode(" A", add_special_tokens=False), "(must differ from A)")