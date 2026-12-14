"""Data loading and prompt rendering for my LoRA trainer (see pt/SPEC.md)."""
import json


def load_rows(path, limit=None):
    """Read a build_sft.py jsonl file. Return a list of dicts, only the first `limit` rows if given."""
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def render(tokenizer, messages):
    """Turn a row's chat messages into the exact text the served model sees.
    Must end with the assistant header and the empty <think></think> block."""
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def letter_token_ids(tokenizer, n):
    """Token ids for the first n option letters A, B, C, ...
    Each letter must be exactly one token, with no leading space."""
    ids = []
    for i in range(n):
        letter = chr(ord("A") + i)
        encoded = tokenizer.encode(letter, add_special_tokens=False)
        assert len(encoded) == 1, f"letter {letter} is {len(encoded)} tokens: {encoded}"
        ids.append(encoded[0])
    return ids
