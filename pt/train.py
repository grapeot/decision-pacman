"""My LoRA trainer: soft cross-entropy on option-letter logits (see pt/SPEC.md)."""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from batch import make_batch, masked_log_softmax, soft_cross_entropy
from data import letter_token_ids, load_rows
from evaluate import evaluate
from model import load_model, option_logits, pick_device

TARGET_SUFFIXES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj",
    "gate_proj", "up_proj", "down_proj",
]


def find_targets(model):
    """The LoRA target layer types that exist in this model as Linear layers."""
    found = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        suffix = name.split(".")[-1]
        if suffix in TARGET_SUFFIXES and suffix not in found:
            found.append(suffix)
    return found


def lr_multiplier(step, steps, warmup):
    """Warmup and cosine multiplied (not chained): the cosine decays from step 0."""
    warm = min(1.0, (step + 1) / warmup)
    cosine = 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps)))
    return warm * cosine


def batch_indices(n_rows, batch_size, seed):
    """Shuffle, take consecutive slices; reshuffle when fewer than batch_size rows remain."""
    order = list(range(n_rows))
    rng = random.Random(seed)
    rng.shuffle(order)
    pos = 0
    while True:
        if pos + batch_size > n_rows:
            rng.shuffle(order)
            pos = 0
        yield order[pos:pos + batch_size]
        pos += batch_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sft_v1")
    ap.add_argument("--out", default="runs/pt_test")
    ap.add_argument("--base", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--micro-batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-rows", type=int, default=2000)
    ap.add_argument("--max-steps", type=int, default=0, help="stop early but keep the full schedule")
    ap.add_argument("--overfit", type=int, default=0, help="sanity check: train and evaluate on only the first N train rows")
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--data-seed", type=int, default=0, help="seed for the training data order")
    args = ap.parse_args()
    assert args.batch % args.micro_batch == 0, "batch must be a multiple of micro-batch"

    os.makedirs(args.out, exist_ok=True)
    device = pick_device()
    tok = AutoTokenizer.from_pretrained(args.base)
    tok.padding_side = "right"
    letters = letter_token_ids(tok, 26)

    train_rows = load_rows(os.path.join(args.data, "train.jsonl"))
    val_rows = load_rows(os.path.join(args.data, "val.jsonl"), limit=args.eval_rows)
    if args.overfit:
        train_rows = train_rows[:args.overfit]
        val_rows = train_rows
    steps = math.ceil(len(train_rows) * args.epochs / args.batch)
    warmup = max(1, int(0.03 * steps))

    model = load_model(args.base, device)
    targets = find_targets(model)
    print("LoRA targets:", targets)
    torch.manual_seed(args.seed)
    config = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.0, bias="none", target_modules=targets)
    model = get_peft_model(model, config)

    params = []
    trainable = 0
    for p in model.parameters():
        if p.requires_grad:
            params.append(p)
            trainable += p.numel()
    print(f"trainable parameters: {trainable:,}")
    print(f"device {device} | train rows {len(train_rows)} | val rows {len(val_rows)} | steps {steps} | warmup {warmup}", flush=True)

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_multiplier(s, steps, warmup))
    log = open(os.path.join(args.out, "log.jsonl"), "w")

    def run_eval(step):
        started = time.time()
        result = evaluate(model, tok, val_rows, letters, device, batch_size=args.micro_batch)
        result["step"] = step
        print(f"eval step {step}: {result} ({time.time() - started:.0f}s)", flush=True)
        log.write(json.dumps(result) + "\n")
        log.flush()

    run_eval(0)
    model.train()
    stream = batch_indices(len(train_rows), args.batch, args.data_seed)
    last_step = steps
    if args.max_steps:
        last_step = min(steps, args.max_steps)
    started = time.time()

    for step in range(1, last_step + 1):
        indices = next(stream)
        total_loss = 0.0
        for start in range(0, args.batch, args.micro_batch):
            chunk = []
            for i in indices[start:start + args.micro_batch]:
                chunk.append(train_rows[i])
            b = make_batch(tok, chunk, letters, device)
            logits, _ = option_logits(model, b["input_ids"], b["attention_mask"], b["letter_ids"])
            logp = masked_log_softmax(logits, b["valid"])
            # Divide by the full batch size so accumulated micro-batches equal one batch of `batch` rows.
            loss = soft_cross_entropy(logp, b["target"], b["valid"]).sum() / args.batch
            loss.backward()
            total_loss += loss.item()

        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        print(f"step {step}/{steps} loss {total_loss:.4f} grad_norm {grad_norm:.3f} "
              f"lr {scheduler.get_last_lr()[0]:.2e} {time.time() - started:.0f}s", flush=True)
        if step % args.eval_every == 0 or step == last_step:
            run_eval(step)

    adapter_dir = os.path.join(args.out, "adapter")
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)
    print("saved adapter ->", adapter_dir)


if __name__ == "__main__":
    main()