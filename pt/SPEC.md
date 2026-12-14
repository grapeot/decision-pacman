- Confirmed: Batcher.prompt calls tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False). add_generation_prompt appends the assistant turn header; enable_thinking=False adds the empty <think></think> block.

## 2. Model and LoRA
- Base: Qwen/Qwen3.5-0.8B in bf16, loaded for LoRA (no full fine-tuning, no 4-bit).
- LoRA on 12 linear layer types (attention: q/k/v/o_proj; Gated DeltaNet: in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, out_proj; MLP: gate/up/down_proj), only those present in the model.
- rank 16, alpha 32 (scale 2.0), dropout 0, no bias training. The author seeds LoRA init with 3407; my init will differ, so runs will not be bit-identical, but step-0 metrics must match because LoRA B starts at zero.
- The author uses Unsloth; I use plain transformers + peft.

## 3. Tokenization and answer position
- Tokenize the templated text with add_special_tokens=False (the template already has them), right padding.
- Answer position per row: last = attention_mask.sum(dim=1) - 1, the last real token. The model's next-token prediction there is the answer letter.
- Option letter ids: tokenizer.encode("A"), "B", ... with no leading space; assert each is a single token.
- Pad the per-row option count (2-4) to the batch max; keep a validity mask; pad targets with zeros.

## 4. Loss
- Run the model with output_hidden_states=True and logits_to_keep=1 (avoid full-vocabulary logits at every position).
- Take the final hidden state at each row's answer position, multiply by the output-layer rows of that row's option letters: logits[b, k] = h[b] . W_out[letter_k].
- logits_to_keep=1 alone is wrong with right padding (the last position of a short row is padding), which is why the author projects from the hidden state.
- Alternative I may use: left padding, then the answer position is always the last one and logits_to_keep=1 can be used directly. Padding side and logit position must match.
- Masked log-softmax over valid options only (invalid set to -1e9).
- Loss = mean over the batch of -sum_k target[k] * logp[k].
- Sanity check before training: on the longest of 4 rows, my projected letter logits vs the model's own last-position logits, max |diff| < 0.5.

## 5. Optimization
- AdamW, lr 1e-4, weight decay 0, over trainable (LoRA) parameters only.
- LR multiplier per step s: min(1, (s+1)/warmup) * 0.5 * (1 + cos(pi * min(1, s/steps))), warmup = max(1, int(0.03 * steps)). Warmup and cosine are multiplied, not chained: the cosine starts decaying from step 0.
- Gradient clipping at total norm 1.0; then optimizer step, scheduler step, zero grad.
- Batch 32 per step, no gradient accumulation (the MLX version splits into micro-batches with the same update).
- steps = ceil(len(train) * epochs / 32).

## 6. Data order
- order = list(range(len(train))), rng = random.Random(0). At the start of each pass, rng.shuffle(order), then take consecutive slices of 32. If fewer than 32 remain, reshuffle and start over (the remainder is dropped).

## 7. Validation and outputs
- First 2000 val rows. Metrics: ce (mean -sum target * logp), acc (argmax prediction == argmax target), acc_decisive (on rows with target max > 0.9).
- Evaluate before training (step 0), every 200 steps, and at the last step; append to log.jsonl.
- Save with peft save_pretrained to <out>/adapter (plus the tokenizer), the format export_gguf.sh reads.
