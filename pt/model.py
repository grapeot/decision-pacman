"""Model loading and option-letter logits for my LoRA trainer (see pt/SPEC.md sections 3-4)."""
import os

import torch
from transformers import AutoModelForCausalLM


def pick_device():
    """Use PT_DEVICE if set (e.g. cpu), else the Mac GPU (MPS), then CUDA, then CPU."""
    forced = os.environ.get("PT_DEVICE")
    if forced:
        return torch.device(forced)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(name, device):
    """Load the base model in bf16 and move it to the device."""
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)
    model.to(device)
    return model


def answer_positions(attention_mask):
    """Index of the last real (non-padding) token in each row. Assumes right padding."""
    return attention_mask.sum(dim=1) - 1


def option_logits(model, input_ids, attention_mask, letter_ids):
    """Logits of the option letters at each row's answer position.

    letter_ids: LongTensor [batch, k], the token id of each option letter for each row.
    Returns (my letter logits [batch, k], the model's own last-position logits [batch, vocab]).
    """
    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
        logits_to_keep=1,
    )
    hidden = out.hidden_states[-1]                          # [batch, seq, hidden]
    last = answer_positions(attention_mask)                 # [batch]
    row_index = torch.arange(hidden.shape[0], device=hidden.device)
    h = hidden[row_index, last]                             # [batch, hidden]
    weight = model.get_output_embeddings().weight           # [vocab, hidden]
    w = weight[letter_ids]                                  # [batch, k, hidden]
    logits = torch.einsum("bh,bkh->bk", h.float(), w.float())
    return logits, out.logits[:, -1, :]