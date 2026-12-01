"""Evaluation metrics: task loss, WikiText sliding-window perplexity, and LAMBADA."""

from __future__ import annotations

from contextlib import nullcontext
import math
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


def _autocast_ctx(device: torch.device, amp_dtype: torch.dtype | None):
    if device.type == "cuda" and amp_dtype is not None:
        return torch.autocast(device_type="cuda", dtype=amp_dtype)
    return nullcontext()


@torch.no_grad()
def evaluate_task_loss(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, float]:
    """Compute average causal LM cross-entropy loss and perplexity on validation windows."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for batch in val_loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        with _autocast_ctx(device, amp_dtype):
            out = model(input_ids=input_ids, labels=labels)
        # GPT-2 shifts internally over seq_len - 1 tokens per sequence
        n_tok = input_ids.shape[0] * (input_ids.shape[1] - 1)
        total_loss += float(out.loss.item()) * n_tok
        total_tokens += n_tok

    if was_training:
        model.train()

    mean_loss = total_loss / max(1, total_tokens)
    return {
        "val_task_loss": mean_loss,
        "val_task_ppl": math.exp(min(mean_loss, 20.0)),
    }


@torch.no_grad()
def evaluate_wikitext_perplexity(
    model: torch.nn.Module,
    token_ids: torch.Tensor,
    device: torch.device,
    max_length: int = 1024,
    stride: int = 512,
    amp_dtype: torch.dtype | None = None,
) -> float:
    """Sliding-window WikiText perplexity matching Hugging Face's standard evaluation."""
    was_training = model.training
    model.eval()

    seq_len = int(token_ids.numel())
    if seq_len < 2:
        raise ValueError("Need at least 2 tokens for perplexity evaluation.")
    max_ctx = min(max_length, getattr(model.config, "n_positions", max_length))

    nlls: list[torch.Tensor] = []
    token_counts: list[int] = []
    prev_end_loc = 0

    for begin_loc in range(0, seq_len, stride):
        end_loc = min(begin_loc + max_ctx, seq_len)
        trg_len = end_loc - prev_end_loc
        input_slice = token_ids[begin_loc:end_loc].unsqueeze(0).to(device)
        target_slice = input_slice.clone()
        target_slice[:, :-trg_len] = -100

        with _autocast_ctx(device, amp_dtype):
            outputs = model(input_ids=input_slice, labels=target_slice)

        # Effective scored tokens in shifted cross-entropy
        valid = int((target_slice[:, 1:] != -100).sum().item())
        if valid > 0:
            nlls.append(outputs.loss.detach().float() * valid)
            token_counts.append(valid)

        prev_end_loc = end_loc
        if end_loc == seq_len:
            break

    if was_training:
        model.train()

    total_nll = float(torch.stack(nlls).sum().item())
    total_tok = sum(token_counts)
    return math.exp(min(total_nll / max(1, total_tok), 20.0))


@torch.no_grad()
def evaluate_lambada(
    model: torch.nn.Module,
    examples: list[str],
    tokenizer: Any,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, float]:
    """Evaluate exact final-word accuracy and final-word perplexity on LAMBADA."""
    was_training = model.training
    model.eval()

    max_ctx = getattr(model.config, "n_positions", 1024)
    correct = 0
    evaluated = 0
    total_nll = 0.0
    total_target_tokens = 0

    for text in examples:
        if " " not in text:
            continue
        prefix, _ = text.rsplit(" ", 1)
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        full_ids = tokenizer.encode(text, add_special_tokens=False)
        if len(full_ids) <= len(prefix_ids) or len(prefix_ids) == 0:
            continue

        target_len = len(full_ids) - len(prefix_ids)
        if len(full_ids) > max_ctx:
            full_ids = full_ids[-max_ctx:]
            if len(full_ids) <= target_len:
                continue

        ctx_len = len(full_ids) - target_len
        inp = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)
        with _autocast_ctx(device, amp_dtype):
            logits = model(input_ids=inp).logits[0]  # (seq_len, vocab)

        # Position i predicts token i+1; target tokens sit at indices [ctx_len .. len-1]
        pred_logits = logits[ctx_len - 1 : len(full_ids) - 1].float()
        target_tensor = inp[0, ctx_len:]

        log_probs = F.log_softmax(pred_logits, dim=-1)
        token_nll = -log_probs[torch.arange(target_len, device=device), target_tensor]
        total_nll += float(token_nll.sum().item())
        total_target_tokens += target_len

        greedy = pred_logits.argmax(dim=-1)
        if torch.equal(greedy, target_tensor):
            correct += 1
        evaluated += 1

    if was_training:
        model.train()

    acc = correct / max(1, evaluated)
    ppl = math.exp(min(total_nll / max(1, total_target_tokens), 20.0))
    return {
        "lambada_acc": acc,
        "lambada_ppl": ppl,
        "lambada_n": float(evaluated),
    }
