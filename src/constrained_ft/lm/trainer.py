"""Unified trainer for unconstrained, penalized, projected, AL, primal-dual, and LoRA LM fine-tuning."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from constrained_ft.lm.checkpoint import TrainerState, load_checkpoint, save_checkpoint
from constrained_ft.lm.constraints import ReferenceAnchor
from constrained_ft.lm.eval import evaluate_lambada, evaluate_task_loss, evaluate_wikitext_perplexity
from constrained_ft.lm.lora import apply_lora_to_gpt2, compute_lora_effective_drift


@dataclass
class TrainRunConfig:
    """Configuration for a single LM fine-tuning run."""

    method: str  # plain | l2_sp | proj | aug_lag | primal_dual | lora
    out_dir: str
    model_name: str = "gpt2"
    seed: int = 0
    optimizer_type: str = "adamw"  # adamw | sgd
    learning_rate: float = 5e-5
    sgd_learning_rate: float = 1e-2
    sgd_momentum: float = 0.9
    weight_decay: float = 0.0
    batch_size: int = 4
    grad_accum_steps: int = 4
    max_steps: int = 400
    warmup_steps: int = 20
    max_grad_norm: float = 1.0
    bf16: bool = True
    fp16: bool = False
    gradient_checkpointing: bool = False
    eval_every: int = 100
    checkpoint_every: int = 100
    # Constraint & penalty hyperparameters
    radius: float = 1.0
    lam: float = 1e-3
    norm_eps: float = 0.0
    per_layer: bool = False
    # Method of multipliers / primal-dual hyperparameters
    outer_iters: int = 8
    inner_steps: int = 50
    c: float = 1.0
    c_growth: float = 1.0
    c_max: float = 100.0
    dual_lr: float = 1.0
    mu_init: float = 0.0
    # LoRA hyperparameters
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    # Eval & checkpoint settings
    wikitext_stride: int = 256
    resume: bool = True
    cleanup_checkpoint_on_done: bool = True
    extra_metadata: dict[str, Any] = field(default_factory=dict)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _infinite_loader(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def _build_optimizer(model: torch.nn.Module, cfg: TrainRunConfig) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    if cfg.optimizer_type == "adamw":
        return torch.optim.AdamW(
            params,
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )
    if cfg.optimizer_type == "sgd":
        return torch.optim.SGD(
            params,
            lr=cfg.sgd_learning_rate,
            momentum=cfg.sgd_momentum,
            weight_decay=cfg.weight_decay,
        )
    raise ValueError(f"Unsupported optimizer_type: {cfg.optimizer_type}")


def _build_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int):
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _resolve_amp(device: torch.device, cfg: TrainRunConfig) -> torch.dtype | None:
    if device.type != "cuda":
        return None
    if cfg.bf16 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if cfg.fp16:
        return torch.float16
    return None


def run_lm_training(
    cfg: TrainRunConfig,
    model: torch.nn.Module,
    tokenizer: Any,
    train_dataset: Any,
    val_dataset: Any,
    wikitext_tokens: torch.Tensor | None = None,
    lambada_examples: list[str] | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Train GPT-2 with the chosen constrained/baseline optimization method."""
    out_path = Path(cfg.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    summary_file = out_path / "run_summary.json"
    ckpt_file = out_path / "checkpoint_latest.pt"

    if cfg.resume and summary_file.exists():
        return json.loads(summary_file.read_text())

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print(
            f"[warning] Running GPT-2 training on CPU (torch {torch.__version__}, "
            "cuda.is_available()=False). Install a CUDA PyTorch build to use your GPU."
        )

    _set_seed(cfg.seed)
    amp_dtype = _resolve_amp(device, cfg)

    if hasattr(model, "use_kernels"):
        model.use_kernels = False

    if cfg.gradient_checkpointing:
        if hasattr(model, "activation_checkpointing_enable"):
            model.activation_checkpointing_enable()
        elif hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False

    if cfg.method == "lora":
        model = apply_lora_to_gpt2(
            model, r=cfg.lora_r, alpha=cfg.lora_alpha, dropout=cfg.lora_dropout
        )

    model.to(device)
    anchor = (
        None
        if cfg.method == "lora"
        else ReferenceAnchor(model, per_layer=cfg.per_layer, norm_eps=cfg.norm_eps)
    )

    total_budget = (
        cfg.outer_iters * cfg.inner_steps
        if cfg.method in ("aug_lag", "primal_dual")
        else cfg.max_steps
    )

    optimizer = _build_optimizer(model, cfg)
    scheduler = _build_scheduler(optimizer, total_budget, cfg.warmup_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    state = TrainerState(
        c=cfg.c,
        mus={grp: cfg.mu_init for grp in (anchor.group_names() if anchor else ["global"])},
    )
    if cfg.resume and ckpt_file.exists():
        state = load_checkpoint(ckpt_file, model, optimizer, scheduler, map_location=device)
        if state.done and summary_file.exists():
            return json.loads(summary_file.read_text())

    train_gen = torch.Generator().manual_seed(cfg.seed + 1000)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=True if len(train_dataset) >= cfg.batch_size else False,
        generator=train_gen,
    )
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False)
    batch_iter = _infinite_loader(train_loader)

    # Fast-forward data iterator cleanly on resume so data order matches
    for _ in range(state.global_step * cfg.grad_accum_steps):
        next(batch_iter)

    def _run_eval(step_idx: int) -> dict[str, Any]:
        metrics: dict[str, Any] = {"step": step_idx}
        metrics.update(evaluate_task_loss(model, val_loader, device, amp_dtype=amp_dtype))
        if wikitext_tokens is not None:
            metrics["wikitext_ppl"] = evaluate_wikitext_perplexity(
                model,
                wikitext_tokens,
                device,
                stride=cfg.wikitext_stride,
                amp_dtype=amp_dtype,
            )
        if lambada_examples:
            metrics.update(evaluate_lambada(model, lambada_examples, tokenizer, device, amp_dtype))

        if anchor is not None:
            grp_drifts, glob_drift = anchor.compute_group_drifts(model)
            metrics["drift"] = glob_drift
            metrics["group_drifts"] = grp_drifts
        else:
            metrics["drift"] = compute_lora_effective_drift(model)
        metrics["mu_mean"] = float(np.mean(list(state.mus.values()))) if state.mus else 0.0
        metrics["mus"] = dict(state.mus)
        state.eval_history.append(metrics)
        return metrics

    if state.global_step == 0:
        _run_eval(0)

    model.train()
    while state.global_step < total_budget:
        optimizer.zero_grad(set_to_none=True)
        step_task_loss = 0.0

        for _ in range(cfg.grad_accum_steps):
            batch = next(batch_iter)
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            ctx = (
                torch.autocast(device_type="cuda", dtype=amp_dtype)
                if (device.type == "cuda" and amp_dtype is not None)
                else nullcontext()
            )
            with ctx:
                outputs = model(input_ids=input_ids, labels=labels)
                loss = outputs.loss / cfg.grad_accum_steps

            step_task_loss += float(outputs.loss.item()) / cfg.grad_accum_steps
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

        if scaler.is_enabled():
            scaler.unscale_(optimizer)

        # Add analytical constraint / penalty gradients before clipping & optimizer step
        penalty_val = 0.0
        if cfg.method == "l2_sp" and anchor is not None:
            penalty_val = anchor.add_l2_sp_grad_(model, cfg.lam)
        elif cfg.method == "aug_lag" and anchor is not None:
            penalty_val, _, _ = anchor.add_aug_lag_grad_(model, cfg.radius, state.mus, state.c)
        elif cfg.method == "primal_dual" and anchor is not None:
            penalty_val, _, _ = anchor.add_primal_dual_grad_(model, cfg.radius, state.mus)

        if cfg.max_grad_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], cfg.max_grad_norm
            )

        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        scheduler.step()

        if cfg.method == "proj" and anchor is not None:
            anchor.project_(model, cfg.radius)

        state.global_step += 1
        state.inner_step += 1

        if anchor is not None:
            _, current_drift = anchor.compute_group_drifts(model)
        else:
            current_drift = compute_lora_effective_drift(model)

        step_log: dict[str, Any] = {
            "step": state.global_step,
            "outer_iter": state.outer_iter,
            "train_task_loss": step_task_loss,
            "penalty_loss": penalty_val,
            "drift": current_drift,
            "mu_mean": float(np.mean(list(state.mus.values()))) if state.mus else 0.0,
        }

        # Outer dual update for method of multipliers and plain primal-dual
        if cfg.method in ("aug_lag", "primal_dual") and anchor is not None:
            if state.inner_step >= cfg.inner_steps:
                dual_step = state.c if cfg.method == "aug_lag" else cfg.dual_lr
                new_mus, group_g, post_drift = anchor.dual_update(
                    model, cfg.radius, state.mus, dual_step
                )
                state.mus = new_mus
                state.outer_iter += 1
                state.inner_step = 0
                if cfg.method == "aug_lag":
                    state.c = min(cfg.c_max, state.c * cfg.c_growth)
                step_log["outer_update"] = True
                step_log["post_dual_drift"] = post_drift
                step_log["mus"] = dict(new_mus)
                step_log["group_g"] = dict(group_g)
                step_log["c"] = state.c

        state.history.append(step_log)

        if cfg.eval_every > 0 and (
            state.global_step % cfg.eval_every == 0 or state.global_step == total_budget
        ):
            _run_eval(state.global_step)

        if cfg.checkpoint_every > 0 and (
            state.global_step % cfg.checkpoint_every == 0 or state.global_step == total_budget
        ):
            save_checkpoint(ckpt_file, model, optimizer, scheduler, state)

    state.done = True
    save_checkpoint(ckpt_file, model, optimizer, scheduler, state)

    final_eval = state.eval_history[-1] if state.eval_history else _run_eval(state.global_step)
    summary = {
        "method": cfg.method,
        "optimizer_type": cfg.optimizer_type,
        "model_name": cfg.model_name,
        "seed": cfg.seed,
        "radius": cfg.radius,
        "lam": cfg.lam,
        "per_layer": cfg.per_layer,
        "c_init": cfg.c,
        "c_final": state.c,
        "dual_lr": cfg.dual_lr,
        "total_steps": state.global_step,
        "outer_iters_completed": state.outer_iter,
        "final_drift": final_eval["drift"],
        "final_mu_mean": final_eval["mu_mean"],
        "final_mus": final_eval.get("mus", {}),
        "final_val_task_loss": final_eval["val_task_loss"],
        "final_val_task_ppl": final_eval["val_task_ppl"],
        "final_wikitext_ppl": final_eval.get("wikitext_ppl"),
        "final_lambada_acc": final_eval.get("lambada_acc"),
        "final_lambada_ppl": final_eval.get("lambada_ppl"),
        "initial_eval": state.eval_history[0] if state.eval_history else None,
        "eval_history": state.eval_history,
        "history": state.history,
        "extra_metadata": cfg.extra_metadata,
    }
    summary_file.write_text(json.dumps(summary, indent=2))
    if cfg.cleanup_checkpoint_on_done and ckpt_file.exists():
        ckpt_file.unlink()
    return summary
