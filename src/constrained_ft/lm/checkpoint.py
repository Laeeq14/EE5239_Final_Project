"""Atomic checkpoint save and resume utilities for 24h cluster runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch


@dataclass
class TrainerState:
    """Serializable training and dual state."""

    global_step: int = 0
    outer_iter: int = 0
    inner_step: int = 0
    c: float = 1.0
    mus: dict[str, float] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    eval_history: list[dict[str, Any]] = field(default_factory=list)
    done: bool = False


def save_checkpoint(
    ckpt_path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    state: TrainerState,
    extra: dict[str, Any] | None = None,
) -> None:
    """Atomically write a full training checkpoint (safe against job preemption)."""
    path = Path(ckpt_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".pt.tmp")

    payload: dict[str, Any] = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "state": asdict(state),
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state().cpu(),
            "torch_cuda": [s.cpu() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else None,
        },
        "extra": extra or {},
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def load_checkpoint(
    ckpt_path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any = None,
    map_location: str | torch.device = "cpu",
) -> TrainerState:
    """Restore model, optimizer, scheduler, RNG states, and TrainerState from checkpoint."""
    payload = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and payload.get("scheduler") is not None:
        scheduler.load_state_dict(payload["scheduler"])

    rng = payload.get("rng", {})
    if "python" in rng:
        random.setstate(rng["python"])
    if "numpy" in rng:
        np.random.set_state(rng["numpy"])
    if "torch_cpu" in rng:
        torch.set_rng_state(rng["torch_cpu"].detach().cpu())
    if torch.cuda.is_available() and rng.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all([s.detach().cpu() for s in rng["torch_cuda"]])

    raw_state = payload["state"]
    return TrainerState(**raw_state)
