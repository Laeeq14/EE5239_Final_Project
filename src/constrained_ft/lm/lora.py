"""Self-contained LoRA adapter for GPT-2 Conv1D and Linear layers."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
from transformers.pytorch_utils import Conv1D


class LoRAConv1D(nn.Module):
    """Low-rank adapter wrapping Hugging Face GPT-2 Conv1D (y = x @ W + b + scale * x @ A @ B)."""

    def __init__(
        self,
        base: Conv1D,
        r: int = 8,
        alpha: int = 16,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        in_features, out_features = base.weight.shape
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(in_features, r, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(r, out_features, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = (self.dropout(x) @ self.lora_A) @ self.lora_B
        return out + self.scaling * delta

    @torch.no_grad()
    def effective_delta_norm_sq(self) -> float:
        delta_w = self.scaling * (self.lora_A.detach().float() @ self.lora_B.detach().float())
        return float(torch.sum(delta_w * delta_w).item())


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping nn.Linear."""

    def __init__(
        self,
        base: nn.Linear,
        r: int = 8,
        alpha: int = 16,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(base.in_features, r, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(r, base.out_features, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = (self.dropout(x) @ self.lora_A) @ self.lora_B
        return out + self.scaling * delta

    @torch.no_grad()
    def effective_delta_norm_sq(self) -> float:
        delta_w = self.scaling * (self.lora_A.detach().float() @ self.lora_B.detach().float())
        return float(torch.sum(delta_w * delta_w).item())


def apply_lora_to_gpt2(
    model: nn.Module,
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
    target_names: tuple[str, ...] = ("c_attn", "c_proj", "c_fc"),
) -> nn.Module:
    """Freeze base model and replace target Conv1D/Linear modules with LoRA adapters."""
    for p in model.parameters():
        p.requires_grad_(False)

    def _replace(parent: nn.Module) -> None:
        for child_name, child in list(parent.named_children()):
            if child_name in target_names and isinstance(child, Conv1D):
                setattr(parent, child_name, LoRAConv1D(child, r=r, alpha=alpha, dropout=dropout))
            elif child_name in target_names and isinstance(child, nn.Linear):
                setattr(parent, child_name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
            else:
                _replace(child)

    _replace(model)
    return model


@torch.no_grad()
def compute_lora_effective_drift(model: nn.Module) -> float:
    """Compute ||theta_effective - theta_0||_2 across all LoRA-adapted weight matrices."""
    sq = 0.0
    for mod in model.modules():
        if isinstance(mod, (LoRAConv1D, LoRALinear)):
            sq += mod.effective_delta_norm_sq()
    return math.sqrt(sq)
