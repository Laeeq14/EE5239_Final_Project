"""Parameter-space drift constraints, penalties, projections, and dual updates."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Iterable

import torch
import torch.nn as nn


def infer_layer_group(param_name: str) -> str:
    """Map a GPT-2 (or generic Transformer) parameter name to a layer group."""
    m = re.search(r"(?:^|\.)(h|layers|blocks)\.(\d+)\.", param_name)
    if m:
        return f"block_{m.group(2)}"
    if "wte" in param_name or "wpe" in param_name or "embed" in param_name:
        return "embeddings"
    if "ln_f" in param_name or "lm_head" in param_name or "norm" in param_name:
        return "head"
    return "other"


def _unique_trainable_params(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    """Return deduplicated (name, param) pairs with requires_grad=True."""
    seen: set[int] = set()
    params: list[tuple[str, nn.Parameter]] = []
    for name, p in model.named_parameters():
        if p.requires_grad and id(p) not in seen:
            seen.add(id(p))
            params.append((name, p))
    return params


@dataclass
class DriftStats:
    """Snapshot of drift and constraint values."""

    global_drift: float
    group_drifts: dict[str, float]
    max_violation: float
    mean_mu: float


class ReferenceAnchor:
    """Stores theta_0 and applies projections, penalties, and Augmented Lagrangian gradients.

    All norm calculations and constraint gradients are computed in float32 for numerical
    precision, even when the model uses bf16/fp16 mixed precision.
    """

    def __init__(
        self,
        model: nn.Module,
        per_layer: bool = False,
        norm_eps: float = 0.0,
    ) -> None:
        self.per_layer = per_layer
        self.norm_eps = float(norm_eps)
        self.param_names: list[str] = []
        self.theta0: dict[str, torch.Tensor] = {}
        self.groups: dict[str, list[str]] = {}

        for name, p in _unique_trainable_params(model):
            self.param_names.append(name)
            self.theta0[name] = p.detach().to(dtype=torch.float32).clone()
            grp = infer_layer_group(name) if per_layer else "global"
            self.groups.setdefault(grp, []).append(name)

        self.group_ref_norms: dict[str, float] = {}
        total_sq = 0.0
        for grp, names in self.groups.items():
            sq = sum(float(torch.sum(self.theta0[n] ** 2).item()) for n in names)
            self.group_ref_norms[grp] = math.sqrt(sq)
            total_sq += sq
        self.global_ref_norm = math.sqrt(total_sq)

    def group_names(self) -> list[str]:
        return list(self.groups.keys())

    def target_radii(self, global_radius: float) -> dict[str, float]:
        """Split a global drift radius across groups proportionally to ||theta_{0,l}||_2."""
        if not self.per_layer:
            return {"global": float(global_radius)}
        if self.global_ref_norm <= 0.0:
            n_grp = max(1, len(self.groups))
            r_each = float(global_radius) / math.sqrt(n_grp)
            return {grp: r_each for grp in self.groups}
        return {
            grp: float(global_radius) * (self.group_ref_norms[grp] / self.global_ref_norm)
            for grp in self.groups
        }

    @torch.no_grad()
    def compute_group_drifts(self, model: nn.Module) -> tuple[dict[str, float], float]:
        """Return (per_group_l2_drift, global_l2_drift)."""
        param_map = dict(_unique_trainable_params(model))
        group_drifts: dict[str, float] = {}
        total_sq = 0.0
        for grp, names in self.groups.items():
            sq = 0.0
            for name in names:
                p = param_map[name]
                diff = p.detach().to(dtype=torch.float32) - self.theta0[name]
                sq += float(torch.sum(diff * diff).item())
            group_drifts[grp] = math.sqrt(sq)
            total_sq += sq
        return group_drifts, math.sqrt(total_sq)

    @torch.no_grad()
    def _group_smooth_dist(
        self,
        param_map: dict[str, nn.Parameter],
        names: Iterable[str],
    ) -> tuple[float, float]:
        """Return (raw_norm_with_eps, adjusted_dist) where adjusted_dist(theta0) = 0."""
        sq = 0.0
        for name in names:
            diff = param_map[name].detach().to(dtype=torch.float32) - self.theta0[name]
            sq += float(torch.sum(diff * diff).item())
        raw = math.sqrt(sq + self.norm_eps * self.norm_eps)
        dist = max(0.0, raw - self.norm_eps)
        return raw, dist

    @torch.no_grad()
    def project_(self, model: nn.Module, global_radius: float) -> dict[str, float]:
        """Project theta onto the L2 ball B(theta_0, r) in-place (global or per-layer)."""
        radii = self.target_radii(global_radius)
        param_map = dict(_unique_trainable_params(model))
        group_drifts: dict[str, float] = {}

        for grp, names in self.groups.items():
            r_grp = radii[grp]
            sq = 0.0
            for name in names:
                diff = param_map[name].detach().to(dtype=torch.float32) - self.theta0[name]
                sq += float(torch.sum(diff * diff).item())
            dist = math.sqrt(sq)
            if dist > r_grp and dist > 0.0:
                scale = r_grp / dist
                for name in names:
                    p = param_map[name]
                    ref = self.theta0[name]
                    proj_val = ref + (p.detach().to(dtype=torch.float32) - ref) * scale
                    p.copy_(proj_val.to(dtype=p.dtype))
                group_drifts[grp] = float(r_grp)
            else:
                group_drifts[grp] = dist
        return group_drifts

    @torch.no_grad()
    def add_l2_sp_grad_(self, model: nn.Module, lam: float) -> float:
        """Add grad of (lam / 2) * ||theta - theta0||_2^2 to p.grad and return penalty value."""
        if lam == 0.0:
            return 0.0
        param_map = dict(_unique_trainable_params(model))
        total_sq = 0.0
        for name in self.param_names:
            p = param_map[name]
            diff = p.detach().to(dtype=torch.float32) - self.theta0[name]
            total_sq += float(torch.sum(diff * diff).item())
            if p.grad is not None:
                p.grad.add_((lam * diff).to(dtype=p.grad.dtype))
        return 0.5 * lam * total_sq

    @torch.no_grad()
    def add_aug_lag_grad_(
        self,
        model: nn.Module,
        global_radius: float,
        mus: dict[str, float],
        c: float,
    ) -> tuple[float, dict[str, float], float]:
        """Add Augmented Lagrangian constraint gradient directly to p.grad.

        L_c(theta, mu) = L_task(theta) + sum_l (1 / (2c)) * (max{0, mu_l + c * g_l(theta)}^2 - mu_l^2)

        Returns:
            (al_penalty_loss, group_g_values, global_drift)
        """
        radii = self.target_radii(global_radius)
        param_map = dict(_unique_trainable_params(model))
        total_penalty = 0.0
        group_g: dict[str, float] = {}
        total_sq = 0.0

        for grp, names in self.groups.items():
            r_grp = radii[grp]
            mu_grp = float(mus.get(grp, 0.0))
            raw, dist = self._group_smooth_dist(param_map, names)
            total_sq += dist * dist
            g_val = dist - r_grp
            group_g[grp] = g_val

            pos = max(0.0, mu_grp + c * g_val)
            total_penalty += (pos * pos - mu_grp * mu_grp) / (2.0 * c)

            if pos > 0.0 and raw > 0.0:
                coeff = pos / raw
                for name in names:
                    p = param_map[name]
                    if p.grad is not None:
                        diff = p.detach().to(dtype=torch.float32) - self.theta0[name]
                        p.grad.add_((coeff * diff).to(dtype=p.grad.dtype))

        return total_penalty, group_g, math.sqrt(total_sq)

    @torch.no_grad()
    def add_primal_dual_grad_(
        self,
        model: nn.Module,
        global_radius: float,
        mus: dict[str, float],
    ) -> tuple[float, dict[str, float], float]:
        """Add plain primal-dual constraint gradient (mu * g(theta)) to p.grad."""
        radii = self.target_radii(global_radius)
        param_map = dict(_unique_trainable_params(model))
        total_penalty = 0.0
        group_g: dict[str, float] = {}
        total_sq = 0.0

        for grp, names in self.groups.items():
            r_grp = radii[grp]
            mu_grp = float(mus.get(grp, 0.0))
            raw, dist = self._group_smooth_dist(param_map, names)
            total_sq += dist * dist
            g_val = dist - r_grp
            group_g[grp] = g_val
            total_penalty += mu_grp * g_val

            if mu_grp > 0.0 and raw > 0.0:
                coeff = mu_grp / raw
                for name in names:
                    p = param_map[name]
                    if p.grad is not None:
                        diff = p.detach().to(dtype=torch.float32) - self.theta0[name]
                        p.grad.add_((coeff * diff).to(dtype=p.grad.dtype))

        return total_penalty, group_g, math.sqrt(total_sq)

    @torch.no_grad()
    def dual_update(
        self,
        model: nn.Module,
        global_radius: float,
        mus: dict[str, float],
        step_size: float,
    ) -> tuple[dict[str, float], dict[str, float], float]:
        """Update multipliers: mu_l <- max(0, mu_l + step_size * g_l(theta))."""
        radii = self.target_radii(global_radius)
        param_map = dict(_unique_trainable_params(model))
        new_mus: dict[str, float] = {}
        group_g: dict[str, float] = {}
        total_sq = 0.0

        for grp, names in self.groups.items():
            _, dist = self._group_smooth_dist(param_map, names)
            total_sq += dist * dist
            g_val = dist - radii[grp]
            group_g[grp] = g_val
            new_mus[grp] = max(0.0, float(mus.get(grp, 0.0)) + step_size * g_val)

        return new_mus, group_g, math.sqrt(total_sq)
