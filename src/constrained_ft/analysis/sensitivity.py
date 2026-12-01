"""Post-hoc analysis of sweep results for H1, H2, H3, and tradeoff curves."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def load_sweep_summaries(sweep_dir: str | Path) -> list[dict[str, Any]]:
    """Recursively load all run_summary.json files under sweep_dir."""
    root = Path(sweep_dir)
    summaries: list[dict[str, Any]] = []
    for path in sorted(root.rglob("run_summary.json")):
        summaries.append(json.loads(path.read_text()))
    return summaries


def summaries_to_dataframe(summaries: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert run summaries into a flat DataFrame (one row per run)."""
    rows: list[dict[str, Any]] = []
    for s in summaries:
        rows.append(
            {
                "method": s["method"],
                "optimizer_type": s.get("optimizer_type", "adamw"),
                "label": f"{s['method']}_{s.get('optimizer_type', 'adamw')}"
                if s["method"] == "proj"
                else ("aug_lag_per_layer" if s.get("per_layer") else s["method"]),
                "seed": s["seed"],
                "radius": s.get("radius"),
                "lam": s.get("lam"),
                "per_layer": bool(s.get("per_layer", False)),
                "total_steps": s["total_steps"],
                "final_drift": s["final_drift"],
                "final_mu": s["final_mu_mean"],
                "val_task_loss": s["final_val_task_loss"],
                "val_task_ppl": s["final_val_task_ppl"],
                "wikitext_ppl": s.get("final_wikitext_ppl"),
                "lambada_acc": s.get("final_lambada_acc"),
                "lambada_ppl": s.get("final_lambada_ppl"),
            }
        )
    return pd.DataFrame(rows)


def extract_early_stop_curve(summaries: list[dict[str, Any]]) -> pd.DataFrame:
    """Extract intermediate evaluation checkpoints along plain fine-tuning runs."""
    rows: list[dict[str, Any]] = []
    for s in summaries:
        if s["method"] != "plain":
            continue
        for ev in s.get("eval_history", []):
            rows.append(
                {
                    "seed": s["seed"],
                    "step": ev["step"],
                    "drift": ev["drift"],
                    "val_task_loss": ev["val_task_loss"],
                    "wikitext_ppl": ev.get("wikitext_ppl"),
                    "lambada_acc": ev.get("lambada_acc"),
                    "lambada_ppl": ev.get("lambada_ppl"),
                }
            )
    return pd.DataFrame(rows)


def compute_finite_diff_sensitivity(df: pd.DataFrame, method_label: str = "aug_lag") -> pd.DataFrame:
    """Compute -dL*/dr via finite differences across radii with seed-level error bars (H3)."""
    sub = df[df["label"] == method_label].copy()
    if sub.empty:
        return pd.DataFrame()

    # Compute per-seed finite differences first so we get genuine seed error bars on -dL*/dr
    seed_rows: list[dict[str, float]] = []
    for seed, grp in sub.groupby("seed"):
        grp = grp.sort_values("radius")
        r = grp["radius"].to_numpy(dtype=float)
        L = grp["val_task_loss"].to_numpy(dtype=float)
        mu = grp["final_mu"].to_numpy(dtype=float)
        drift = grp["final_drift"].to_numpy(dtype=float)
        if len(r) < 2:
            continue
        fd = np.zeros_like(r)
        for i in range(len(r)):
            if i == 0:
                fd[i] = -(L[1] - L[0]) / (r[1] - r[0])
            elif i == len(r) - 1:
                fd[i] = -(L[-1] - L[-2]) / (r[-1] - r[-2])
            else:
                h0 = r[i] - r[i - 1]
                h1 = r[i + 1] - r[i]
                d = (
                    -h1 / (h0 * (h0 + h1)) * L[i - 1]
                    + (h1 - h0) / (h0 * h1) * L[i]
                    + h0 / (h1 * (h0 + h1)) * L[i + 1]
                )
                fd[i] = -d
        for ri, dri, Li, mui, fdi in zip(r, drift, L, mu, fd):
            seed_rows.append(
                {
                    "seed": float(seed),
                    "radius": float(ri),
                    "final_drift": float(dri),
                    "val_task_loss": float(Li),
                    "mu": float(mui),
                    "neg_dL_dr": float(fdi),
                }
            )

    if not seed_rows:
        return pd.DataFrame()
    sdf = pd.DataFrame(seed_rows)
    agg = (
        sdf.groupby("radius", as_index=False)
        .agg(
            val_task_loss_mean=("val_task_loss", "mean"),
            val_task_loss_std=("val_task_loss", "std"),
            mu_mean=("mu", "mean"),
            mu_std=("mu", "std"),
            neg_dL_dr_mean=("neg_dL_dr", "mean"),
            neg_dL_dr_std=("neg_dL_dr", "std"),
            drift_mean=("final_drift", "mean"),
            n_seeds=("seed", "count"),
        )
        .sort_values("radius")
    )
    return agg.fillna(0.0)


def compute_h2_oscillation_stats(summaries: list[dict[str, Any]]) -> pd.DataFrame:
    """Quantify multiplier oscillation for aug_lag vs primal_dual outer trajectories (H2)."""
    rows: list[dict[str, Any]] = []
    for s in summaries:
        if s["method"] not in ("aug_lag", "primal_dual"):
            continue
        outer_events = [h for h in s.get("history", []) if h.get("outer_update")]
        if len(outer_events) < 4:
            continue
        mus = [float(np.mean(list(h["mus"].values()))) for h in outer_events]
        gs = [float(np.mean(list(h["group_g"].values()))) for h in outer_events]
        half = len(mus) // 2
        tail_mu = np.array(mus[half:])
        tail_g = np.array(gs[half:])
        diffs = np.diff(tail_mu)
        sign_flips = int(np.sum(diffs[:-1] * diffs[1:] < 0)) if len(diffs) > 1 else 0
        rows.append(
            {
                "method": s["method"],
                "seed": s["seed"],
                "radius": s["radius"],
                "tail_mu_std": float(np.std(tail_mu)),
                "tail_g_abs_mean": float(np.mean(np.abs(tail_g))),
                "tail_mu_sign_flips": sign_flips,
                "final_mu": float(mus[-1]),
                "final_g": float(gs[-1]),
            }
        )
    return pd.DataFrame(rows)


def compute_h1_efficiency_comparison(df: pd.DataFrame) -> dict[str, Any]:
    """Compare total gradient steps of Method of Multipliers vs L2-SP lambda grid (H1)."""
    al = df[df["label"] == "aug_lag"]
    l2 = df[df["label"] == "l2_sp"]
    if al.empty or l2.empty:
        return {}

    al_steps_per_radius = float(al.groupby("radius")["total_steps"].mean().mean())
    n_lambdas = int(l2["lam"].nunique())
    l2_steps_per_lam = float(l2.groupby("lam")["total_steps"].mean().mean())
    l2_grid_total_steps = float(l2.groupby("seed")["total_steps"].sum().mean())

    return {
        "aug_lag_mean_steps_per_target_radius": al_steps_per_radius,
        "l2_sp_num_lambdas_in_grid": n_lambdas,
        "l2_sp_mean_steps_per_lambda": l2_steps_per_lam,
        "l2_sp_total_grid_steps_per_seed": l2_grid_total_steps,
        "step_ratio_l2_grid_over_single_al": (
            l2_grid_total_steps / al_steps_per_radius if al_steps_per_radius > 0 else None
        ),
    }
