"""Matplotlib figures for the LM constrained fine-tuning experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from constrained_ft.analysis.sensitivity import (
    compute_finite_diff_sensitivity,
    extract_early_stop_curve,
    summaries_to_dataframe,
)


def generate_lm_plots(summaries: list[dict[str, Any]], out_dir: str | Path) -> list[Path]:
    """Generate tradeoff, sensitivity (H3), and oscillation (H2) figures from sweep summaries."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "font.size": 10})

    df = summaries_to_dataframe(summaries)
    early_df = extract_early_stop_curve(summaries)
    created: list[Path] = []

    # 1. Tradeoff: WikiText PPL vs Drift and Task Loss vs WikiText PPL
    if not df.empty and df["wikitext_ppl"].notna().any():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
        for label, grp in df.groupby("label"):
            if label == "primal_dual":
                continue
            agg = (
                grp.groupby(grp["radius"].fillna(grp["lam"].fillna(0.0)))
                .agg(
                    drift=("final_drift", "mean"),
                    task=("val_task_loss", "mean"),
                    wiki=("wikitext_ppl", "mean"),
                )
                .sort_values("drift")
            )
            ax1.plot(agg["drift"], agg["wiki"], "o-", ms=4, label=label)
            ax2.plot(agg["task"], agg["wiki"], "o-", ms=4, label=label)

        if not early_df.empty and early_df["wikitext_ppl"].notna().any():
            es = early_df.groupby("step").agg(
                drift=("drift", "mean"),
                task=("val_task_loss", "mean"),
                wiki=("wikitext_ppl", "mean"),
            ).sort_values("drift")
            ax1.plot(es["drift"], es["wiki"], "k--", lw=1.5, label="early_stop (plain)")
            ax2.plot(es["task"], es["wiki"], "k--", lw=1.5, label="early_stop (plain)")

        ax1.set_xlabel(r"Parameter drift $\|\theta - \theta_0\|_2$")
        ax1.set_ylabel("WikiText perplexity (forgetting)")
        ax1.set_title("Forgetting vs. Drift")
        ax1.grid(alpha=0.25)
        ax1.legend(fontsize=8)

        ax2.set_xlabel("Adaptation validation loss $L_{task}$")
        ax2.set_ylabel("WikiText perplexity (forgetting)")
        ax2.set_title("Pareto Frontier: Task Loss vs. Forgetting")
        ax2.grid(alpha=0.25)
        fig.tight_layout()
        p1 = out_path / "lm_tradeoff_wikitext.png"
        fig.savefig(p1)
        plt.close(fig)
        created.append(p1)

    # 2. H3: Sensitivity mu* vs -dL*/dr
    sens_df = compute_finite_diff_sensitivity(df, method_label="aug_lag")
    if not sens_df.empty:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        ax.errorbar(
            sens_df["radius"],
            sens_df["neg_dL_dr_mean"],
            yerr=sens_df["neg_dL_dr_std"],
            fmt="s--",
            capsize=3,
            label=r"Finite-diff $-dL^*/dr$",
        )
        ax.errorbar(
            sens_df["radius"],
            sens_df["mu_mean"],
            yerr=sens_df["mu_std"],
            fmt="o-",
            capsize=3,
            label=r"Method of Multipliers $\mu^*$",
        )
        ax.set_xlabel("Drift radius $r$")
        ax.set_ylabel(r"Multiplier / marginal task-loss sensitivity")
        ax.set_title(r"H3: Does $\mu^*$ Estimate $-dL^*/dr$ in GPT-2?")
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        p2 = out_path / "lm_sensitivity_h3.png"
        fig.savefig(p2)
        plt.close(fig)
        created.append(p2)

    # 3. H2: AugLag vs Primal-Dual oscillation trajectories
    al_runs = [s for s in summaries if s["method"] == "aug_lag" and not s.get("per_layer")]
    pd_runs = [s for s in summaries if s["method"] == "primal_dual"]
    if al_runs and pd_runs:
        # Match a common radius
        pd_radii = {s["radius"] for s in pd_runs}
        shared = sorted(r for r in {s["radius"] for s in al_runs} if r in pd_radii)
        if shared:
            r_target = shared[len(shared) // 2]
            al_ex = next(s for s in al_runs if s["radius"] == r_target)
            pd_ex = next(s for s in pd_runs if s["radius"] == r_target)
            al_o = [h for h in al_ex.get("history", []) if h.get("outer_update")]
            pd_o = [h for h in pd_ex.get("history", []) if h.get("outer_update")]
            if al_o and pd_o:
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.6, 5.2), sharex=True)
                ax1.plot(
                    range(1, len(al_o) + 1),
                    [float(np.mean(list(h["mus"].values()))) for h in al_o],
                    "o-",
                    label="Augmented Lagrangian",
                )
                ax1.plot(
                    range(1, len(pd_o) + 1),
                    [float(np.mean(list(h["mus"].values()))) for h in pd_o],
                    "x--",
                    label="Plain Primal-Dual",
                )
                ax1.set_ylabel(r"Multiplier $\mu$")
                ax1.set_title(rf"H2: Multiplier Stability ($r={r_target:.2f}$)")
                ax1.legend()
                ax1.grid(alpha=0.25)

                ax2.plot(
                    range(1, len(al_o) + 1),
                    [float(np.mean(list(h["group_g"].values()))) for h in al_o],
                    "o-",
                    label="Augmented Lagrangian",
                )
                ax2.plot(
                    range(1, len(pd_o) + 1),
                    [float(np.mean(list(h["group_g"].values()))) for h in pd_o],
                    "x--",
                    label="Plain Primal-Dual",
                )
                ax2.axhline(0.0, color="k", ls=":")
                ax2.set_xlabel("Outer iteration")
                ax2.set_ylabel(r"Constraint violation $g(\theta)$")
                ax2.grid(alpha=0.25)
                fig.tight_layout()
                p3 = out_path / "lm_oscillation_h2.png"
                fig.savefig(p3)
                plt.close(fig)
                created.append(p3)

    return created
