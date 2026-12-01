"""End-to-end convex sanity study verification and plotting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from constrained_ft.convex.problem import make_shifted_logistic_problem
from constrained_ft.convex.solvers import (
    solve_aug_lag,
    solve_exact_constrained,
    solve_l2_sp,
    solve_nonsquared_penalty,
    solve_primal_dual,
    solve_projected_gd,
    solve_unconstrained,
)


def _finite_diff_neg_dL_dr(radii: np.ndarray, losses: np.ndarray) -> np.ndarray:
    """Compute -dL*/dr via finite differences (central interior, one-sided endpoints)."""
    n = len(radii)
    deriv = np.zeros(n, dtype=float)
    for i in range(n):
        if i == 0:
            deriv[i] = -(losses[1] - losses[0]) / (radii[1] - radii[0])
        elif i == n - 1:
            deriv[i] = -(losses[-1] - losses[-2]) / (radii[-1] - radii[-2])
        else:
            # Uneven-grid 3-point Lagrange derivative formula
            h0 = radii[i] - radii[i - 1]
            h1 = radii[i + 1] - radii[i]
            d = (
                -h1 / (h0 * (h0 + h1)) * losses[i - 1]
                + (h1 - h0) / (h0 * h1) * losses[i]
                + h0 / (h1 * (h0 + h1)) * losses[i + 1]
            )
            deriv[i] = -d
    return deriv


def run_convex_study(
    out_dir: str | Path = "outputs/convex_study",
    seed: int = 42,
    radii_fractions: tuple[float, ...] = (0.10, 0.25, 0.40, 0.55, 0.70, 0.85, 1.00, 1.15, 1.35),
) -> dict[str, Any]:
    """Run the full convex sanity study and save tables and plots."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    problem = make_shifted_logistic_problem(seed=seed)
    unc = solve_unconstrained(problem)
    D = unc.drift

    radii = np.array([f * D for f in radii_fractions], dtype=float)
    rows: list[dict[str, float]] = []

    delta = 1e-4 * D
    for frac, r in zip(radii_fractions, radii):
        exact = solve_exact_constrained(problem, r)
        # Fine-step central finite difference for exact slope check
        exact_plus = solve_exact_constrained(problem, r + delta)
        exact_minus = solve_exact_constrained(problem, max(1e-8, r - delta))
        fine_neg_dL_dr = -(exact_plus.task_loss - exact_minus.task_loss) / (
            (r + delta) - max(1e-8, r - delta)
        )

        al = solve_aug_lag(
            problem,
            r,
            c=5.0,
            c_growth=1.2,
            outer_iters=40,
            inner_steps=100,
            inner_method="lbfgs",
        )
        proj = solve_projected_gd(problem, r, lr=0.2, momentum=0.9, max_steps=1000)

        # L2-SP equivalence checks at active radii
        lam_correct = al.mu / r if r > 0 else 0.0
        lam_wrong = al.mu
        l2_correct = solve_l2_sp(problem, lam_correct)
        l2_wrong = solve_l2_sp(problem, lam_wrong)
        ns_match = solve_nonsquared_penalty(problem, al.mu)

        rows.append(
            {
                "fraction": float(frac),
                "radius": float(r),
                "exact_task_loss": exact.task_loss,
                "exact_pretrain_loss": exact.pretrain_loss,
                "exact_mu": exact.mu,
                "fine_neg_dL_dr": float(fine_neg_dL_dr),
                "al_task_loss": al.task_loss,
                "al_pretrain_loss": al.pretrain_loss,
                "al_drift": al.drift,
                "al_mu": al.mu,
                "al_theta_err": float(np.linalg.norm(al.theta - exact.theta)),
                "proj_task_loss": proj.task_loss,
                "proj_pretrain_loss": proj.pretrain_loss,
                "proj_drift": proj.drift,
                "proj_theta_err": float(np.linalg.norm(proj.theta - exact.theta)),
                "l2_correct_lam": float(lam_correct),
                "l2_correct_drift": l2_correct.drift,
                "l2_correct_theta_err": float(np.linalg.norm(l2_correct.theta - exact.theta)),
                "l2_wrong_lam": float(lam_wrong),
                "l2_wrong_drift": l2_wrong.drift,
                "l2_wrong_theta_err": float(np.linalg.norm(l2_wrong.theta - exact.theta)),
                "nonsq_drift": ns_match.drift,
                "nonsq_theta_err": float(np.linalg.norm(ns_match.theta - exact.theta)),
            }
        )

    df = pd.DataFrame(rows)
    df["coarse_neg_dL_dr"] = _finite_diff_neg_dL_dr(
        df["radius"].to_numpy(), df["al_task_loss"].to_numpy()
    )
    df.to_csv(out_path / "convex_sweep.csv", index=False)

    # H2 oscillation check: fixed-budget GD inner solver with aug_lag vs plain primal-dual
    r_mid = 0.50 * D
    exact_mid = solve_exact_constrained(problem, r_mid)
    al_gd = solve_aug_lag(
        problem,
        r_mid,
        c=8.0,
        c_growth=1.0,
        outer_iters=60,
        inner_steps=25,
        inner_method="gd",
        lr=0.15,
    )
    pd_gd = solve_primal_dual(
        problem,
        r_mid,
        dual_lr=8.0,
        outer_iters=60,
        inner_steps=25,
        lr=0.15,
    )
    pd.DataFrame(al_gd.history).to_csv(out_path / "aug_lag_trajectory.csv", index=False)
    pd.DataFrame(pd_gd.history).to_csv(out_path / "primal_dual_trajectory.csv", index=False)

    _make_plots(out_path, df, al_gd.history, pd_gd.history, exact_mid.mu, D)

    active_mask = df["fraction"] < 0.99
    max_mu_err = float(np.max(np.abs(df.loc[active_mask, "al_mu"] - df.loc[active_mask, "fine_neg_dL_dr"])))
    max_l2_correct_err = float(np.max(df.loc[active_mask, "l2_correct_theta_err"]))
    max_l2_wrong_err = float(np.max(df.loc[active_mask, "l2_wrong_theta_err"]))
    max_nonsq_err = float(np.max(df.loc[active_mask, "nonsq_theta_err"]))

    summary = {
        "seed": seed,
        "unconstrained_drift_D": float(D),
        "unconstrained_task_loss": float(unc.task_loss),
        "unconstrained_pretrain_loss": float(unc.pretrain_loss),
        "pretrain_loss_at_theta0": float(problem.pretrain_loss(problem.theta0)),
        "max_active_mu_vs_neg_dL_dr_error": max_mu_err,
        "max_active_l2_sp_lam_mu_over_r_theta_err": max_l2_correct_err,
        "max_active_l2_sp_lam_mu_theta_err": max_l2_wrong_err,
        "max_active_nonsquared_lam_mu_theta_err": max_nonsq_err,
        "nonbinding_max_mu": float(np.max(df.loc[df["fraction"] > 1.0, "al_mu"])),
        "h2_mid_radius": float(r_mid),
        "h2_exact_mu": float(exact_mid.mu),
        "h2_al_final_mu": float(al_gd.mu),
        "h2_pd_final_mu": float(pd_gd.mu),
        "h2_al_mu_std_last20": float(np.std([h["mu"] for h in al_gd.history[-20:]])),
        "h2_pd_mu_std_last20": float(np.std([h["mu"] for h in pd_gd.history[-20:]])),
    }
    (out_path / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _make_plots(
    out_path: Path,
    df: pd.DataFrame,
    al_hist: list[dict[str, float]],
    pd_hist: list[dict[str, float]],
    exact_mid_mu: float,
    D: float,
) -> None:
    plt.rcParams.update({"figure.dpi": 150, "font.size": 10})

    # 1. Sensitivity plot: mu* vs -dL*/dr
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(df["radius"], df["fine_neg_dL_dr"], "k-", lw=2, label=r"$-dL^*/dr$ (fine FD)")
    ax.plot(df["radius"], df["coarse_neg_dL_dr"], "s--", ms=5, alpha=0.8, label=r"$-dL^*/dr$ (9-pt grid FD)")
    ax.plot(df["radius"], df["al_mu"], "o", ms=7, label=r"Method of Multipliers $\mu^*$")
    ax.axvline(D, color="gray", ls=":", label=rf"Unconstrained drift $D={D:.2f}$")
    ax.set_xlabel("Drift radius $r$")
    ax.set_ylabel(r"Multiplier / sensitivity ($\mu^* = -dL^*/dr$)")
    ax.set_title("Convex Sanity Study: Sensitivity Theorem Verification")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path / "convex_sensitivity.png")
    plt.close(fig)

    # 2. Task loss vs forgetting tradeoff
    fig, ax1 = plt.subplots(figsize=(6.5, 4.2))
    ax2 = ax1.twinx()
    l1 = ax1.plot(df["radius"], df["al_task_loss"], "o-", color="tab:blue", label="Task loss $L_{task}$ (AL)")
    l2 = ax1.plot(df["radius"], df["proj_task_loss"], "x--", color="tab:cyan", label="Task loss $L_{task}$ (Proj-GD)")
    l3 = ax2.plot(df["radius"], df["al_pretrain_loss"], "s-", color="tab:red", label="Forgetting $L_{pre}$ (AL)")
    ax1.axvline(D, color="gray", ls=":")
    ax1.set_xlabel("Drift radius $r$")
    ax1.set_ylabel("Task loss $L_{task}$", color="tab:blue")
    ax2.set_ylabel("Pretrain loss $L_{pre}$ (forgetting)", color="tab:red")
    lines = l1 + l2 + l3
    ax1.legend(lines, [l.get_label() for l in lines], loc="center right")
    ax1.set_title("Convex Tradeoff: Task Loss vs. Forgetting Across Radii")
    ax1.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path / "convex_tradeoff.png")
    plt.close(fig)

    # 3. L2-SP equivalence: lambda = mu*/r vs lambda = mu*
    active = df[df["fraction"] < 0.99]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(active["radius"], active["radius"], "k--", label="Target radius $r$")
    ax.plot(active["radius"], active["l2_correct_drift"], "o-", label=r"L2-SP with $\lambda = \mu^*/r$")
    ax.plot(active["radius"], active["l2_wrong_drift"], "^-", label=r"L2-SP with $\lambda = \mu^*$ (mismatched)")
    ax.plot(active["radius"], active["nonsq_drift"], "s:", label=r"Non-squared penalty $\lambda_{ns} = \mu^*$")
    ax.set_xlabel("Target drift radius $r$")
    ax.set_ylabel(r"Achieved drift $\|\theta - \theta_0\|_2$")
    ax.set_title(r"L2-SP Equivalence: $\lambda = \mu^*/r$ vs. $\lambda = \mu^*$")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path / "convex_l2sp_equivalence.png")
    plt.close(fig)

    # 4. H2 oscillation: Augmented Lagrangian vs plain Primal-Dual
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.8, 5.5), sharex=True)
    al_df = pd.DataFrame(al_hist)
    pd_df = pd.DataFrame(pd_hist)
    ax1.plot(al_df["outer_iter"], al_df["mu"], "o-", ms=3.5, label="Augmented Lagrangian")
    ax1.plot(pd_df["outer_iter"], pd_df["mu"], "x--", ms=4, label="Plain Primal-Dual")
    ax1.axhline(exact_mid_mu, color="k", ls=":", label=rf"Exact $\mu^*={exact_mid_mu:.3f}$")
    ax1.set_ylabel(r"Multiplier $\mu$")
    ax1.set_title(r"H2 Stability: Augmented Lagrangian vs. Plain Primal-Dual ($r = 0.5 D$)")
    ax1.legend()
    ax1.grid(alpha=0.25)

    ax2.plot(al_df["outer_iter"], al_df["g"], "o-", ms=3.5, label="Augmented Lagrangian")
    ax2.plot(pd_df["outer_iter"], pd_df["g"], "x--", ms=4, label="Plain Primal-Dual")
    ax2.axhline(0.0, color="k", ls=":")
    ax2.set_xlabel("Outer iteration")
    ax2.set_ylabel(r"Constraint violation $g(\theta) = \|\theta - \theta_0\|_2 - r$")
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path / "convex_oscillation.png")
    plt.close(fig)
