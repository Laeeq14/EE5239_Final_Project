"""Tests for the convex logistic regression sanity study."""

from pathlib import Path
import numpy as np

from constrained_ft.convex.problem import make_shifted_logistic_problem
from constrained_ft.convex.solvers import (
    solve_aug_lag,
    solve_exact_constrained,
    solve_l2_sp,
    solve_nonsquared_penalty,
    solve_primal_dual,
    solve_unconstrained,
)
from constrained_ft.convex.study import run_convex_study


def test_convex_kkt_sensitivity_and_l2sp_equivalence():
    prob = make_shifted_logistic_problem(seed=7)
    unc = solve_unconstrained(prob)
    r = 0.5 * unc.drift

    exact = solve_exact_constrained(prob, r)
    al = solve_aug_lag(prob, r, c=5.0, c_growth=1.2, outer_iters=40, inner_steps=100, inner_method="lbfgs")

    # Sensitivity theorem: mu* matches exact KKT multiplier and finite difference -dL*/dr
    delta = 1e-4 * unc.drift
    exact_p = solve_exact_constrained(prob, r + delta)
    exact_m = solve_exact_constrained(prob, r - delta)
    neg_dL_dr = -(exact_p.task_loss - exact_m.task_loss) / (2.0 * delta)

    assert abs(al.mu - exact.mu) < 1e-3
    assert abs(al.mu - neg_dL_dr) < 1e-3
    assert np.linalg.norm(al.theta - exact.theta) < 1e-3

    # L2-SP equivalence: squared penalty matches at lambda = mu*/r, NOT lambda = mu*
    l2_match = solve_l2_sp(prob, al.mu / r)
    l2_mismatch = solve_l2_sp(prob, al.mu)
    ns_match = solve_nonsquared_penalty(prob, al.mu)

    assert np.linalg.norm(l2_match.theta - exact.theta) < 1e-3
    assert np.linalg.norm(ns_match.theta - exact.theta) < 1e-3
    assert np.linalg.norm(l2_mismatch.theta - exact.theta) > 1e-2


def test_convex_nonbinding_and_h2_damping():
    prob = make_shifted_logistic_problem(seed=11)
    unc = solve_unconstrained(prob)

    al_nb = solve_aug_lag(prob, 1.3 * unc.drift, inner_method="lbfgs")
    assert al_nb.mu == 0.0

    r_mid = 0.5 * unc.drift
    al_gd = solve_aug_lag(prob, r_mid, c=8.0, c_growth=1.0, outer_iters=60, inner_steps=25, inner_method="gd", lr=0.15)
    pd_gd = solve_primal_dual(prob, r_mid, dual_lr=8.0, outer_iters=60, inner_steps=25, lr=0.15)

    al_std = np.std([h["mu"] for h in al_gd.history[-20:]])
    pd_std = np.std([h["mu"] for h in pd_gd.history[-20:]])
    assert al_std < pd_std


def test_run_convex_study_outputs(tmp_path: Path):
    summary = run_convex_study(out_dir=tmp_path, seed=42)
    assert summary["max_active_mu_vs_neg_dL_dr_error"] < 1e-2
    assert summary["max_active_l2_sp_lam_mu_over_r_theta_err"] < 1e-2
    assert summary["nonbinding_max_mu"] == 0.0
    assert (tmp_path / "convex_sweep.csv").exists()
    assert (tmp_path / "convex_sensitivity.png").exists()
