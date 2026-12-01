"""Convex sanity study on L2-regularized logistic regression."""

from constrained_ft.convex.problem import LogisticRegressionProblem, make_shifted_logistic_problem
from constrained_ft.convex.solvers import (
    solve_aug_lag,
    solve_exact_constrained,
    solve_l2_sp,
    solve_nonsquared_penalty,
    solve_primal_dual,
    solve_projected_gd,
)
from constrained_ft.convex.study import run_convex_study

__all__ = [
    "LogisticRegressionProblem",
    "make_shifted_logistic_problem",
    "solve_exact_constrained",
    "solve_l2_sp",
    "solve_nonsquared_penalty",
    "solve_projected_gd",
    "solve_aug_lag",
    "solve_primal_dual",
    "run_convex_study",
]
