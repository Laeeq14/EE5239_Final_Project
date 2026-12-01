"""Optimization solvers for the convex logistic regression sanity study."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import minimize

from constrained_ft.convex.problem import LogisticRegressionProblem


@dataclass
class ConvexSolveResult:
    theta: np.ndarray
    task_loss: float
    pretrain_loss: float
    drift: float
    mu: float = 0.0
    steps: int = 0
    history: list[dict[str, float]] = field(default_factory=list)


def solve_unconstrained(problem: LogisticRegressionProblem) -> ConvexSolveResult:
    """Find the high-precision unconstrained minimizer of L_task."""
    res = minimize(
        fun=problem.task_loss_and_grad,
        x0=problem.theta0.copy(),
        jac=True,
        method="BFGS",
        options={"gtol": 1e-8, "maxiter": 2000},
    )
    if not res.success and np.linalg.norm(res.jac) > 1e-6:
        raise RuntimeError(f"Unconstrained BFGS failed: {res.message}")
    theta = res.x
    return ConvexSolveResult(
        theta=theta,
        task_loss=problem.task_loss(theta),
        pretrain_loss=problem.pretrain_loss(theta),
        drift=problem.drift(theta),
        mu=0.0,
        steps=int(res.nit),
    )


def solve_l2_sp(
    problem: LogisticRegressionProblem,
    lam: float,
    x0: np.ndarray | None = None,
) -> ConvexSolveResult:
    """Minimize L_task(theta) + (lam / 2) * ||theta - theta0||_2^2."""

    def obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        loss, grad = problem.task_loss_and_grad(theta)
        diff = theta - problem.theta0
        return loss + 0.5 * lam * float(np.dot(diff, diff)), grad + lam * diff

    init = problem.theta0.copy() if x0 is None else x0.copy()
    res = minimize(
        fun=obj_and_grad,
        x0=init,
        jac=True,
        method="BFGS",
        options={"gtol": 1e-8, "maxiter": 2000},
    )
    if not res.success and np.linalg.norm(res.jac) > 1e-6:
        raise RuntimeError(f"L2-SP BFGS failed: {res.message}")
    theta = res.x
    return ConvexSolveResult(
        theta=theta,
        task_loss=problem.task_loss(theta),
        pretrain_loss=problem.pretrain_loss(theta),
        drift=problem.drift(theta),
        mu=lam * problem.drift(theta),
        steps=int(res.nit),
    )


def solve_nonsquared_penalty(
    problem: LogisticRegressionProblem,
    lam_ns: float,
    eps: float = 1e-12,
) -> ConvexSolveResult:
    """Minimize L_task(theta) + lam_ns * sqrt(||theta - theta0||_2^2 + eps^2)."""

    def obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        loss, grad = problem.task_loss_and_grad(theta)
        diff = theta - problem.theta0
        norm_eps = float(np.sqrt(np.dot(diff, diff) + eps * eps))
        return loss + lam_ns * norm_eps, grad + lam_ns * (diff / norm_eps)

    res = minimize(
        fun=obj_and_grad,
        x0=problem.theta0.copy(),
        jac=True,
        method="BFGS",
        options={"gtol": 1e-8, "maxiter": 3000},
    )
    if not res.success and np.linalg.norm(res.jac) > 1e-5:
        raise RuntimeError(f"Non-squared penalty solve failed: {res.message}")
    theta = res.x
    return ConvexSolveResult(
        theta=theta,
        task_loss=problem.task_loss(theta),
        pretrain_loss=problem.pretrain_loss(theta),
        drift=problem.drift(theta),
        mu=lam_ns,
        steps=int(res.nit),
    )


def solve_exact_constrained(
    problem: LogisticRegressionProblem,
    r: float,
    tol: float = 1e-11,
) -> ConvexSolveResult:
    """Compute high-precision L*(r) and exact KKT multiplier mu* = lambda * r.

    By strong convexity, when ||theta_unc - theta0||_2 > r, the constraint is active
    and KKT stationarity gives grad L_task(theta) + lambda*(theta - theta0) = 0 with
    lambda = mu* / r > 0. Bisecting on log(lambda) yields machine-precision L*(r) and mu*.
    """
    unc = solve_unconstrained(problem)
    if r <= 0.0:
        theta = problem.theta0.copy()
        _, grad0 = problem.task_loss_and_grad(theta)
        return ConvexSolveResult(
            theta=theta,
            task_loss=problem.task_loss(theta),
            pretrain_loss=problem.pretrain_loss(theta),
            drift=0.0,
            mu=float(np.linalg.norm(grad0)),
            steps=unc.steps,
        )

    if unc.drift <= r:
        return ConvexSolveResult(
            theta=unc.theta,
            task_loss=unc.task_loss,
            pretrain_loss=unc.pretrain_loss,
            drift=unc.drift,
            mu=0.0,
            steps=unc.steps,
        )

    # Bracket log(lam) so that drift(lam_low) > r > drift(lam_high)
    log_lo, log_hi = -20.0, 20.0
    while solve_l2_sp(problem, np.exp(log_lo)).drift < r:
        log_lo -= 5.0
    while solve_l2_sp(problem, np.exp(log_hi)).drift > r:
        log_hi += 5.0

    best = unc
    total_steps = unc.steps
    for _ in range(100):
        log_mid = 0.5 * (log_lo + log_hi)
        lam = float(np.exp(log_mid))
        cand = solve_l2_sp(problem, lam, x0=best.theta if best is not unc else None)
        total_steps += cand.steps
        best = cand
        if abs(cand.drift - r) <= tol:
            break
        if cand.drift > r:
            log_lo = log_mid
        else:
            log_hi = log_mid

    lam_star = float(np.exp(0.5 * (log_lo + log_hi)))
    mu_star = lam_star * r
    return ConvexSolveResult(
        theta=best.theta,
        task_loss=best.task_loss,
        pretrain_loss=best.pretrain_loss,
        drift=best.drift,
        mu=mu_star,
        steps=total_steps,
    )


def solve_projected_gd(
    problem: LogisticRegressionProblem,
    r: float,
    lr: float = 0.2,
    momentum: float = 0.9,
    max_steps: int = 800,
) -> ConvexSolveResult:
    """Projected gradient descent with momentum onto B_2(theta0, r)."""
    theta = problem.theta0.copy()
    v = np.zeros_like(theta)
    history: list[dict[str, float]] = []

    for step in range(1, max_steps + 1):
        loss, grad = problem.task_loss_and_grad(theta)
        v = momentum * v + grad
        theta = theta - lr * v
        diff = theta - problem.theta0
        dist = float(np.linalg.norm(diff))
        if dist > r and dist > 0.0:
            theta = problem.theta0 + diff * (r / dist)

        if step % 20 == 0 or step == max_steps:
            history.append(
                {
                    "step": float(step),
                    "task_loss": problem.task_loss(theta),
                    "pretrain_loss": problem.pretrain_loss(theta),
                    "drift": problem.drift(theta),
                    "g": problem.constraint(theta, r),
                }
            )

    return ConvexSolveResult(
        theta=theta,
        task_loss=problem.task_loss(theta),
        pretrain_loss=problem.pretrain_loss(theta),
        drift=problem.drift(theta),
        mu=0.0,
        steps=max_steps,
        history=history,
    )


def _al_obj_and_grad(
    problem: LogisticRegressionProblem,
    theta: np.ndarray,
    r: float,
    mu: float,
    c: float,
    norm_eps: float = 1e-12,
) -> tuple[float, np.ndarray]:
    """Augmented Lagrangian objective and gradient.

    L_c(theta, mu) = L_task(theta) + (1 / (2c)) * (max{0, mu + c * g(theta)}^2 - mu^2)
    """
    task_loss, task_grad = problem.task_loss_and_grad(theta)
    diff = theta - problem.theta0
    dist_sq = float(np.dot(diff, diff))
    dist = float(np.sqrt(dist_sq + norm_eps * norm_eps)) - norm_eps
    g = dist - r

    pos = max(0.0, mu + c * g)
    al_penalty = (pos * pos - mu * mu) / (2.0 * c)
    if pos > 0.0 and dist_sq > 0.0:
        unit = diff / float(np.sqrt(dist_sq + norm_eps * norm_eps))
        al_grad = task_grad + pos * unit
    else:
        al_grad = task_grad
    return task_loss + al_penalty, al_grad


def solve_aug_lag(
    problem: LogisticRegressionProblem,
    r: float,
    c: float = 5.0,
    c_growth: float = 1.2,
    c_max: float = 1e4,
    outer_iters: int = 30,
    inner_steps: int = 50,
    inner_method: str = "lbfgs",
    lr: float = 0.2,
    mu_init: float = 0.0,
    norm_eps: float = 1e-12,
) -> ConvexSolveResult:
    """Method of Multipliers (Augmented Lagrangian) solver."""
    theta = problem.theta0.copy()
    mu = float(mu_init)
    c_curr = float(c)
    total_steps = 0
    history: list[dict[str, float]] = []

    for outer in range(1, outer_iters + 1):
        if inner_method == "lbfgs":
            res = minimize(
                fun=lambda th: _al_obj_and_grad(problem, th, r, mu, c_curr, norm_eps),
                x0=theta,
                jac=True,
                method="BFGS",
                options={"gtol": 1e-9, "maxiter": inner_steps},
            )
            theta = res.x
            total_steps += max(1, int(res.nit))
        elif inner_method == "gd":
            for _ in range(inner_steps):
                _, grad = _al_obj_and_grad(problem, theta, r, mu, c_curr, norm_eps)
                theta = theta - lr * grad
                total_steps += 1
        else:
            raise ValueError(f"Unknown inner_method: {inner_method}")

        g = problem.constraint(theta, r)
        mu = max(0.0, mu + c_curr * g)
        c_curr = min(c_max, c_curr * c_growth)

        history.append(
            {
                "outer_iter": float(outer),
                "step": float(total_steps),
                "mu": float(mu),
                "c": float(c_curr),
                "g": float(g),
                "drift": problem.drift(theta),
                "task_loss": problem.task_loss(theta),
                "pretrain_loss": problem.pretrain_loss(theta),
            }
        )

    return ConvexSolveResult(
        theta=theta,
        task_loss=problem.task_loss(theta),
        pretrain_loss=problem.pretrain_loss(theta),
        drift=problem.drift(theta),
        mu=float(mu),
        steps=total_steps,
        history=history,
    )


def solve_primal_dual(
    problem: LogisticRegressionProblem,
    r: float,
    dual_lr: float = 5.0,
    outer_iters: int = 30,
    inner_steps: int = 50,
    lr: float = 0.2,
    mu_init: float = 0.0,
    norm_eps: float = 1e-12,
) -> ConvexSolveResult:
    """Plain primal-dual ablation (no augmented quadratic term) showing oscillation."""
    theta = problem.theta0.copy()
    mu = float(mu_init)
    total_steps = 0
    history: list[dict[str, float]] = []

    for outer in range(1, outer_iters + 1):
        for _ in range(inner_steps):
            _, task_grad = problem.task_loss_and_grad(theta)
            diff = theta - problem.theta0
            dist_sq = float(np.dot(diff, diff))
            if mu > 0.0 and dist_sq > 0.0:
                unit = diff / float(np.sqrt(dist_sq + norm_eps * norm_eps))
                grad = task_grad + mu * unit
            else:
                grad = task_grad
            theta = theta - lr * grad
            total_steps += 1

        g = problem.constraint(theta, r)
        mu = max(0.0, mu + dual_lr * g)
        history.append(
            {
                "outer_iter": float(outer),
                "step": float(total_steps),
                "mu": float(mu),
                "g": float(g),
                "drift": problem.drift(theta),
                "task_loss": problem.task_loss(theta),
                "pretrain_loss": problem.pretrain_loss(theta),
            }
        )

    return ConvexSolveResult(
        theta=theta,
        task_loss=problem.task_loss(theta),
        pretrain_loss=problem.pretrain_loss(theta),
        drift=problem.drift(theta),
        mu=float(mu),
        steps=total_steps,
        history=history,
    )
