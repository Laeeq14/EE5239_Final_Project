"""L2-regularized logistic regression problem with pretrained anchor theta_0."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize


def _logistic_loss_and_grad(
    theta: np.ndarray,
    X: np.ndarray,
    y_pm1: np.ndarray,
    reg: float,
) -> tuple[float, np.ndarray]:
    """Compute average logistic loss + (reg/2)*||theta||^2 and its gradient.

    Args:
        theta: Parameter vector of shape (d,).
        X: Feature matrix of shape (n, d).
        y_pm1: Labels in {-1, +1} of shape (n,).
        reg: L2 regularization coefficient (>0 ensures strong convexity).
    """
    margins = y_pm1 * (X @ theta)
    # Numerically stable log(1 + exp(-margin)) = logaddexp(0, -margin)
    losses = np.logaddexp(0.0, -margins)
    loss = float(np.mean(losses) + 0.5 * reg * np.dot(theta, theta))

    # d/d(margin) log(1 + exp(-margin)) = -sigmoid(-margin)
    probs = 1.0 / (1.0 + np.exp(np.clip(margins, -500.0, 500.0)))
    grad = -(X.T @ (y_pm1 * probs)) / X.shape[0] + reg * theta
    return loss, grad


@dataclass
class LogisticRegressionProblem:
    """Convex adaptation problem with pretrained theta_0 and forgetting split.

    Objective:
        min_theta L_task(theta)  s.t.  g(theta) = ||theta - theta_0||_2 - r <= 0
    """

    X_task: np.ndarray
    y_task: np.ndarray  # in {-1, +1}
    X_pre: np.ndarray
    y_pre: np.ndarray   # in {-1, +1}
    theta0: np.ndarray
    reg: float = 1e-2

    @property
    def dim(self) -> int:
        return int(self.theta0.shape[0])

    def task_loss_and_grad(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        return _logistic_loss_and_grad(theta, self.X_task, self.y_task, self.reg)

    def task_loss(self, theta: np.ndarray) -> float:
        loss, _ = self.task_loss_and_grad(theta)
        return loss

    def pretrain_loss(self, theta: np.ndarray) -> float:
        """Forgetting metric: logistic loss evaluated on the pretraining distribution."""
        loss, _ = _logistic_loss_and_grad(theta, self.X_pre, self.y_pre, self.reg)
        return loss

    def drift(self, theta: np.ndarray) -> float:
        return float(np.linalg.norm(theta - self.theta0))

    def constraint(self, theta: np.ndarray, r: float) -> float:
        return self.drift(theta) - r


def make_shifted_logistic_problem(
    n_pre: int = 800,
    n_task: int = 800,
    dim: int = 40,
    reg: float = 1e-2,
    shift_scale: float = 1.5,
    seed: int = 42,
) -> LogisticRegressionProblem:
    """Construct a strongly convex logistic regression adaptation problem.

    Pretraining finds theta_0 as the exact minimizer on (X_pre, y_pre).
    The adaptation task uses a shifted ground-truth hyperplane so theta_task^* != theta_0
    and moving toward theta_task^* measurably increases L_pre(theta).
    """
    rng = np.random.default_rng(seed)

    w_pre_true = rng.normal(0.0, 1.0, size=dim)
    w_pre_true /= np.linalg.norm(w_pre_true)
    w_shift = rng.normal(0.0, 1.0, size=dim)
    w_shift /= np.linalg.norm(w_shift)
    w_task_true = w_pre_true + shift_scale * w_shift

    X_pre = rng.normal(0.0, 1.0, size=(n_pre, dim)) / np.sqrt(dim) * 3.0
    logits_pre = X_pre @ w_pre_true * 2.0
    p_pre = 1.0 / (1.0 + np.exp(-logits_pre))
    y_pre = np.where(rng.uniform(size=n_pre) < p_pre, 1.0, -1.0)

    X_task = rng.normal(0.0, 1.0, size=(n_task, dim)) / np.sqrt(dim) * 3.0
    logits_task = X_task @ w_task_true * 2.0
    p_task = 1.0 / (1.0 + np.exp(-logits_task))
    y_task = np.where(rng.uniform(size=n_task) < p_task, 1.0, -1.0)

    res = minimize(
        fun=lambda th: _logistic_loss_and_grad(th, X_pre, y_pre, reg),
        x0=np.zeros(dim),
        jac=True,
        method="BFGS",
        options={"gtol": 1e-8, "maxiter": 1000},
    )
    if not res.success and np.linalg.norm(res.jac) > 1e-6:
        raise RuntimeError(f"Failed to compute theta0: {res.message}")

    return LogisticRegressionProblem(
        X_task=X_task,
        y_task=y_task,
        X_pre=X_pre,
        y_pre=y_pre,
        theta0=res.x.copy(),
        reg=reg,
    )
