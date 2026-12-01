"""Tests verifying analytical constraint gradients match PyTorch autograd and projections."""

import math
import torch
import torch.nn as nn

from constrained_ft.lm.constraints import ReferenceAnchor


class _TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.h = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8)])
        self.lm_head = nn.Linear(8, 4)

    def forward(self, x):
        for blk in self.h:
            x = torch.relu(blk(x))
        return self.lm_head(x)


def _perturbation_model():
    torch.manual_seed(0)
    m = _TinyNet()
    anchor = ReferenceAnchor(m, per_layer=False, norm_eps=1e-8)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.2 * torch.randn_like(p))
    return m, anchor


def test_aug_lag_grad_matches_autograd():
    m, anchor = _perturbation_model()
    r = 0.3
    c = 2.5
    mus = {"global": 0.4}

    # Autograd reference
    theta_vec = [p.clone().detach().requires_grad_(True) for p in m.parameters()]
    ref_vec = [anchor.theta0[name] for name, _ in m.named_parameters()]
    sq = sum(torch.sum((p - r0) ** 2) for p, r0 in zip(theta_vec, ref_vec))
    dist = torch.sqrt(sq + anchor.norm_eps ** 2) - anchor.norm_eps
    g = dist - r
    al_loss_ref = (torch.clamp(mus["global"] + c * g, min=0.0) ** 2 - mus["global"] ** 2) / (2.0 * c)
    al_loss_ref.backward()

    # Analytical grad
    for p in m.parameters():
        p.grad = torch.zeros_like(p)
    al_loss_got, _, _ = anchor.add_aug_lag_grad_(m, r, mus, c)

    assert math.isclose(al_loss_got, float(al_loss_ref.item()), rel_tol=1e-5, abs_tol=1e-6)
    for p, p_ref in zip(m.parameters(), theta_vec):
        assert torch.allclose(p.grad, p_ref.grad, atol=1e-5, rtol=1e-4)


def test_l2_sp_and_primal_dual_grads_match_autograd():
    m, anchor = _perturbation_model()
    lam = 0.05
    r = 0.2
    mus = {"global": 0.7}

    # L2-SP
    for p in m.parameters():
        p.grad = torch.zeros_like(p)
    l2_val = anchor.add_l2_sp_grad_(m, lam)
    ref_sq = sum(torch.sum((p.detach() - anchor.theta0[n]) ** 2).item() for n, p in m.named_parameters())
    assert math.isclose(l2_val, 0.5 * lam * ref_sq, rel_tol=1e-5)
    for n, p in m.named_parameters():
        assert torch.allclose(p.grad, lam * (p.detach() - anchor.theta0[n]), atol=1e-6)

    # Primal-Dual
    theta_vec = [p.clone().detach().requires_grad_(True) for p in m.parameters()]
    ref_vec = [anchor.theta0[n] for n, _ in m.named_parameters()]
    sq = sum(torch.sum((p - r0) ** 2) for p, r0 in zip(theta_vec, ref_vec))
    dist = torch.sqrt(sq + anchor.norm_eps ** 2) - anchor.norm_eps
    pd_ref = mus["global"] * (dist - r)
    pd_ref.backward()

    for p in m.parameters():
        p.grad = torch.zeros_like(p)
    pd_val, _, _ = anchor.add_primal_dual_grad_(m, r, mus)
    assert math.isclose(pd_val, float(pd_ref.item()), rel_tol=1e-5, abs_tol=1e-6)
    for p, p_ref in zip(m.parameters(), theta_vec):
        assert torch.allclose(p.grad, p_ref.grad, atol=1e-5, rtol=1e-4)


def test_global_and_per_layer_projection():
    torch.manual_seed(1)
    m = _TinyNet()
    anchor = ReferenceAnchor(m, per_layer=True)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(2.0 * torch.randn_like(p))
    r = 0.5
    grp_drifts = anchor.project_(m, r)
    radii = anchor.target_radii(r)
    for grp, d in grp_drifts.items():
        assert d <= radii[grp] + 1e-5
    _, global_drift = anchor.compute_group_drifts(m)
    assert global_drift <= r + 1e-4
