"""jacobian="forward" vs "inverse": two writings of one rotation identity.

The MeanFlow rotation identity is  J(A_st) . dA_st/dt = omega_t.  We solve it
two ways (both with J on a DETACHED A_st):

    forward  residual   r_f = J . dA_st/dt - omega_t
    inverse  residual   r_i = A_avg - (J^{-1} omega_t - (t-s) dA_avg/dt)
                            = dA_st/dt - J^{-1} omega_t

Since dA_st/dt = A_avg + (t-s) dA_avg/dt, a one-line factoring gives the exact
relation  r_f = J . r_i.  Hence:

  * same zero set (both vanish exactly at the optimum),
  * off-optimum  L_forward = r_i^T (J^T J) r_i  = metric-weighted L_inverse,
  * both catch a swapped Jacobian.

Also checked: the inverse form's target is fully stop-gradient yet the loss
still has a gradient (it flows through the prediction A_avg) -- the whole point
of the target form over the "bury the prediction in sg" residual, which would
zero the gradient.

Run: python tests/test_spatial_meanflow_jacobian_forms.py   (or pytest -q)
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from se3meanflow.loss.spatial_meanflow_se3_loss import SE3NMeanFlowLoss  # noqa: E402
from se3meanflow.utilities.so3_geometry import exp_so3  # noqa: E402

DT = torch.float64
B, N = 2, 4


def _rand_R(b, n, scale=0.7):
    A = torch.randn(b * n, 3, dtype=DT) * scale
    return exp_so3(A).reshape(b, n, 3, 3)


def _inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    Rt = exp_so3((torch.randn(B * N, 3, generator=g, dtype=DT) * 0.7)).reshape(B, N, 3, 3)
    xt = torch.randn(B, N, 3, generator=g, dtype=DT)
    t = torch.rand(B, generator=g, dtype=DT) * 0.7 + 0.2
    s = t * torch.rand(B, generator=g, dtype=DT)
    w = torch.randn(B, N, 3, generator=g, dtype=DT) * 0.3
    v = torch.randn(B, N, 3, generator=g, dtype=DT)
    return Rt, xt, t, s, w, v


def _call(loss, model_fn, Rt, xt, t, s, w, v, **kw):
    return loss(model_fn, Rt=Rt, xt=xt, t=t, s=s, Omegat=w, v_target=v,
                frame="spatial", version="mf", **kw)


def test_forward_equals_J_times_inverse_residual():
    """r_forward = J . r_inverse, element-wise, on a generic (non-optimal) model."""
    Rt, xt, t, s, w, v = _inputs(1)
    lin = torch.nn.Linear(3, 3).double()
    linv = torch.nn.Linear(3, 3).double()

    def model_fn(R, x, ti, si):
        feat = x + (ti - si)[:, None, None] + R[..., 0, :]
        return lin(feat), linv(x + ti[:, None, None])

    loss = SE3NMeanFlowLoss(frame="spatial")
    of = _call(loss, model_fn, Rt, xt, t, s, w, v, jacobian="forward", verbose=True)
    oi = _call(loss, model_fn, Rt, xt, t, s, w, v, jacobian="inverse", verbose=True)

    r_f = of["dbg"]["diff_rot"]            # J . dA_st/dt - omega_t
    r_i = oi["dbg"]["diff_rot"]            # dA_st/dt - J^{-1} omega_t
    J = of["dbg"]["J_mat"]                 # forward Jacobian J(A_st)

    r_f_from_i = torch.einsum("...ij,...j->...i", J, r_i)
    err = (r_f - r_f_from_i).abs().max().item()
    assert err < 1e-10, f"r_forward != J . r_inverse (max |.|={err:.3e})"

    # and therefore L_forward = sum r_i^T J^T J r_i (metric-weighted L_inverse)
    JT_J = torch.einsum("...ki,...kj->...ij", J, J)
    quad = torch.einsum("...i,...ij,...j->...", r_i, JT_J, r_i).sum(dim=1)
    assert torch.allclose(of["L_rot"], quad, atol=1e-10), "L_forward != r_i^T J^T J r_i"
    print(f"[relation] max|r_f - J r_i|={err:.2e}  L_fwd==r_i^T J^TJ r_i OK")


def test_both_forms_zero_at_optimum():
    """Constant spatial geodesic velocity is the exact solution: both forms ~0."""
    Rt, xt, t, s, w, v = _inputs(2)

    def exact_model(R, x, ti, si):
        # average velocity of a constant-velocity geodesic is the velocity itself
        return w, v

    loss = SE3NMeanFlowLoss(frame="spatial")
    for jac in ("forward", "inverse"):
        out = _call(loss, exact_model, Rt, xt, t, s, w, v, jacobian=jac)
        m = out["L_rot"].abs().max().item()
        assert m < 1e-18, f"{jac}: exact solution not zero (L_rot={m:.3e})"
    print("[optimum ] forward & inverse both ~0 at exact solution")


def test_both_forms_catch_swapped_jacobian():
    """Both forms are Jacobian-sensitive: swapping J (left<->right) changes the
    loss. Uses an avg-velocity UNRELATED to omega_t, so A_st and dA_st/dt are not
    parallel -- a near-geodesic model (A_avg ~ omega_t) is blind to the swap
    (that is exactly the SE3NLoss mix-up), so it would not be a valid probe."""
    Rt, xt, t, s, w, v = _inputs(3)
    g = torch.Generator().manual_seed(99)
    A_rand = torch.randn(B, N, 3, generator=g, dtype=DT) * 0.9

    def model_fn(R, x, ti, si):
        return A_rand + (ti - si)[:, None, None] * R[..., 0, :], v

    loss = SE3NMeanFlowLoss(frame="spatial")
    for jac in ("forward", "inverse"):
        left = _call(loss, model_fn, Rt, xt, t, s, w, v, jacobian=jac,
                     jacobian_override="left")["L_rot"].sum().item()
        right = _call(loss, model_fn, Rt, xt, t, s, w, v, jacobian=jac,
                      jacobian_override="right")["L_rot"].sum().item()
        assert abs(left - right) > 1e-2, \
            f"{jac}: swap left<->right did not change the loss ({left:.4f} vs {right:.4f})"
    print("[swap    ] both forward & inverse detect a left<->right Jacobian swap")


def test_inverse_target_detached_but_loss_has_gradient():
    """The inverse target is stop-grad, yet grad flows through the prediction."""
    Rt, xt, t, s, w, v = _inputs(4)
    W = torch.randn(3, 3, dtype=DT, requires_grad=True)

    def model_fn(R, x, ti, si):
        feat = x + (ti - si)[:, None, None]
        return torch.tanh(feat @ W), torch.tanh(x @ W)

    loss = SE3NMeanFlowLoss(frame="spatial")
    out = _call(loss, model_fn, Rt, xt, t, s, w, v, jacobian="inverse")
    out["L_rot"].sum().backward()
    assert W.grad is not None and torch.isfinite(W.grad).all()
    assert W.grad.abs().max().item() > 0, "inverse form has no gradient!"
    print(f"[grad    ] inverse-form dL/dW max={W.grad.abs().max().item():.3e} (nonzero)")


def test_default_is_inverse():
    Rt, xt, t, s, w, v = _inputs(5)

    def model_fn(R, x, ti, si):
        return torch.tanh(R[..., 0, :] + x), x

    loss = SE3NMeanFlowLoss(frame="spatial")
    d = _call(loss, model_fn, Rt, xt, t, s, w, v)["L_rot"]
    inv = _call(loss, model_fn, Rt, xt, t, s, w, v, jacobian="inverse")["L_rot"]
    fwd = _call(loss, model_fn, Rt, xt, t, s, w, v, jacobian="forward")["L_rot"]
    assert torch.equal(d, inv), "default is not the inverse form"
    assert not torch.allclose(d, fwd), "forward and inverse coincide (metric ~ I here?)"
    print("[default ] default == inverse, and != forward off-optimum")


if __name__ == "__main__":
    test_forward_equals_J_times_inverse_residual()
    test_both_forms_zero_at_optimum()
    test_both_forms_catch_swapped_jacobian()
    test_inverse_target_detached_but_loss_has_gradient()
    test_default_is_inverse()
    print("\nAll forward/inverse equivalence tests passed.")
