"""End-to-end: SpatialSE3MeanFlowSampler -> SE3NMeanFlowLoss(frame="spatial").

This is the wiring the robot adapter now uses (`equi_grasp_flow_meanflow.py`).
It replaced the old body sampler + `SE3NLoss` + the adapter-level `spatial_rot`
patch, which rotated the TARGET into the spatial frame but left the JVP
trajectory tangent in the body order `Rdot = Rt @ Omega`.  That mismatch is
~135% relative against the true derivative; `test_old_adapter_tangent_was_wrong`
below records it so the regression cannot come back.

Run: pytest tests/test_spatial_pipeline.py -q
"""
import torch

from se3meanflow.loss.spatial_meanflow_se3_loss import SE3NMeanFlowLoss
from se3meanflow.utilities.se3_sampler import SE3MeanFlowSampler
from se3meanflow.utilities.so3_geometry import (
    hat_operator_mat,
    so3_exp,
    vee_operator_mat,
)
from se3meanflow.utilities.spatial_se3_sampler import SpatialSE3MeanFlowSampler

DT = torch.float64
B, N = 4, 1          # N=1 matches the grasp adapter's per-grasp layout


def _batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    R0 = so3_exp(torch.randn(B, N, 3, generator=g, dtype=DT))
    R1 = so3_exp(torch.randn(B, N, 3, generator=g, dtype=DT))
    x0 = torch.randn(B, N, 3, generator=g, dtype=DT)
    x1 = torch.randn(B, N, 3, generator=g, dtype=DT)
    s = torch.rand(B, generator=g, dtype=DT) * 0.3
    t = s + 0.2 + torch.rand(B, generator=g, dtype=DT) * 0.4
    return R0, R1, x0, x1, t, s


def test_perfect_model_gives_zero_loss():
    """The exact MeanFlow solution on the geodesic drives L_rot and L_trans to 0.

    Along R_t = exp(t[w]) R0 the average spatial velocity is the constant w for
    every (s,t), so a model returning (w, x1-x0) is exact.  If the sampler and
    the loss disagreed on the frame, this would not be zero.
    """
    R0, R1, x0, x1, t, s = _batch(1)
    sp = SpatialSE3MeanFlowSampler(method="base")
    _, Rt, xt, Omegat, vt, _ = sp.sample_location_and_velocity_by_se3_pair(
        R0=R0, R1=R1, x0=x0, x1=x1, t=t, case="base")
    w = vee_operator_mat(Omegat)

    def model_fn(R, x, t_in, s_in):
        return w, vt

    out = SE3NMeanFlowLoss(frame="spatial")(
        model_fn, Rt=Rt, xt=xt, t=t, s=s, Omegat=Omegat, v_target=vt,
        version="mf")
    assert out["L_rot"].abs().max().item() < 1e-18, out["L_rot"]
    assert out["L_trans"].abs().max().item() < 1e-18, out["L_trans"]


def test_frame_selects_the_right_trajectory_tangent():
    """With an R-DEPENDENT model, the loss's dA_st/dt must equal the finite
    difference of A_st along the true path -- and only frame='spatial' does.

    The zero-loss test above cannot check this: its model ignores R, so
    dA/dR . Rdot vanishes and the tangent never enters.  That is the same
    degeneracy that hid the body/spatial Jacobian mix-up in SE3NLoss.
    """
    R0, R1, x0, x1, t, s = _batch(2)
    sp = SpatialSE3MeanFlowSampler(method="base")
    g = torch.Generator().manual_seed(77)
    W = torch.randn(3, 3, generator=g, dtype=DT) * 0.4

    def model_fn(R, x, t_in, s_in):
        tb = t_in[:, None, None]
        feat = R[..., 0, :] + 0.5 * R[..., 2, :] + x
        return torch.tanh(feat @ W) * (1.0 + tb), torch.tanh(x @ W)

    def A_st_at(tv):
        _, Rq, xq, _, _, _ = sp.sample_location_and_velocity_by_se3_pair(
            R0=R0, R1=R1, x0=x0, x1=x1, t=tv, case="base")
        A, _ = model_fn(Rq, xq, tv, s)
        return (tv - s)[:, None, None] * A

    eps = 1e-6
    fd = (A_st_at(t + eps) - A_st_at(t - eps)) / (2 * eps)

    _, Rt, xt, Omegat, vt, _ = sp.sample_location_and_velocity_by_se3_pair(
        R0=R0, R1=R1, x0=x0, x1=x1, t=t, case="base")
    kw = dict(Rt=Rt, xt=xt, t=t, s=s, Omegat=Omegat, v_target=vt,
              version="mf", verbose=True)

    got_sp = SE3NMeanFlowLoss(frame="spatial")(model_fn, **kw)["dbg"]["dA_st_dt"]
    got_bd = SE3NMeanFlowLoss(frame="body")(model_fn, **kw)["dbg"]["dA_st_dt"]

    rel_sp = ((got_sp - fd).norm() / fd.norm()).item()
    rel_bd = ((got_bd - fd).norm() / fd.norm()).item()
    assert rel_sp < 1e-6, f"spatial tangent disagrees with FD (rel={rel_sp:.3e})"
    assert rel_bd > 1e-2, f"body tangent is not distinguishable here (rel={rel_bd:.3e})"


def test_spatial_sampler_reproduces_the_old_adapter_target():
    """The retired `spatial_rot` patch and the spatial sampler agree exactly.

    Old adapter: take the BODY target w_b, then rotate it by
    R_noise = Rt @ exp((1-t) w_b).  Since exp(c[w])w = w, that equals R0 w_b,
    which is exactly log(R1 R0^T)^vee -- what the spatial sampler returns.
    So switching sampler did not change the target at all.
    """
    R0, R1, x0, x1, t, _ = _batch(3)
    kw = dict(R0=R0, R1=R1, x0=x0, x1=x1, t=t, case="base")
    _, Rt, xt_b, Om_body, vt_b, _ = SE3MeanFlowSampler(method="base") \
        .sample_location_and_velocity_by_se3_pair(**kw)
    _, Rt2, xt_s, Om_native, vt_s, _ = SpatialSE3MeanFlowSampler(method="base") \
        .sample_location_and_velocity_by_se3_pair(**kw)

    w_b = vee_operator_mat(Om_body)
    t_b = t.reshape(-1, *([1] * (w_b.ndim - 1)))
    R_noise = Rt @ so3_exp((1.0 - t_b) * w_b)            # the old patch's anchor
    Om_patch = hat_operator_mat(torch.einsum("bnij,bnj->bni", R_noise, w_b))

    assert (Rt - Rt2).abs().max().item() < 1e-14
    assert (xt_b - xt_s).abs().max().item() == 0.0
    assert (vt_b - vt_s).abs().max().item() == 0.0
    assert (Om_patch - Om_native).abs().max().item() < 1e-14


def test_old_adapter_tangent_was_wrong():
    """Records the bug the migration fixes.

    The old adapter fed a SPATIAL Omega into `Rdot = Rt @ Omega` (body order).
    Against the true dR/dt that is O(1) wrong, not a rounding error.
    """
    R0, R1, _, _, t, _ = _batch(4)
    sp = SpatialSE3MeanFlowSampler(method="base")
    _, Rt, Om_s = sp.sample_rotation_and_velocity(R0, R1, t=t)
    w_s = vee_operator_mat(Om_s)
    w_b = torch.einsum("bnji,bnj->bni", Rt, w_s)          # spatial -> body
    Om_b = hat_operator_mat(w_b)

    eps = 1e-7
    tp, tm = t + eps, t - eps
    Rdot = (sp.sample_rotation_and_velocity(R0, R1, t=tp)[1]
            - sp.sample_rotation_and_velocity(R0, R1, t=tm)[1]) / (2 * eps)
    scale = Rdot.abs().max().item()

    assert (Rdot - Om_s @ Rt).abs().max().item() < 1e-6 * scale, "spatial order"
    assert (Rdot - Rt @ Om_b).abs().max().item() < 1e-6 * scale, "body order"
    # the old mixture
    bad = (Rdot - Rt @ Om_s).abs().max().item()
    assert bad > 0.5 * scale, f"the old mismatch is no longer observable ({bad:.3e})"


def test_loss_gradients_flow():
    """The migrated loss still produces finite gradients through the model."""
    R0, R1, x0, x1, t, s = _batch(5)
    sp = SpatialSE3MeanFlowSampler(method="base")
    _, Rt, xt, Omegat, vt, _ = sp.sample_location_and_velocity_by_se3_pair(
        R0=R0, R1=R1, x0=x0, x1=x1, t=t, case="base")

    W = torch.randn(3, 3, dtype=DT, requires_grad=True)

    def model_fn(R, x, t_in, s_in):
        tb = t_in[:, None, None]
        feat = R[..., 0, :] + x
        return torch.tanh(feat @ W) * (1 + tb), torch.tanh(x @ W)

    out = SE3NMeanFlowLoss(frame="spatial")(
        model_fn, Rt=Rt, xt=xt, t=t, s=s, Omegat=Omegat, v_target=vt,
        version="mf")
    (out["L_rot"].sum() + out["L_trans"].sum()).backward()
    assert W.grad is not None and torch.isfinite(W.grad).all()
    assert W.grad.abs().max().item() > 0


if __name__ == "__main__":
    for fn in (test_perfect_model_gives_zero_loss,
               test_frame_selects_the_right_trajectory_tangent,
               test_spatial_sampler_reproduces_the_old_adapter_target,
               test_old_adapter_tangent_was_wrong,
               test_loss_gradients_flow):
        fn()
        print(f"PASS {fn.__name__}")
