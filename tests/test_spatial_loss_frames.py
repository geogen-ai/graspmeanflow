"""Frame-equivalence + exactness tests for the SPATIAL alpha-Flow / semigroup losses.

None of these losses uses a Jacobian, so the J_l/J_r question of
`test_so3_jacobian_frames.py` does not appear here.  What IS tested is the pair
of convention edits each port makes:

    step back    R_m = R_t exp(-A)              ->  exp(-A) R_t
    composition  log(D_sm D_mt)                 ->  log(D_mt D_sm)

WHY FRAME EQUIVALENCE IS THE STRONGEST CHECK
--------------------------------------------
Take the spatial model to be the body model rotated into the world frame,
`model^s(R,x,.,.) = R . model^b(R,x,.,.)` (this is exactly the correspondence
A^s_st = R_s A^b_st between the two transports).  Then:

  * the intermediate state is IDENTICAL in both frames --
        R_m^s = exp(-d R_t a) R_t = R_t exp(-d a) R_t^T R_t = R_m^b
  * using R_t^T R_m = (D_mt^b)^-1,
        D_mt^s D_sm^s = R_t D_mt^b R_t^T . R_m D_sm^b R_m^T
                      = R_t D_sm^b D_mt^b R_t^T
    so  A_tgt^s = R_t A_tgt^b, and since R_t is orthogonal the losses agree.

Both steps are needed: a wrong step-back breaks the first, a wrong composition
order breaks the second.  The tests below assert the equality AND that
deliberately reverting either edit is caught.

Run: pytest tests/test_spatial_loss_frames.py -q
"""
import torch

from se3meanflow.loss.history.alphaflow_se3_loss import ProteinSE3AlphaFlowFullTLoss
from se3meanflow.loss.spatial_alphaflow_se3_loss import SpatialSE3AlphaFlowFullTLoss
from se3meanflow.loss.history.semigroup_se3_loss_ours import ProteinSE3SemigroupLoss
from se3meanflow.loss.spatial_semigroup_se3_loss_ours import SpatialSE3SemigroupLoss
from se3meanflow.utilities.so3_geometry import (
    exp_so3,
    hat_operator_mat,
    log_so3,
    vee_operator_mat,
)

DT = torch.float64
# N != 3 so a (B,N,3) batch of vectors is never mistaken for (B,3,3) matrices.
B, N = 4, 5


def _rot(*shape, seed):
    g = torch.Generator().manual_seed(seed)
    return exp_so3(torch.randn(*shape, 3, generator=g, dtype=DT))


def _rand(*shape, seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g, dtype=DT) * scale


def _rot_apply(R, v):
    return torch.einsum("...ij,...j->...i", R, v)


# ---------------------------------------------------------------------------
# A body-frame toy model, and its spatial counterpart.
# ---------------------------------------------------------------------------
def _body_model(seed=7, n_out=2):
    """model_fn(R, x, t, s) -> (A_body, v, x0, R0), smooth and R-dependent."""
    W = _rand(3, 3, seed=seed, scale=0.4)
    Wx = _rand(3, 3, seed=seed + 1, scale=0.4)

    def fn(R_in, x_in, t_in, s_in):
        tb = t_in.reshape(t_in.shape[0], *([1] * (x_in.ndim - 1)))
        sb = s_in.reshape(s_in.shape[0], *([1] * (x_in.ndim - 1)))
        feat = R_in[..., 0, :] + 0.5 * R_in[..., 2, :] + x_in
        A = torch.tanh(feat @ W) * (1.0 + tb) + 0.3 * sb * x_in
        v = torch.tanh(x_in @ Wx) * (1.0 + 0.5 * tb) + 0.2 * tb * feat
        if n_out == 2:
            return A, v
        return A, v, x_in - v, R_in @ exp_so3(0.3 * A)      # (tA, tv, x0, R0)
    return fn


def _spatialize(body_fn):
    """model^s(R,x,.,.) = R . model^b(R,x,.,.) -- rotate the body output into the
    world frame.  This is the model-level image of  A^s_st = R_s A^b_st."""
    def fn(R_in, x_in, t_in, s_in):
        out = body_fn(R_in, x_in, t_in, s_in)
        return (_rot_apply(R_in, out[0]),) + tuple(out[1:])
    return fn


def _times(seed=0, h_min=0.15):
    g = torch.Generator().manual_seed(seed + 500)
    s = torch.rand(B, generator=g, dtype=DT) * 0.3
    t = s + h_min + torch.rand(B, generator=g, dtype=DT) * 0.4
    return t, s


# ===========================================================================
# alpha-Flow
# ===========================================================================
def _alphaflow_pair(alpha_val=0.4, seed=0):
    Rt, xt = _rot(B, N, seed=seed + 1), _rand(B, N, 3, seed=seed + 2)
    t, s = _times(seed)
    w_body = _rand(B, N, 3, seed=seed + 3, scale=0.6)
    w_sp = _rot_apply(Rt, w_body)
    v_tgt = _rand(B, N, 3, seed=seed + 4)
    alpha = torch.full((B,), alpha_val, dtype=DT)
    body = _body_model(seed + 10)

    kw = dict(Rt=Rt, xt=xt, t=t, s=s, v_target=v_tgt, alpha=alpha)
    out_b = ProteinSE3AlphaFlowFullTLoss()(body, Omegat=hat_operator_mat(w_body), **kw)
    out_s = SpatialSE3AlphaFlowFullTLoss()(_spatialize(body),
                                           Omegat=hat_operator_mat(w_sp), **kw)
    return out_b, out_s, (Rt, xt, t, s, w_body, w_sp, v_tgt, alpha, body)


def test_alphaflow_frame_equivalence():
    """Body and spatial alpha-Flow give identical losses under w_sp = R_t w_body."""
    for alpha_val in (0.2, 0.5, 0.9):
        out_b, out_s, _ = _alphaflow_pair(alpha_val)
        for key in ("L_rot", "L_trans"):
            rel = ((out_b[key] - out_s[key]).abs()
                   / out_b[key].abs().clamp(min=1e-30)).max().item()
            assert rel < 1e-10, f"alpha={alpha_val} {key}: rel={rel:.3e}"


def test_alphaflow_target_is_conjugated():
    """The stronger statement behind the loss equality: A_tgt^s = R_t A_tgt^b."""
    out_b, out_s, ctx = _alphaflow_pair(0.4)
    Rt = ctx[0]
    expect = _rot_apply(Rt, out_b["A_tgt"])
    assert (out_s["A_tgt"] - expect).abs().max().item() < 1e-11
    # translation target is frame-independent
    assert (out_s["v_tgt"] - out_b["v_tgt"]).abs().max().item() < 1e-12


def test_alphaflow_wrong_composition_order_is_caught():
    """Reverting the composition edit breaks frame equivalence."""
    _, out_s, ctx = _alphaflow_pair(0.4)
    Rt, xt, t, s, _, w_sp, v_tgt, alpha, body = ctx
    sp_model = _spatialize(body)

    # Recompute the spatial target with the BODY composition order.
    a_t = w_sp
    a3, h = alpha.view(B, 1, 1), (t - s)
    m = alpha * s + (1 - alpha) * t
    d3, mms3 = (t - m).view(B, 1, 1), (m - s).view(B, 1, 1)
    R_m = exp_so3(-d3 * a_t) @ Rt
    with torch.no_grad():
        A_m = sp_model(R_m, xt - d3 * v_tgt, m, s)[0]
    wrong = log_so3(exp_so3(mms3 * A_m) @ exp_so3(d3 * a_t)) / h.view(B, 1, 1)
    gap = (wrong - out_s["A_tgt"]).abs().max().item()
    assert gap > 1e-2, f"composition order is not observable here (gap={gap:.3e})"


def test_alphaflow_wrong_step_back_is_caught():
    """Reverting the step-back edit also breaks it."""
    _, out_s, ctx = _alphaflow_pair(0.4)
    Rt, xt, t, s, _, w_sp, v_tgt, alpha, body = ctx
    sp_model = _spatialize(body)
    a_t = w_sp
    h = t - s
    m = alpha * s + (1 - alpha) * t
    d3, mms3 = (t - m).view(B, 1, 1), (m - s).view(B, 1, 1)
    R_m_wrong = Rt @ exp_so3(-d3 * a_t)                     # BODY step back
    with torch.no_grad():
        A_m = sp_model(R_m_wrong, xt - d3 * v_tgt, m, s)[0]
    wrong = log_so3(exp_so3(d3 * a_t) @ exp_so3(mms3 * A_m)) / h.view(B, 1, 1)
    gap = (wrong - out_s["A_tgt"]).abs().max().item()
    assert gap > 1e-2, f"step-back direction is not observable here (gap={gap:.3e})"


def test_alphaflow_alpha_one_reduces_to_flow_matching():
    """alpha=1 => m=s, the far segment vanishes and A_tgt is the FM target."""
    Rt, xt = _rot(B, N, seed=21), _rand(B, N, 3, seed=22)
    t, s = _times(2)
    w_sp = _rand(B, N, 3, seed=23, scale=0.6)
    v_tgt = _rand(B, N, 3, seed=24)
    out = SpatialSE3AlphaFlowFullTLoss()(
        _spatialize(_body_model(30)), Rt=Rt, xt=xt, t=t, s=s,
        Omegat=hat_operator_mat(w_sp), v_target=v_tgt,
        alpha=torch.ones(B, dtype=DT),
    )
    assert (out["A_tgt"] - w_sp).abs().max().item() < 1e-11, "rotation target != FM target"
    assert (out["v_tgt"] - v_tgt).abs().max().item() < 1e-12, "translation target != FM target"


# ===========================================================================
# semigroup ("ours")
# ===========================================================================
def test_semigroup_ours_frame_equivalence():
    Rt, xt = _rot(B, N, seed=41), _rand(B, N, 3, seed=42)
    t, s = _times(4)
    g = torch.Generator().manual_seed(999)
    m = s + torch.rand(B, generator=g, dtype=DT) * (t - s)
    body = _body_model(50)

    kw = dict(Rt=Rt, xt=xt, t=t, s=s, m=m)
    out_b = ProteinSE3SemigroupLoss()(body, **kw)
    out_s = SpatialSE3SemigroupLoss()(_spatialize(body), **kw)

    for key in ("L_rot", "L_trans"):
        rel = ((out_b[key] - out_s[key]).abs()
               / out_b[key].abs().clamp(min=1e-30)).max().item()
        assert rel < 1e-10, f"{key}: rel={rel:.3e}"
    # and the underlying conjugation identity
    expect = _rot_apply(Rt, out_b["A_st_tgt"])
    assert (out_s["A_st_tgt"] - expect).abs().max().item() < 1e-11
    assert (out_s["p_st_tgt"] - out_b["p_st_tgt"]).abs().max().item() < 1e-12


class _SpatialPathModel:
    """Exact spatial-frame model for the path R(tau) = exp([c(tau)]) R0.

    Returns A_avg = log(R_in . R(s_)^T)^vee / (t_ - s_), i.e. the true spatial
    transport from time s_ to the state it is HANDED.  Depending on R_in is what
    makes the test sensitive to a wrong step-back: if R_m != R(m), the far
    segment is evaluated at the wrong state and composition stops being exact.
    """

    def __init__(self, seed=0):
        self.R0 = _rot(B, N, seed=seed)
        self.u = _rand(B, N, 3, seed=seed + 1, scale=0.9)
        self.p = _rand(B, N, 3, seed=seed + 2, scale=0.9)   # != 0 => non-collinear
        self.xv = _rand(B, N, 3, seed=seed + 3)

    def c(self, tau):
        tb = tau.view(-1, 1, 1)
        return tb * self.u + tb * tb * self.p

    def R(self, tau):
        return exp_so3(self.c(tau)) @ self.R0

    def x(self, tau):
        return tau.view(-1, 1, 1) * self.xv

    def __call__(self, R_in, x_in, t_, s_):
        h = (t_ - s_).view(-1, 1, 1)
        A = log_so3(R_in @ self.R(s_.view(-1)).transpose(-1, -2)) / h
        v = (x_in - self.x(s_.view(-1))) / h
        return A, v, x_in, R_in


def test_semigroup_ours_exactness_and_order():
    """A genuine spatial flow makes the composed target equal the direct one.

    The path is non-collinear (c(tau) has a tau^2 term), so reversing the
    composition order is immediately visible.
    """
    mdl = _SpatialPathModel(60)
    t, s = _times(6)
    g = torch.Generator().manual_seed(1234)
    m = s + (0.25 + 0.5 * torch.rand(B, generator=g, dtype=DT)) * (t - s)
    Rt, xt = mdl.R(t), mdl.x(t)

    out = SpatialSE3SemigroupLoss()(mdl, Rt=Rt, xt=xt, t=t, s=s, m=m)
    assert out["L_rot"].abs().max().item() < 1e-16, (
        f"exact flow is not a fixed point: L_rot={out['L_rot'].abs().max().item():.3e}")
    assert out["L_trans"].abs().max().item() < 1e-18

    # Reverse only the composition order -> no longer exact.
    t3, s3, m3 = t.view(B, 1, 1), s.view(B, 1, 1), m.view(B, 1, 1)
    with torch.no_grad():
        A_mt = (t3 - m3) * mdl(Rt, xt, t, m)[0]
        R_m = exp_so3(-A_mt) @ Rt
        x_m = xt - (t3 - m3) * mdl(Rt, xt, t, m)[1]
        A_sm = (m3 - s3) * mdl(R_m, x_m, m, s)[0]
    wrong = log_so3(exp_so3(A_sm) @ exp_so3(A_mt))          # body order
    gap = (wrong - out["A_st_tgt"]).abs().max().item()
    assert gap > 1e-3, f"composition order not observable (gap={gap:.3e}); axes too collinear?"

    # Reverse only the step-back -> also no longer exact.
    R_m_wrong = Rt @ exp_so3(-A_mt)
    with torch.no_grad():
        A_sm_wrong = (m3 - s3) * mdl(R_m_wrong, x_m, m, s)[0]
    wrong2 = log_so3(exp_so3(A_mt) @ exp_so3(A_sm_wrong))
    gap2 = (wrong2 - out["A_st_tgt"]).abs().max().item()
    assert gap2 > 1e-3, f"step-back direction not observable (gap={gap2:.3e})"


# ===========================================================================
# semigroup (RMF port)
# ===========================================================================


def test_spatial_log_is_conjugate_of_body_log():
    """log(R_1 R_t^T)^vee == R_t . log(R_t^T R_1)^vee -- the identity every port
    above leans on."""
    Rt, R1 = _rot(B, N, seed=101), _rot(B, N, seed=102)
    body = log_so3(Rt.transpose(-1, -2) @ R1)
    spatial = log_so3(R1 @ Rt.transpose(-1, -2))
    assert (spatial - _rot_apply(Rt, body)).abs().max().item() < 1e-11


if __name__ == "__main__":
    tests = [
        test_alphaflow_frame_equivalence,
        test_alphaflow_target_is_conjugated,
        test_alphaflow_wrong_composition_order_is_caught,
        test_alphaflow_wrong_step_back_is_caught,
        test_alphaflow_alpha_one_reduces_to_flow_matching,
        test_semigroup_ours_frame_equivalence,
        test_semigroup_ours_exactness_and_order,
        test_spatial_log_is_conjugate_of_body_log,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
