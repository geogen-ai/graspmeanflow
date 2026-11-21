"""STEP 2 verification for se3n_meanflow_loss.SE3NMeanFlowLoss.

Four independent checks:

  1. test_matches_se3nloss_with_override
       frame="body" + jacobian_override="left" reproduces the legacy SE3NLoss
       bit-for-bit.  Isolates "changed the Jacobian" from "changed anything
       else" -- if this passes, the ONLY behavioural delta is the Jacobian.

  2. test_vee_equals_half_frobenius
       The Lie-algebra residual equals SE3NLoss's 0.5*||.||_F^2 exactly.

  3. test_exact_solution_zero_loss  (the discriminating test)
       On an EXACT MeanFlow solution built from a non-geodesic path, the
       correctly-paired (frame, Jacobian) gives L_rot ~ 0 while the swapped
       Jacobian gives O(1).  A geodesic path CANNOT distinguish them, because
       there dA_st/dt is parallel to A_st and [a]a = 0 makes J_l a = J_r a.

  4. test_jvp_tangent_composition_order
       The JVP trajectory tangent (Rdot = R[w] body vs [w]R spatial) is checked
       against a finite difference of A_st along the true path.  This is the
       only check that exercises the composition order, since check 3's model
       ignores its R input.

Run: pytest tests/test_spatial_meanflow_frames.py -q
"""
import torch

from se3meanflow.loss.history.se3_n_loss import SE3NLoss
from se3meanflow.loss.spatial_meanflow_se3_loss import SE3NMeanFlowLoss
from se3meanflow.utilities.so3_geometry import (
    _so3_log,
    hat_operator_mat,
    left_jacobian_SO3,
    so3_exp,
    vee_operator_mat,
)

DT = torch.float64
# N != 3: a (B,3,3) batch of 3-vectors is indistinguishable from a batch of
# 3x3 matrices, and so3_exp dispatches on shape[-2:] == (3,3) first.
B, N = 4, 5


# ---------------------------------------------------------------------------
# A non-geodesic reference path and its exact MeanFlow solution.
#
#   R(t) = exp([c(t)]) @ R0          c(t) = t*u + t^2*p        (spatial form)
#
# Instantaneous velocity, analytically (no finite differences):
#   d/dt exp([c]) = [J_l(c) c'] exp([c])   =>   Rdot = [J_l(c) c'] R
#   so  w_spatial = J_l(c(t)) c'(t)   and   w_body = R(t)^T w_spatial.
#
# Exact transports:
#   body    A_st = log(R_s^T R_t)^vee      spatial  A_st = log(R_t R_s^T)^vee
# ---------------------------------------------------------------------------
class Path:
    def __init__(self, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.R0 = so3_exp(torch.randn(B, N, 3, generator=g, dtype=DT))
        self.u = torch.randn(B, N, 3, generator=g, dtype=DT) * 0.8
        self.p = torch.randn(B, N, 3, generator=g, dtype=DT) * 0.8  # != 0 => non-geodesic
        self.x0 = torch.randn(B, N, 3, generator=g, dtype=DT)
        self.xv = torch.randn(B, N, 3, generator=g, dtype=DT)

    def _tb(self, t):
        return t[:, None, None]

    def c(self, t):
        tb = self._tb(t)
        return tb * self.u + tb * tb * self.p

    def cdot(self, t):
        return self.u + 2.0 * self._tb(t) * self.p

    def R(self, t):
        return so3_exp(self.c(t)) @ self.R0

    def x(self, t):
        return self.x0 + self._tb(t) * self.xv

    def w_spatial(self, t):
        return torch.einsum("...ij,...j->...i", left_jacobian_SO3(self.c(t)), self.cdot(t))

    def w_body(self, t):
        return torch.einsum("...ji,...j->...i", self.R(t), self.w_spatial(t))

    def w(self, t, frame):
        return self.w_body(t) if frame == "body" else self.w_spatial(t)

    def A_st(self, t, s, frame):
        Rt, Rs = self.R(t), self.R(s)
        D = Rs.transpose(-1, -2) @ Rt if frame == "body" else Rt @ Rs.transpose(-1, -2)
        return vee_operator_mat(_so3_log(D))

    def A_avg(self, t, s, frame):
        return self.A_st(t, s, frame) / (t - s)[:, None, None]

    def exact_model(self, frame, s_fixed):
        """model_fn(R, x, t, s) -> (A_avg, v_avg), a function of t only.

        Ignoring the R/x inputs is legitimate here: the true A_avg depends on
        (t, s) alone once the path is fixed, and t is an explicit model input,
        so the JVP's total derivative along the path is still exact.
        """
        def fn(R_in, x_in, t_in, s_in):
            return self.A_avg(t_in, s_fixed, frame), self.xv
        return fn


def _times(seed=0):
    g = torch.Generator().manual_seed(seed + 100)
    s = torch.rand(B, generator=g, dtype=DT) * 0.4
    t = s + 0.2 + torch.rand(B, generator=g, dtype=DT) * 0.4
    return t, s


# ---------------------------------------------------------------------------
# 1. Legacy parity
# ---------------------------------------------------------------------------
def _toy_model(seed=7):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(3, 3, generator=g, dtype=DT) * 0.3
    Wx = torch.randn(3, 3, generator=g, dtype=DT) * 0.3

    def fn(R_in, x_in, t_in, s_in):
        tb = t_in[:, None, None]
        sb = s_in[:, None, None]
        feat = R_in[..., 0, :] + 0.5 * R_in[..., 1, :] + x_in
        A = torch.tanh(feat @ W) * (1.0 + tb) + 0.3 * sb * x_in
        v = torch.tanh(x_in @ Wx) * (1.0 + 0.5 * tb) + 0.2 * tb * feat
        return A, v
    return fn


def test_matches_se3nloss_with_override():
    """body + jacobian_override='left' == legacy SE3NLoss, to float64 round-off."""
    p, model = Path(1), _toy_model()
    t, s = _times(1)
    Rt, xt = p.R(t), p.x(t)
    w = p.w_body(t)

    legacy = SE3NLoss()(
        model, Rt=Rt, xt=xt, t=t, s=s,
        Omegat=hat_operator_mat(w), v_target=p.xv,
        version="mf", small_t=False, use_total_derivative=True,
        Jacobian_grad=True,
    )
    new = SE3NMeanFlowLoss()(
        model, Rt=Rt, xt=xt, t=t, s=s,
        Omegat=w, v_target=p.xv,
        frame="body", version="mf", jacobian_override="left",
        jacobian="forward",   # legacy SE3NLoss is the residual/forward form
    )
    for key in ("L_rot", "L_trans"):
        a, b = legacy[key], new[key]
        rel = ((a - b).abs() / a.abs().clamp(min=1e-30)).max().item()
        assert rel < 1e-12, f"{key} mismatch vs SE3NLoss: rel={rel:.3e}"


def test_vee_equals_half_frobenius():
    """||a-b||^2 == 0.5*||hat(a)-hat(b)||_F^2, the identity behind the rewrite."""
    g = torch.Generator().manual_seed(5)
    a = torch.randn(B, N, 3, generator=g, dtype=DT)
    b = torch.randn(B, N, 3, generator=g, dtype=DT)
    lie = ((a - b) ** 2).sum(-1)
    frob = 0.5 * ((hat_operator_mat(a) - hat_operator_mat(b)) ** 2).sum((-1, -2))
    assert (lie - frob).abs().max().item() < 1e-14


# ---------------------------------------------------------------------------
# 3. The discriminating test
# ---------------------------------------------------------------------------
def _exact_solution_losses(frame, override, seed=0, use_geodesic=False):
    p = Path(seed)
    if use_geodesic:
        p.p = torch.zeros_like(p.p)          # c(t) = t*u  =>  plain geodesic
    t, s = _times(seed)
    out = SE3NMeanFlowLoss()(
        p.exact_model(frame, s), Rt=p.R(t), xt=p.x(t), t=t, s=s,
        Omegat=p.w(t, frame), v_target=p.xv,
        frame=frame, version="mf", jacobian_override=override,
        jacobian="forward",
    )
    return out["L_rot"].abs().max().item(), out["L_trans"].abs().max().item()


def test_exact_solution_zero_loss():
    """Correct Jacobian -> L_rot ~ 0 on an exact solution; swapped -> O(1)."""
    for frame, right_jac, wrong_jac in (("body", "right", "left"),
                                        ("spatial", "left", "right")):
        good, trans = _exact_solution_losses(frame, right_jac)
        bad, _ = _exact_solution_losses(frame, wrong_jac)
        assert good < 1e-8, f"{frame}: exact solution not zero (L_rot={good:.3e})"
        assert trans < 1e-8, f"{frame}: translation not zero (L_trans={trans:.3e})"
        assert bad > 1e-2, f"{frame}: swapped Jacobian was not caught (L_rot={bad:.3e})"
        # And the default pairing must be the correct one.
        default, _ = _exact_solution_losses(frame, None)
        assert default == good, f"{frame}: default Jacobian is not {right_jac}"


def test_geodesic_cannot_distinguish():
    """Sanity on the test itself: on a geodesic both Jacobians give ~0.

    Documents WHY the mix-up in SE3NLoss went unnoticed, and why the test
    above must use a non-geodesic path to have any discriminating power.
    """
    for frame in ("body", "spatial"):
        good, _ = _exact_solution_losses(frame, None, use_geodesic=True)
        bad_jac = "left" if frame == "body" else "right"
        bad, _ = _exact_solution_losses(frame, bad_jac, use_geodesic=True)
        assert good < 1e-8 and bad < 1e-8, (
            f"{frame}: geodesic should be blind to the Jacobian, got {good:.3e}/{bad:.3e}")


# ---------------------------------------------------------------------------
# 4. Composition order of the JVP trajectory tangent
# ---------------------------------------------------------------------------
def test_jvp_tangent_composition_order():
    """Rdot must be R[w] (body) / [w]R (spatial); check against FD along the path.

    Uses an R-DEPENDENT model so the tangent actually matters, and compares the
    loss's dA_st/dt against a central difference of  t -> A_st(R(t), x(t), t, s).
    """
    p, model = Path(2), _toy_model(11)
    t, s = _times(2)
    eps = 1e-6

    def A_st_of(tv):
        h = (tv - s)[:, None, None]
        A, _ = model(p.R(tv), p.x(tv), tv, s)
        return h * A

    fd = (A_st_of(t + eps) - A_st_of(t - eps)) / (2 * eps)

    for frame in ("body", "spatial"):
        out = SE3NMeanFlowLoss()(
            model, Rt=p.R(t), xt=p.x(t), t=t, s=s,
            Omegat=p.w(t, frame), v_target=p.xv,
            frame=frame, version="mf", jacobian="forward", verbose=True,
        )
        got = out["dbg"]["dA_st_dt"]
        rel = ((got - fd).norm() / fd.norm()).item()
        assert rel < 1e-6, f"{frame}: dA_st/dt disagrees with FD along path (rel={rel:.3e})"

    # And the wrong order must be caught: swapping it changes dA_st/dt.
    Rt = p.R(t)
    W = hat_operator_mat(p.w_body(t))
    assert ((Rt @ W) - (W @ Rt)).abs().max().item() > 1e-3, "tangent orders coincide"


# ---------------------------------------------------------------------------
# 5. Frame correspondence identities the port relies on
# ---------------------------------------------------------------------------
def test_frame_correspondence_identities():
    """w_sp = R_t w_body,  A_st^sp = R_s A_st^body,  and  J_l(a) = exp([a]) J_r(a)."""
    p = Path(3)
    t, s = _times(3)
    Rt, Rs = p.R(t), p.R(s)

    ws, wb = p.w_spatial(t), p.w_body(t)
    assert (ws - torch.einsum("...ij,...j->...i", Rt, wb)).abs().max().item() < 1e-12

    a_sp, a_b = p.A_st(t, s, "spatial"), p.A_st(t, s, "body")
    assert (a_sp - torch.einsum("...ij,...j->...i", Rs, a_b)).abs().max().item() < 1e-10

    from se3meanflow.utilities.so3_geometry import right_jacobian_SO3
    lhs = left_jacobian_SO3(a_b)
    rhs = so3_exp(a_b) @ right_jacobian_SO3(a_b)
    assert (lhs - rhs).abs().max().item() < 1e-12


def test_body_velocity_is_invariant_spatial_is_equivariant():
    """Under a global rotation g: R_i -> g R_i,

        w_body    = log(R_0^T R_1)^vee   is INVARIANT   (w_b -> w_b)
        w_spatial = R_t w_body           is EQUIVARIANT (w_s -> g w_s)

    This -- not any t-dependence -- is why the frame choice matters in practice.
    An SO(3)-equivariant head (e.g. a Vector-Neuron field) can only emit vectors
    that transform as g.v, so asking it to regress the invariant body velocity
    pushes its output toward the only equivariant-and-invariant vector, zero.
    Note BOTH velocities are constant in t along a geodesic, since
    exp(c[w])w = w -- see test_geodesic_velocities_are_both_t_constant.
    """
    g_rng = torch.Generator().manual_seed(9)
    R0 = so3_exp(torch.randn(B, N, 3, generator=g_rng, dtype=DT))
    R1 = so3_exp(torch.randn(B, N, 3, generator=g_rng, dtype=DT))
    g = so3_exp(torch.randn(B, 1, 3, generator=g_rng, dtype=DT))    # global rotation

    def vels(Ra, Rb, t):
        wb = vee_operator_mat(_so3_log(Ra.transpose(-1, -2) @ Rb))
        Rt = Ra @ so3_exp(t * wb)
        return wb, torch.einsum("...ij,...j->...i", Rt, wb)

    t = 0.37
    wb, ws = vels(R0, R1, t)
    wb_g, ws_g = vels(g @ R0, g @ R1, t)

    assert (wb_g - wb).abs().max().item() < 1e-12, "body velocity is not invariant"
    ws_expect = torch.einsum("...ij,...j->...i", g, ws)
    assert (ws_g - ws_expect).abs().max().item() < 1e-12, "spatial velocity is not equivariant"
    # The two really are different objects.
    assert (ws - wb).abs().max().item() > 1e-2


def test_geodesic_velocities_are_both_t_constant():
    """exp(c[w])w = w  =>  along a geodesic, w_body AND w_spatial are both
    independent of t (w_spatial = R_0 w_body = R_1 w_body).  So t-constancy is
    NOT what separates the two frames."""
    p = Path(4)
    p.p = torch.zeros_like(p.p)                 # c(t) = t*u => geodesic
    grid = [torch.full((B,), v, dtype=DT) for v in (0.0, 0.3, 0.7, 1.0)]
    for name, fn in (("spatial", p.w_spatial), ("body", p.w_body)):
        vals = [fn(tv) for tv in grid]
        for v in vals[1:]:
            assert (v - vals[0]).abs().max().item() < 1e-12, f"{name} varies with t"


if __name__ == "__main__":
    tests = [test_matches_se3nloss_with_override, test_vee_equals_half_frobenius,
             test_exact_solution_zero_loss, test_geodesic_cannot_distinguish,
             test_jvp_tangent_composition_order, test_frame_correspondence_identities,
             test_body_velocity_is_invariant_spatial_is_equivariant,
             test_geodesic_velocities_are_both_t_constant]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print()
    print(f"{'frame':>9} {'correct J':>14} {'swapped J':>14}")
    for frame, ok, bad in (("body", "right", "left"), ("spatial", "left", "right")):
        g, _ = _exact_solution_losses(frame, ok)
        b, _ = _exact_solution_losses(frame, bad)
        print(f"{frame:>9} {g:14.3e} {b:14.3e}")
