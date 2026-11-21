"""The SPATIAL interpolant / sampler / inference vs the untouched BODY ones.

The four convention-carrying sites must be changed TOGETHER:

    data velocity      w = log(R0^T R1)^vee     ->  log(R1 R0^T)^vee
    interpolant        R_t = R0 exp(t[w])       ->  exp(t[w]) R0
    integration step   R <- R exp(dt[A])        ->  exp(dt[A]) R
    JVP tangent        Rdot = R_t [w]           ->  [w] R_t          (in the loss)

R_t IS THE SAME POINT under both -- but only because the velocity's definition
changes along with the multiplication order.  `test_mixing_the_conventions_is_wrong`
shows that changing either one alone traces a different curve by ~0.6 absolute,
which is why a partial migration is worse than none.

Body-frame code (`se3_sampler.py`, `models/meanflow.py`) is untouched; the
spatial side lives in `utilities/spatial_se3_sampler.py` and
`inference/spatial_meanflow_inference.py`.

Run: pytest tests/test_se3_sampler_frames.py -q
"""
import torch

from se3meanflow.inference.spatial_meanflow_inference import spatial_meanflow_euler
from se3meanflow.utilities.se3_sampler import SE3MeanFlowSampler
from se3meanflow.utilities.so3_geometry import (
    _so3_log,
    hat_operator_mat,
    so3_exp,
    vee_operator_mat,
)
from se3meanflow.utilities.spatial_se3_sampler import (
    SpatialSE3MeanFlowSampler,
    spatial_so3_step,
)

DT = torch.float64
B, N = 4, 5


def _samplers():
    return SE3MeanFlowSampler(method="base"), SpatialSE3MeanFlowSampler(method="base")


def _pair(seed=0):
    g = torch.Generator().manual_seed(seed)
    R0 = so3_exp(torch.randn(B, N, 3, generator=g, dtype=DT))
    R1 = so3_exp(torch.randn(B, N, 3, generator=g, dtype=DT))
    return R0, R1


def _rv(sampler, R0, R1, t):
    """-> (Rt, Omegat)"""
    _, Rt, W = sampler.sample_rotation_and_velocity(R0, R1, t=t)
    return Rt, W


# ---------------------------------------------------------------------------
# The interpolant
# ---------------------------------------------------------------------------
def test_same_geodesic_in_both_frames():
    """Body and spatial parameterise the SAME path."""
    body, spat = _samplers()
    R0, R1 = _pair(1)
    for tv in (0.0, 0.25, 0.5, 0.9, 1.0):
        t = torch.full((B,), tv, dtype=DT)
        assert (_rv(body, R0, R1, t)[0] - _rv(spat, R0, R1, t)[0]).abs().max().item() < 1e-11, \
            f"paths differ at t={tv}"


def test_endpoints():
    """R_t(0) == R0 and R_t(1) == R1 in both frames."""
    body, spat = _samplers()
    R0, R1 = _pair(2)
    z, o = torch.zeros(B, dtype=DT), torch.ones(B, dtype=DT)
    for name, sp in (("body", body), ("spatial", spat)):
        assert (_rv(sp, R0, R1, z)[0] - R0).abs().max().item() < 1e-12, f"{name} t=0"
        assert (_rv(sp, R0, R1, o)[0] - R1).abs().max().item() < 1e-11, f"{name} t=1"


def test_velocities_are_conjugate():
    """Omega_spatial = R_t Omega_body R_t^T, i.e. w_sp = R_t w_body."""
    body, spat = _samplers()
    R0, R1 = _pair(3)
    t = torch.rand(B, generator=torch.Generator().manual_seed(9), dtype=DT)
    Rt, Wb = _rv(body, R0, R1, t)
    _, Ws = _rv(spat, R0, R1, t)
    assert (Ws - Rt @ Wb @ Rt.transpose(-1, -2)).abs().max().item() < 1e-11
    wb, ws = vee_operator_mat(Wb), vee_operator_mat(Ws)
    assert (ws - torch.einsum("...ij,...j->...i", Rt, wb)).abs().max().item() < 1e-11
    assert (ws - wb).abs().max().item() > 1e-2       # genuinely different vectors


def test_mixing_the_conventions_is_wrong():
    """R_t agrees ONLY when the velocity and the multiplication order are
    changed together.  Either one alone traces a different curve."""
    body, spat = _samplers()
    R0, R1 = _pair(7)
    t = torch.full((B,), 0.4, dtype=DT)
    Rt_b, Wb = _rv(body, R0, R1, t)
    Rt_s, Ws = _rv(spat, R0, R1, t)
    tb = t.reshape(B, 1, 1, 1)

    assert (Rt_b - Rt_s).abs().max().item() < 1e-11, "same curve"
    order_only = so3_exp(tb * Wb) @ R0        # swapped order, body velocity
    vel_only = R0 @ so3_exp(tb * Ws)          # body order, spatial velocity
    assert (order_only - Rt_b).abs().max().item() > 1e-2, "order-only swap not caught"
    assert (vel_only - Rt_b).abs().max().item() > 1e-2, "velocity-only swap not caught"


def test_body_sampler_is_untouched():
    """se3_sampler.py must still compute exactly the pre-existing formula."""
    body, _ = _samplers()
    R0, R1 = _pair(5)
    t = torch.rand(B, generator=torch.Generator().manual_seed(11), dtype=DT)
    Rt, W = _rv(body, R0, R1, t)
    W_old = _so3_log(R0.transpose(-1, -2) @ R1)
    tb = t.reshape(B, *([1] * (W_old.ndim - 1)))
    assert (W - W_old).abs().max().item() == 0.0
    assert (Rt - R0 @ so3_exp(tb * W_old)).abs().max().item() == 0.0


# ---------------------------------------------------------------------------
# The trajectory tangent (what the loss builds its JVP direction from)
# ---------------------------------------------------------------------------
def test_trajectory_tangent_composition_order():
    """FD of R(t) equals R_t*Omega_body and Omega_spatial*R_t -- at several t."""
    body, spat = _samplers()
    R0, R1 = _pair(4)
    eps = 1e-6
    for tv in (0.05, 0.2, 0.37, 0.5, 0.75, 0.95):
        t = torch.full((B,), tv, dtype=DT)
        tp = torch.full((B,), tv + eps, dtype=DT)
        tm = torch.full((B,), tv - eps, dtype=DT)

        Rdot = (_rv(body, R0, R1, tp)[0] - _rv(body, R0, R1, tm)[0]) / (2 * eps)
        Rt, Wb = _rv(body, R0, R1, t)
        _, Ws = _rv(spat, R0, R1, t)
        scale = max(Rdot.abs().max().item(), 1.0)

        assert (Rdot - Rt @ Wb).abs().max().item() < 1e-6 * scale, f"t={tv}: Rdot != R_t Om_b"
        assert (Rdot - Ws @ Rt).abs().max().item() < 1e-6 * scale, f"t={tv}: Rdot != Om_s R_t"
        assert (Rdot - Wb @ Rt).abs().max().item() > 1e-2 * scale, f"t={tv}: swap not caught"
        assert (Rdot - Rt @ Ws).abs().max().item() > 1e-2 * scale, f"t={tv}: swap not caught"


# ---------------------------------------------------------------------------
# The integration step inverts the interpolant
# ---------------------------------------------------------------------------
def test_step_inverts_the_interpolant():
    """One step with the ground-truth average velocity takes R1 back to R0.

    The flow runs noise(t=1) -> data(t=0), so the whole-interval displacement
    is -w:   body  R0 == R1 exp(-[w_b]);   spatial  R0 == exp(-[w_s]) R1.
    """
    body, spat = _samplers()
    R0, R1 = _pair(8)
    t1 = torch.ones(B, dtype=DT)
    Rt_b, Wb = _rv(body, R0, R1, t1)
    _, Ws = _rv(spat, R0, R1, t1)
    assert (Rt_b - R1).abs().max().item() < 1e-11          # sanity: t=1 is R1

    back_body = R1 @ so3_exp(-Wb)
    back_spatial = spatial_so3_step(R1, Ws, -1.0)
    assert (back_body - R0).abs().max().item() < 1e-10, "body step does not invert"
    assert (back_spatial - R0).abs().max().item() < 1e-10, "spatial step does not invert"

    # mismatched frame/velocity pairings do NOT return to R0
    assert (spatial_so3_step(R1, Wb, -1.0) - R0).abs().max().item() > 1e-2
    assert ((R1 @ so3_exp(-Ws)) - R0).abs().max().item() > 1e-2


def test_multistep_integration_returns_to_R0():
    """With the (constant) ground-truth average velocity, any number of equal
    spatial steps lands on R0."""
    _, spat = _samplers()
    R0, R1 = _pair(12)
    _, Ws = _rv(spat, R0, R1, torch.ones(B, dtype=DT))
    for T in (1, 2, 5, 20):
        R = R1
        for _ in range(T):
            R = spatial_so3_step(R, Ws, -1.0 / T)
        assert (R - R0).abs().max().item() < 1e-10, f"T={T}"


def test_spatial_inference_matches_boundary_conversion():
    """spatial_meanflow_euler's native spatial update == converting to body at
    the model boundary and keeping the body update."""
    _, spat = _samplers()
    R0, R1 = _pair(13)
    _, Ws = _rv(spat, R0, R1, torch.ones(B, dtype=DT))
    w_sp = vee_operator_mat(Ws)
    g = torch.Generator().manual_seed(31)
    x1 = torch.randn(B, N, 3, generator=g, dtype=DT)
    v = torch.randn(B, N, 3, generator=g, dtype=DT)

    def model_fn(R, x, t, s):
        # a genuinely R-dependent spatial field, so the two paths could diverge
        return w_sp + 0.1 * R[..., 0, :], v

    for T in (1, 4, 10):
        native = spatial_meanflow_euler(model_fn, R_init=R1, x_init=x1, T=T)
        converted = spatial_meanflow_euler(model_fn, R_init=R1, x_init=x1, T=T,
                                           use_body_update=True)
        assert (native[0] - converted[0]).abs().max().item() < 1e-11, f"T={T} rot"
        assert (native[1] - converted[1]).abs().max().item() == 0.0, f"T={T} trans"


def test_spatial_inference_recovers_R0_with_ground_truth_field():
    """A perfect model (constant ground-truth spatial velocity) integrates R1 -> R0."""
    _, spat = _samplers()
    R0, R1 = _pair(14)
    _, Ws = _rv(spat, R0, R1, torch.ones(B, dtype=DT))
    w_sp = vee_operator_mat(Ws)
    x0 = torch.zeros(B, N, 3, dtype=DT)
    x1 = torch.randn(B, N, 3, generator=torch.Generator().manual_seed(41), dtype=DT)

    def model_fn(R, x, t, s):
        return w_sp, x1 - x0

    for T in (1, 3, 10):
        Rf, xf = spatial_meanflow_euler(model_fn, R_init=R1, x_init=x1, T=T)
        assert (Rf - R0).abs().max().item() < 1e-10, f"T={T} rotation"
        assert (xf - x0).abs().max().item() < 1e-12, f"T={T} translation"


def test_pair_entry_point_dispatches_to_the_override():
    """sample_location_and_velocity_by_se3_pair is inherited, but must pick up
    the spatial rotation branch; the translation branch must be identical."""
    body, spat = _samplers()
    R0, R1 = _pair(6)
    g = torch.Generator().manual_seed(13)
    x0 = torch.randn(B, N, 3, generator=g, dtype=DT)
    x1 = torch.randn(B, N, 3, generator=g, dtype=DT)
    t = torch.rand(B, generator=g, dtype=DT)

    kw = dict(R0=R0, R1=R1, x0=x0, x1=x1, t=t, case="base")
    _, Rt_b, xt_b, Wb, vt_b, _ = body.sample_location_and_velocity_by_se3_pair(**kw)
    _, Rt_s, xt_s, Ws, vt_s, _ = spat.sample_location_and_velocity_by_se3_pair(**kw)

    assert (Rt_b - Rt_s).abs().max().item() < 1e-11
    assert (xt_b - xt_s).abs().max().item() == 0.0, "translation must be frame-independent"
    assert (vt_b - vt_s).abs().max().item() == 0.0, "translation velocity must be frame-independent"
    assert (Ws - Rt_b @ Wb @ Rt_b.transpose(-1, -2)).abs().max().item() < 1e-11


if __name__ == "__main__":
    tests = [test_same_geodesic_in_both_frames, test_endpoints,
             test_velocities_are_conjugate, test_mixing_the_conventions_is_wrong,
             test_body_sampler_is_untouched, test_trajectory_tangent_composition_order,
             test_step_inverts_the_interpolant, test_multistep_integration_returns_to_R0,
             test_spatial_inference_matches_boundary_conversion,
             test_spatial_inference_recovers_R0_with_ground_truth_field,
             test_pair_entry_point_dispatches_to_the_override]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
