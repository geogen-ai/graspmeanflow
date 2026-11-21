"""Pin the SPATIAL code to the paper's SO(3) background section, formula by formula.

Each test names the equation it checks, so if the paper is revised the mismatch
surfaces here rather than in a training run.  Everything below is the SPATIAL
(world-frame) convention the paper uses.

Run: pytest tests/test_paper_so3_formulas.py -q
"""
import torch

from se3meanflow.utilities.so3_geometry import (
    hat_operator_mat,
    log_so3,
    so3_exp,
    so3_geodesic_distance,
    vee_operator_mat,
)
from se3meanflow.utilities.spatial_so3_geometry import (
    spatial_compose,
    spatial_so3_geodesic,
    spatial_so3_interpolant,
    spatial_tangent,
    spatial_transport,
    spatial_velocity_from_log,
)

DT = torch.float64
B, N = 6, 4


def _haar(*shape, seed):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(*shape, 3, 3, generator=g, dtype=DT)
    Q, R = torch.linalg.qr(A)
    Q = Q * torch.sign(torch.diagonal(R, dim1=-2, dim2=-1)).unsqueeze(-2)
    flat = Q.reshape(-1, 3, 3)
    neg = torch.det(flat) < 0
    flat[neg, :, 0] = -flat[neg, :, 0]
    return flat.reshape(*shape, 3, 3)


def _vec(*shape, seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, 3, generator=g, dtype=DT) * scale


def test_tangent_space_is_omega_hat_times_R():
    """T_R SO(3) = { [w] R }, and [w]R R^T is skew (so the curve stays on SO(3)).

        d/dt (R R^T) = [w] R R^T + R R^T [w]^T = [w] + [w]^T = 0
    """
    R, w = _haar(B, N, seed=1), _vec(B, N, seed=2)
    V = spatial_tangent(R, w)                      # [w] R
    assert (V - hat_operator_mat(w) @ R).abs().max().item() == 0.0
    S = V @ R.transpose(-1, -2)                    # must be skew
    assert (S + S.transpose(-1, -2)).abs().max().item() < 1e-13


def test_ode_solution_is_exp_t_omega_times_R0():
    """Constant w  =>  R_t = Exp(t[w]) R_0, verified as an ODE by finite difference."""
    R0, w = _haar(B, N, seed=3), _vec(B, N, seed=4, scale=0.8)
    eps = 1e-6
    for tv in (0.0, 0.3, 0.7, 1.0):
        t = torch.full((B,), tv, dtype=DT)
        Rt = spatial_so3_interpolant(R0, w, t)
        assert (Rt - so3_exp(tv * w) @ R0).abs().max().item() < 1e-13
        # dR/dt == [w] R_t
        tp = torch.full((B,), tv + eps, dtype=DT)
        tm = torch.full((B,), tv - eps, dtype=DT)
        fd = (spatial_so3_interpolant(R0, w, tp)
              - spatial_so3_interpolant(R0, w, tm)) / (2 * eps)
        assert (fd - spatial_tangent(Rt, w)).abs().max().item() < 1e-6 * max(
            fd.abs().max().item(), 1.0), f"t={tv}"
        # and stays on SO(3)
        I = torch.eye(3, dtype=DT).expand_as(Rt)
        assert (Rt @ Rt.transpose(-1, -2) - I).abs().max().item() < 1e-13
        assert (torch.det(Rt) - 1).abs().max().item() < 1e-13


def test_geodesic_between_R0_and_R1():
    """Exp([w]) = R_1 R_0^T   =>   R_t = Exp(t log(R_1 R_0^T)) R_0, R_0 at t=0, R_1 at t=1."""
    R0, R1 = _haar(B, N, seed=5), _haar(B, N, seed=6)
    w = spatial_velocity_from_log(R0, R1)                 # log(R1 R0^T), skew
    assert (so3_exp(w) - R1 @ R0.transpose(-1, -2)).abs().max().item() < 1e-11
    z, o = torch.zeros(B, dtype=DT), torch.ones(B, dtype=DT)
    assert (spatial_so3_geodesic(R0, R1, z) - R0).abs().max().item() < 1e-12
    assert (spatial_so3_geodesic(R0, R1, o) - R1).abs().max().item() < 1e-11
    t = torch.full((B,), 0.4, dtype=DT)
    assert (spatial_so3_geodesic(R0, R1, t)
            - so3_exp(0.4 * vee_operator_mat(w)) @ R0).abs().max().item() < 1e-11


def test_bi_invariant_inner_product():
    """<[w1]R, [w2]R>_R = (1/2) tr([w1]^T [w2]) = w1^T w2, invariant on both sides.

    This is why the rotation loss is taken in the Lie algebra: ||w_a - w_b||^2 in
    this metric IS the squared tangent distance, and equals
    0.5*||hat(w_a) - hat(w_b)||_F^2.
    """
    R = _haar(B, N, seed=7)
    w1, w2 = _vec(B, N, seed=8), _vec(B, N, seed=9)
    W1, W2 = hat_operator_mat(w1), hat_operator_mat(w2)

    half_tr = 0.5 * torch.einsum("...ij,...ij->...", W1, W2)     # (1/2) tr(W1^T W2)
    dot = (w1 * w2).sum(-1)
    assert (half_tr - dot).abs().max().item() < 1e-12

    # the loss identity that follows
    lie = ((w1 - w2) ** 2).sum(-1)
    frob = 0.5 * ((W1 - W2) ** 2).sum((-1, -2))
    assert (lie - frob).abs().max().item() < 1e-12

    # bi-invariance: <[w1]R, [w2]R> does not depend on R, and left-translating
    # the frame conjugates both arguments without changing the product
    Q = _haar(1, 1, seed=10)
    qw1 = torch.einsum("...ij,...j->...i", Q, w1)
    qw2 = torch.einsum("...ij,...j->...i", Q, w2)
    assert ((qw1 * qw2).sum(-1) - dot).abs().max().item() < 1e-12


def test_geodesic_distance_formula():
    """dist(R0,R1) = (1/sqrt2)||log(R1 R0^T)||_F = ||log(R1 R0^T)^vee||_2 = the angle."""
    R0, R1 = _haar(B, N, seed=11), _haar(B, N, seed=12)
    W = spatial_velocity_from_log(R0, R1)                 # log(R1 R0^T)
    frob = W.norm(dim=(-2, -1)) / (2 ** 0.5)
    vee = vee_operator_mat(W).norm(dim=-1)
    assert (frob - vee).abs().max().item() < 1e-12
    assert (vee - so3_geodesic_distance(R0, R1)).abs().max().item() < 1e-9
    # it IS the rotation angle
    tr = torch.diagonal(R1 @ R0.transpose(-1, -2), dim1=-2, dim2=-1).sum(-1)
    ang = torch.acos(((tr - 1) / 2).clamp(-1, 1))
    assert (vee - ang).abs().max().item() < 1e-9


def test_time_ordered_exponential_is_the_transport():
    """T exp(int_s^t [w] dt) = R_t R_s^T = D(s,t), and D(r,t) = D(s,t) D(r,s).

    The composition order is the SPATIAL one (reversed from the body frame);
    it is group associativity, not an approximation.
    """
    Rr, Rs, Rt = _haar(B, N, seed=13), _haar(B, N, seed=14), _haar(B, N, seed=15)
    D_rs = spatial_transport(Rr, Rs)
    D_st = spatial_transport(Rs, Rt)
    D_rt = spatial_transport(Rr, Rt)
    assert (D_st - Rt @ Rs.transpose(-1, -2)).abs().max().item() == 0.0
    assert (spatial_compose(D_rs, D_st) - D_rt).abs().max().item() < 1e-12
    # the body order is NOT the spatial composition
    assert (D_rs @ D_st - D_rt).abs().max().item() > 1e-2

    # constant w: the time-ordered exponential collapses to exp((t-s)[w])
    w = _vec(B, N, seed=16, scale=0.7)
    R0 = _haar(B, N, seed=17)
    s, t = 0.25, 0.75
    Rs_ = spatial_so3_interpolant(R0, w, torch.full((B,), s, dtype=DT))
    Rt_ = spatial_so3_interpolant(R0, w, torch.full((B,), t, dtype=DT))
    assert (spatial_transport(Rs_, Rt_) - so3_exp((t - s) * w)).abs().max().item() < 1e-12


def test_log_so3_is_the_vee_of_the_matrix_log():
    """log_so3 returns log(R)^vee, i.e. exp(hat(log_so3(R))) == R."""
    R = _haar(B, N, seed=18)
    assert (so3_exp(log_so3(R)) - R).abs().max().item() < 1e-10


if __name__ == "__main__":
    for fn in (test_tangent_space_is_omega_hat_times_R,
               test_ode_solution_is_exp_t_omega_times_R0,
               test_geodesic_between_R0_and_R1,
               test_bi_invariant_inner_product,
               test_geodesic_distance_formula,
               test_time_ordered_exponential_is_the_transport,
               test_log_so3_is_the_vee_of_the_matrix_log):
        fn()
        print(f"PASS {fn.__name__}")
