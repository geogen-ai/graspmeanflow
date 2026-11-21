"""SPATIAL-frame (robotics) SO(3) primitives.

`so3_geometry.py` is the BODY-frame (protein) module and is left untouched
apart from additive helpers.  Everything here is its spatial counterpart, in
one place so the convention cannot drift apart across call sites.

THE CONVENTION TABLE
--------------------
                     BODY (so3_geometry.py)          SPATIAL (this file)
  trajectory         Rdot = R [w]                    Rdot = [w] R
  transport          D(s,t) = R_s^T R_t              D(s,t) = R_t R_s^T
  composition        D(s,t) = D(s,m) D(m,t)          D(s,t) = D(m,t) D(s,m)
  data velocity      w = log(R0^T R1)^vee            w = log(R1 R0^T)^vee
  interpolant        R_t = R0 exp(t[w])              R_t = exp(t[w]) R0
  integration step   R <- R exp(dt[A])               R <- exp(dt[A]) R
  Jacobian           J_r  (right_jacobian_SO3)       J_l  (left_jacobian_SO3)

The Jacobian row is FORCED, not a style choice.  Differentiating D(a(t)) = exp([a]):

    d/dt D = D . [J_r(a) . da/dt]  =  [J_l(a) . da/dt] . D

so a body tangent pairs with J_r and a spatial tangent with J_l.  Mixing them
is a silent bug: J_l(a)v = J_r(a)v whenever v is parallel to a (because
[a]a = 0), which is exactly the situation at the optimum of a geodesic -- so the
loss value at the optimum is unaffected and only off-optimum values and
gradients differ.  `tests/test_so3_jacobian_frames.py` pins the binding down by
finite difference.

R_t IS THE SAME POINT IN BOTH FRAMES.  What changes is the velocity's
definition, and it must change TOGETHER with the multiplication order:

    w_spatial = R0 . w_body   =>   exp(t[w_sp]) R0 == R0 exp(t[w_b])

Changing one alone traces a different curve (~0.6 absolute error at t=0.4).
`tests/test_se3_sampler_frames.py::test_mixing_the_conventions_is_wrong` asserts
both the agreement and the two ways of breaking it.

WHAT IS FRAME-FREE (do NOT duplicate these)
-------------------------------------------
  * `so3_exp` / `_so3_log` / `log_so3` -- the exp and log maps themselves.
  * `so3_geodesic_distance`, `so3_riemannian_distance_logm` -- bi-invariant.
  * `hat_operator_mat` / `vee_operator*` -- pure basis maps.
  * everything on R^3 (translation), and the SE(3)-OT pairing.
  * IGSO(3) noise: its density depends only on the geodesic angle, so left and
    right perturbation induce the same law.
"""
from __future__ import annotations

import torch

from .so3_geometry import (
    _so3_log,
    hat_operator_mat,
    left_jacobian_SO3,
    log_so3,
    so3_exp,
)

# The spatial frame's Jacobian, named for the frame rather than the side.
# Alias, not a copy: `left_jacobian_SO3` IS J_l (verified by finite difference
# in tests/test_so3_jacobian_frames.py).
spatial_jacobian_SO3 = left_jacobian_SO3


# ---------------------------------------------------------------------------
# Frame conversion
# ---------------------------------------------------------------------------

def body_to_spatial(R: torch.Tensor, w_body: torch.Tensor) -> torch.Tensor:
    """w_spatial = R . w_body   (Ad_R applied to a body velocity).

    Accepts (...,3) vectors or (...,3,3) skew matrices and returns the same
    kind. For matrices this is the conjugation R W R^T, which is the same map
    since hat(R v) = R hat(v) R^T.
    """
    if w_body.shape[-2:] == (3, 3):
        return R @ w_body @ R.transpose(-1, -2)
    return torch.einsum("...ij,...j->...i", R, w_body)


def spatial_to_body(R: torch.Tensor, w_spatial: torch.Tensor) -> torch.Tensor:
    """w_body = R^T . w_spatial  (inverse of :func:`body_to_spatial`)."""
    if w_spatial.shape[-2:] == (3, 3):
        return R.transpose(-1, -2) @ w_spatial @ R
    return torch.einsum("...ji,...j->...i", R, w_spatial)


# ---------------------------------------------------------------------------
# Data velocity
# ---------------------------------------------------------------------------

def spatial_velocity_from_log(R0: torch.Tensor, R1: torch.Tensor,
                              t=None) -> torch.Tensor:
    """Spatial data velocity  log(R1 R0^T)  as a (...,3,3) SKEW MATRIX.

    Body counterpart: `so3_geometry.so3_velocity_from_log` = log(R0^T R1).
    Related by  w_spatial = R0 . w_body  (and note R0 w = R_t w = R1 w along the
    geodesic, since exp(c[w]) w = w -- so the spatial velocity is constant in t,
    exactly like the body one).

    `t` is accepted and ignored, mirroring the body signature: the geodesic has
    constant speed so the velocity does not depend on t.
    """
    return _so3_log(R1 @ R0.transpose(-1, -2))


def spatial_log_velocity(R0: torch.Tensor, R1: torch.Tensor) -> torch.Tensor:
    """Same as :func:`spatial_velocity_from_log` but returning a (...,3) VECTOR."""
    return log_so3(R1 @ R0.transpose(-1, -2))


# ---------------------------------------------------------------------------
# Interpolant
# ---------------------------------------------------------------------------

def spatial_so3_interpolant(R0: torch.Tensor, Omegat: torch.Tensor,
                            t: torch.Tensor) -> torch.Tensor:
    """Spatial geodesic interpolant  R_t = exp(t[w]) R0.

    `Omegat` must be the SPATIAL velocity -- a (...,3) vector or (...,3,3) skew
    matrix from :func:`spatial_velocity_from_log`.  `t` is (B,) and is broadcast
    over the leading dims.

    Body counterpart: ``R0 @ so3_exp(t * Omegat)`` with the BODY velocity.
    """
    t_bcast = t.reshape(t.shape[0], *([1] * (Omegat.ndim - 1)))
    return so3_exp(t_bcast * Omegat) @ R0


def spatial_so3_geodesic(R0: torch.Tensor, R1: torch.Tensor,
                         t: torch.Tensor) -> torch.Tensor:
    """Geodesic from R0 (t=0) to R1 (t=1), spatial parameterisation.

    Returns the SAME curve as `so3_geometry.so3_geodesic`; only the internal
    parameterisation differs.  Provided so a spatial call site never has to mix
    in a body-frame helper.
    """
    return spatial_so3_interpolant(R0, spatial_velocity_from_log(R0, R1), t)


# ---------------------------------------------------------------------------
# Trajectory tangent and integration step
# ---------------------------------------------------------------------------

def spatial_tangent(R: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Trajectory tangent  Rdot = [w] R  for a spatial velocity `w`.

    This is the JVP direction the spatial MeanFlow loss differentiates along.
    Body counterpart: ``R @ hat(w)``.
    """
    W = w if w.shape[-2:] == (3, 3) else hat_operator_mat(w)
    return W @ R


def spatial_so3_step(R: torch.Tensor, A: torch.Tensor, dt) -> torch.Tensor:
    """One SPATIAL ODE step  R <- exp(dt[A]) R.

    `A` is a (...,3) world-frame velocity (or a (...,3,3) skew matrix); `dt` is
    a scalar or broadcastable tensor.  The generative flow runs noise(t=1) ->
    data(t=0), so pass a NEGATIVE dt when integrating it.

    Body counterpart: ``R @ so3_exp(dt * hat(A))``.

    Equivalent boundary form -- converting to body at the model boundary and
    keeping a body step gives the identical result:

        exp(dt[A_sp]) R == R exp(dt[R^T A_sp])

    (verified in `tests/test_inference_frames.py`), so converting at the model
    boundary is exact rather than an approximation.

    `dt` is scaled onto `A` in whatever representation `A` arrives in, so it must
    broadcast against `A` -- e.g. `(B,1)` for a `(B,3)` velocity, `(B,1,1)` for a
    `(B,N,3)` one.  Scaling before the hat map (rather than after) keeps the
    caller's shapes the same as the body-frame form `R @ so3_exp(dt * A)`.
    """
    return so3_exp(dt * A) @ R


# ---------------------------------------------------------------------------
# Transport / composition
# ---------------------------------------------------------------------------

def spatial_transport(R_s: torch.Tensor, R_t: torch.Tensor) -> torch.Tensor:
    """D(s,t) = R_t R_s^T, the spatial transport over [s,t] (a rotation matrix).

    Body counterpart: ``R_s^T @ R_t``.  Related by  D_sp = R_s D_body R_s^T.
    """
    return R_t @ R_s.transpose(-1, -2)


def spatial_compose(D_sm: torch.Tensor, D_mt: torch.Tensor) -> torch.Tensor:
    """Spatial semigroup composition  D(s,t) = D(m,t) D(s,m)  -- REVERSED vs body.

    Body counterpart: ``D_sm @ D_mt``.
    """
    return D_mt @ D_sm


def spatial_step_back(R_t: torch.Tensor, A_mt: torch.Tensor) -> torch.Tensor:
    """Step back along the trajectory:  R_m = exp(-[A^{m->t}]) R_t.

    Body counterpart: ``R_t @ exp_so3(-A_mt)``.  Note both frames land on the
    SAME R_m when A is expressed in the matching frame.
    """
    W = A_mt if A_mt.shape[-2:] == (3, 3) else hat_operator_mat(A_mt)
    return so3_exp(-W) @ R_t
