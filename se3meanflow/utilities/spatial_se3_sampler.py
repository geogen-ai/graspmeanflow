"""SPATIAL-frame (robotics) SE(3) interpolant / sampler.

Spatial-frame counterpart of `se3_sampler.SE3MeanFlowSampler`.  That file is
left byte-for-byte unchanged; this one subclasses it and overrides exactly one
method, `sample_rotation_and_velocity`.

THE FOUR SITES THAT MUST AGREE
------------------------------
                     BODY (protein)                SPATIAL (robotics)
  data velocity      w = log(R0^T R1)^vee          w = log(R1 R0^T)^vee
  interpolant        R_t = R0 exp(t[w])            R_t = exp(t[w]) R0
  integration step   R <- R exp(dt[A])             R <- exp(dt[A]) R
  JVP tangent        Rdot = R_t [w]                Rdot = [w] R_t

R_t IS THE SAME POINT IN BOTH FRAMES -- but only because the velocity's
definition changes together with the multiplication order:

    w_spatial = R0 . w_body   =>   exp(t[w_sp]) R0 = R0 exp(t[w_b]) R0^T R0
                                                   = R0 exp(t[w_b])

Change one without the other and you trace a DIFFERENT curve (empirically ~0.6
absolute error at t=0.4, i.e. not a subtle bug).  `tests/test_se3_sampler_frames.py`
asserts both the agreement and the two ways of breaking it.

Everything else is frame-independent and is inherited unchanged: the
translation branch (R^3 is abelian), the SE(3)-OT pairing (its cost uses the
bi-invariant geodesic distance), and the IGSO(3) noise (its density depends
only on the geodesic angle, so left and right perturbation induce the same law).

Matching loss: `se3meanflow.loss.spatial_meanflow_se3_loss.SE3NMeanFlowLoss`
(default `frame="spatial"`, hence the LEFT Jacobian).
Matching sampler: `se3meanflow.inference.spatial_meanflow_inference`.
"""
from __future__ import annotations

import torch

from .se3_sampler import SE3MeanFlowSampler, SO3MeanFlowSampler
from .spatial_so3_geometry import (
    spatial_so3_interpolant,
    spatial_so3_step,
    spatial_velocity_from_log,
)

# Re-exported for callers that only import the sampler.
spatial_so3_velocity = spatial_velocity_from_log

__all__ = [
    "SpatialSE3MeanFlowSampler",
    "SpatialSO3MeanFlowSampler",
    "spatial_so3_interpolant",
    "spatial_so3_step",
    "spatial_so3_velocity",
    "spatial_velocity_from_log",
]


class SpatialSE3MeanFlowSampler(SE3MeanFlowSampler):
    """SE(3) sampler with the SPATIAL rotation convention.

    Drop-in for `SE3MeanFlowSampler`: same constructor and same public methods.
    Only the rotation branch differs; `sample_trans_and_velocity`,
    `sample_location_and_velocity_by_se3_pair` and the OT pairing are inherited
    verbatim (the pair entry point dispatches through this override).
    """

    def sample_rotation_and_velocity(
        self,
        R0: torch.Tensor,
        R1: torch.Tensor,
        t: torch.Tensor,
        obtain_zt: bool = False,   # add randomness to the interpolated rotation
    ):
        """Spatial geodesic interpolant + spatial rotation velocity.

        Returns (t, zRt, Omegat) with Omegat a (B,n,3,3) skew matrix holding the
        SPATIAL velocity log(R1 R0^T).  The returned Rt is identical to the
        body-frame sampler's Rt -- same geodesic, different parameterisation.
        """
        Omegat = spatial_so3_velocity(R0, R1)
        Rt = spatial_so3_interpolant(R0, Omegat, t)
        zRt = self.sample_zRt_from_Rt(Rt, t) if obtain_zt else Rt
        return t, zRt, Omegat


class SpatialSO3MeanFlowSampler(SO3MeanFlowSampler):
    """SO(3)-only spatial sampler (no translation branch)."""

    def sample_location_and_velocity(
        self,
        R0: torch.Tensor,
        R1: torch.Tensor,
        t: torch.Tensor | None = None,
        case: str = "base",
        obtain_zt: bool = False,
    ):
        B = R0.shape[0]
        if t is None:
            t = torch.rand(B, device=R0.device, dtype=R0.dtype)

        if case == "base":
            R0_new, R1_new = R0, R1
        elif case == "ot":
            R0_new, R1_new = self.OTsampler.sample(R0, R1)
        else:
            raise ValueError(f"Unknown case: {case}. Use 'ot' or 'base'.")

        vt_lie = spatial_so3_velocity(R0_new, R1_new)
        Rt = spatial_so3_interpolant(R0_new, vt_lie, t)
        zRt = self.sample_zRt_from_Rt(Rt, t) if obtain_zt else Rt
        return t, zRt, vt_lie
