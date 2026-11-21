"""SPATIAL-frame (robotics) MeanFlow inference — Euler integration on SE(3).

Spatial-frame counterpart of the ODE loop in
`se3meanflow.models.meanflow.MeanFlowSE3.inference`, which is left unchanged.
Model-agnostic: takes a `model_fn` callback, like the rest of this subpackage.

WHAT CHANGES vs THE BODY LOOP
-----------------------------
Only the rotation update:

    body     Rt = Rt @ so3_exp(-dt * hat(A))
    spatial  Rt = so3_exp(-dt * hat(A)) @ Rt

The translation update `xt = xt - dt * v` is unchanged (R^3 is abelian), and so
is the time grid.  Use this when the net was TRAINED with the spatial
convention, i.e. with

    se3meanflow.utilities.spatial_se3_sampler.SpatialSE3MeanFlowSampler
    se3meanflow.loss.spatial_meanflow_se3_loss.SE3NMeanFlowLoss(frame="spatial")

Feeding a spatially-trained net into the body loop (or vice versa) is silently
wrong: the two updates differ by O(1), not by a rounding error.

EQUIVALENT ALTERNATIVE
----------------------
Because  exp(dt[A_sp]) R == R exp(dt[R^T A_sp]), you may instead convert the
model's output to body at the boundary (`A <- R^T A`) and keep the existing
body loop; it is not an approximation.  `use_body_update=True` below takes that
path so the two can be compared directly.  (The grasp adapter uses exactly this
conversion in its samplers.)

WHAT DOES NOT NEED A SPATIAL VARIANT
------------------------------------
`alphaflow_rotmat.py` in this same subpackage consumes predicted ENDPOINTS
(`pred_R`), which carry no frame, and pairs a body log with a body exp.  Since
R_t exp(c log(R_t^T R_1)) == exp(c log(R_1 R_t^T)) R_t, it is frame-agnostic as
written.  See `tests/test_inference_frames.py`.
"""
from __future__ import annotations

from typing import Callable, Optional, Tuple

import torch

from se3meanflow.utilities.so3_geometry import hat_operator_mat, so3_exp
from se3meanflow.utilities.spatial_so3_geometry import spatial_so3_step


def spatial_meanflow_euler(
    model_fn: Callable[..., Tuple[torch.Tensor, torch.Tensor]],
    *,
    R_init: torch.Tensor,
    x_init: torch.Tensor,
    T: int = 10,
    use_body_update: bool = False,
    return_traj: bool = False,
):
    """Integrate the average-velocity field from noise (t=1) to data (t=0).

    Args:
        model_fn:  callable(R, x, t, s) -> (A_avg, v_avg).
                   A_avg: (B,N,3) SPATIAL rotation velocity (world frame).
                   v_avg: (B,N,3) translation velocity.
        R_init:    (B,N,3,3) rotations at t=1 (noise).
        x_init:    (B,N,3)   translations at t=1.
        T:         number of Euler steps.
        use_body_update: if True, convert A to the body frame at the model
                   boundary (A <- R^T A) and use the body update instead. The
                   result is mathematically identical; useful for A/B checks.
        return_traj: also return the list of (R, x) states, oldest first.

    Returns:
        (R_final, x_final), or ((R_final, x_final), traj) if return_traj.
    """
    if R_init.ndim != 4 or R_init.shape[-2:] != (3, 3):
        raise ValueError(f"R_init must be (B,N,3,3), got {tuple(R_init.shape)}")
    if T < 1:
        raise ValueError(f"T must be >= 1, got {T}")

    Rt, xt = R_init, x_init
    B = Rt.shape[0]
    traj = [(Rt, xt)] if return_traj else None

    for k in range(T, 0, -1):
        t = torch.full((B,), k / T, device=Rt.device, dtype=Rt.dtype)
        s = torch.full_like(t, (k - 1) / T)
        dt = 1.0 / T

        A_avg, v_avg = model_fn(Rt, xt, t, s)

        if use_body_update:
            # spatial -> body at the boundary, then the body update.
            A_body = torch.einsum("...ji,...j->...i", Rt, A_avg)
            Rt = Rt @ so3_exp(-dt * hat_operator_mat(A_body))
        else:
            Rt = spatial_so3_step(Rt, A_avg, -dt)
        xt = xt - dt * v_avg

        if return_traj:
            traj.append((Rt, xt))

    return ((Rt, xt), traj) if return_traj else (Rt, xt)


@torch.no_grad()
def spatial_meanflow_inference(
    net,
    *,
    R1: torch.Tensor,
    x1: torch.Tensor,
    T: int = 10,
    aug_cond=None,
    use_body_update: bool = False,
):
    """Convenience wrapper matching `MeanFlowSE3.inference`'s net signature.

    `net(R, x, times=(t, s), aug_cond=...)` must return the raw instantaneous
    (A_avg, v_avg) with A_avg in the SPATIAL frame.
    """
    def model_fn(R, x, t, s):
        return net(R, x, times=(t, s), aug_cond=aug_cond)

    return spatial_meanflow_euler(
        model_fn, R_init=R1, x_init=x1, T=T, use_body_update=use_body_update,
    )
