"""SPATIAL-frame (robotics) SE(3) semigroup-consistency loss.

Spatial-frame counterpart of `semigroup_se3_loss_ours` (paper Sec. "Semigroup
Formulation of SE(3)-MeanFlow").  The body-frame file is left untouched.

JVP-FREE and JACOBIAN-FREE.  The left/right-Jacobian question that governs
`spatial_meanflow_se3_loss.py` does not arise here — do not introduce one.

Derived from the average-velocity flow map, now in the SPATIAL convention

    Psi_{s->t}(R,x) = ( D(s,t) R, x + p(s,t) ),   D(s,t) = R_t R_s^T = exp((A^{s->t})^)

which is still a genuine two-parameter semigroup on SE(3), but composes in the
REVERSED order:

    BODY:     D(r,t) = D(r,s) D(s,t)          SPATIAL:  D(r,t) = D(s,t) D(r,s)

We regress the model's DIRECT one-step log-displacement on [s,t] onto the
stop-gradient COMPOSED two-step target through a random intermediate m in (s,t):

  (rotation, 3-vector / log space)
      L_rot   = || (t-s) A^avg_th(s,t,R_t) - sg( log( D(m,t) D(s,m) )^ ) ||^2
  (translation — abelian, IDENTICAL to the body version)
      L_trans = || (t-s) v^avg_th(s,t,x_t) - sg( (m-s)v^avg_th(s,m) + (t-m)v^avg_th(m,t) ) ||^2

Intermediate state by stepping BACK the near segment [m,t]; in the spatial
frame the step back LEFT-multiplies:

      R_m = exp(-(t-m) A^avg_th(m,t,R_t)^) R_t ,   x_m = x_t - (t-m) v^avg_th(m,t,x_t).

Exactly two lines differ from the body version:

    R_m      = Rt @ exp_so3(-A_mt)                    ->  exp_so3(-A_mt) @ Rt
    A_st_tgt = log_so3(exp_so3(A_sm) @ exp_so3(A_mt)) ->  log_so3(exp_so3(A_mt) @ exp_so3(A_sm))

KEY (unchanged): the normalization scalar (t-s) stays OUTSIDE log(exp.exp) -> BCH cross
term preserved AND no 1/(t-s)^2 blow-up.  Curvature is exact: the composition identity is
group associativity; BCH only matters because we keep log(exp.exp) un-collapsed.

------------------------------------------------------------------------------
INTERFACE — identical to `semigroup_se3_loss_ours`, ROTMAT only.
  forward(model_fn, *, Rt, xt, t, s, ...) -> {"L_rot": (B,), "L_trans": (B,), "final_rigids": (x0,R0), ...}
  model_fn(R, x, our_t, our_s) -> (A_out, v_out, x0, R0).  Time args LARGER first (our_t >= our_s).
  A_out is the SPATIAL rotation velocity (body and spatial are related by
  w_spatial = R_t @ w_body).
  Convention (OURS): our_t=1 noise, our_t=0 data; paper t=our_t, s=our_s, m in (our_s, our_t).
  L_rot/L_trans are summed over residues+components (B,); the trainer divides by loss_denom.

REGULAR-t ONLY.  The body-frame file splits this into a small-t parent (whose
model returns t*velocity, so A^avg = A_out / from-time) and a regular-t subclass
that overrides only `_avg`.  That split is dropped here: small-t exists for
ENDPOINT-parameterised heads, and the grasp field is a VELOCITY head, so
`A_out` IS the average velocity and no division is ever needed.  The body-frame
small-t class remains in `se3meanflow/loss/history/semigroup_se3_loss_ours.py`.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn

from se3meanflow.utilities.so3_geometry import exp_so3, log_so3


# Inlined (not imported from the archived body-frame module) so that nothing
# live depends on se3meanflow/loss/history/.
def _b1(z: torch.Tensor, B: int, device, dtype) -> torch.Tensor:
    """-> (B, 1)."""
    z = z.to(device=device, dtype=dtype)
    if z.dim() == 0:
        z = z.expand(B)
    if z.dim() == 1:
        z = z.view(B, 1)
    return z


class SpatialSE3SemigroupLoss(nn.Module):
    """Spatial semigroup loss: model_fn returns the average velocity directly.

    `model_fn(R, x, our_t, our_s) -> (A_out, v_out, x0, R0)` with `A_out` the
    SPATIAL average rotation velocity over [our_s, our_t] — no t-scaling.
    """

    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        model_fn: Callable[..., Tuple[torch.Tensor, ...]],
        *,
        Rt: torch.Tensor,
        xt: torch.Tensor,
        t: torch.Tensor,
        s: torch.Tensor,
        m: Optional[torch.Tensor] = None,                 # intermediate; default m ~ U(s,t)
        Omegat: Optional[torch.Tensor] = None,            # interface-compat (unused)
        v_target: Optional[torch.Tensor] = None,          # interface-compat (unused)
        alpha: Optional[torch.Tensor] = None,             # interface-compat (unused)
        trans_scale: float = 1.0,
        return_avg_velocities: bool = False,
        **kw: Any,
    ) -> Dict[str, Any]:
        if Rt.ndim != 4 or Rt.shape[-2:] != (3, 3):
            raise ValueError(f"Rt must be (B,N,3,3), got {tuple(Rt.shape)}")
        B, N = Rt.shape[:2]
        device, dtype = Rt.device, Rt.dtype

        # SO(3) numerics are fp32-fragile -> no autocast (same as the body version).
        with torch.amp.autocast("cuda", enabled=False):
            t = _b1(t, B, device, dtype)
            s = _b1(s, B, device, dtype)
            if torch.any(s > t + 1e-6):
                raise ValueError("semigroup loss requires s <= t (our_s <= our_t) for every sample")
            if m is None:
                u = torch.rand(B, 1, device=device, dtype=dtype)
                m = s + u * (t - s)                        # m ~ U(s, t)
            else:
                m = _b1(m, B, device, dtype)
            t3 = t.view(B, 1, 1); s3 = s.view(B, 1, 1); m3 = m.view(B, 1, 1)

            # ── COMPOSED target (no grad): near [m,t] -> step back -> far [s,m] -> compose. ──
            with torch.no_grad():
                near = model_fn(Rt, xt, t, m)                       # (A_out, v_out, x0, R0)
                A_avg_mt, v_avg_mt = near[0], near[1]
                A_mt = (t3 - m3) * A_avg_mt                         # A^{m->t} = (t-m) A^avg(m,t)
                p_mt = (t3 - m3) * v_avg_mt                         # p^{m->t}
                # SPATIAL step back: exp(-(A^{m->t})^) R_t  (left multiplication)
                R_m = exp_so3(-A_mt) @ Rt
                x_m = xt - p_mt                                     # abelian, unchanged
                far = model_fn(R_m, x_m, m, s)
                A_avg_sm, v_avg_sm = far[0], far[1]
                A_sm = (m3 - s3) * A_avg_sm                         # A^{s->m} = (m-s) A^avg(s,m)
                p_sm = (m3 - s3) * v_avg_sm                         # p^{s->m}
                # SPATIAL composition: D(s,t) = D(m,t) D(s,m)  — reversed vs body.
                # Scalar (t-s) stays outside the log, so the BCH cross term survives.
                A_st_tgt = log_so3(exp_so3(A_mt) @ exp_so3(A_sm))   # (B,N,3)
                p_st_tgt = p_sm + p_mt                              # (B,N,3) abelian

            # ── DIRECT one-step prediction (the ONLY gradient-tracked path): [s,t]. ──
            direct = model_fn(Rt, xt, t, s)
            A_avg_st, v_avg_st = direct[0], direct[1]
            A_st_dir = (t3 - s3) * A_avg_st                         # (t-s) A^avg(s,t)
            p_st_dir = (t3 - s3) * v_avg_st
            final_rigids = direct[2:] if len(direct) > 2 else None  # (x0,R0) pass-through

            # ── losses: 3-vector L2 on the log-displacement. ──
            rot_err = A_st_dir - A_st_tgt                          # target already detached
            trans_err = (p_st_dir - p_st_tgt) * trans_scale
            L_rot = rot_err.pow(2).sum(-1).sum(1)                  # (B,)
            L_trans = trans_err.pow(2).sum(-1).sum(1)              # (B,)

        return {
            "L_rot": L_rot,
            "L_trans": L_trans,
            "final_rigids": final_rigids,
            "A_avg": A_avg_st if return_avg_velocities else None,
            "v_avg": v_avg_st if return_avg_velocities else None,
            "A_st_tgt": A_st_tgt,
            "p_st_tgt": p_st_tgt,
        }

