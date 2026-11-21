"""OUR SE(3) semigroup-consistency loss (paper Sec. "Semigroup Formulation of SE(3)-MeanFlow").

JVP-FREE and left-Jacobian-FREE. Derived from the average-velocity flow map
    Psi_{s->t}(R,x) = ( R D(s,t), x + p(s,t) ),   D(s,t)=R_s^T R_t=exp((A^{s->t})^),
which is a genuine two-parameter semigroup on SE(3) (Prop.: Psi_{s->t} o Psi_{r->s}=Psi_{r->t}).
We regress the model's DIRECT one-step log-displacement on [s,t] onto the stop-gradient
COMPOSED two-step target through a random intermediate m in (s,t):

  (rotation, 3-vector / log space, paper Eq. sg-rot-loss)
      L_rot   = || (t-s) A^avg_th(s,t,R_t) - sg( log( D(s,m) D(m,t) )^ ) ||^2
  (translation, paper Eq. sg-trans-loss)
      L_trans = || (t-s) v^avg_th(s,t,x_t) - sg( (m-s)v^avg_th(s,m) + (t-m)v^avg_th(m,t) ) ||^2

Intermediate state by stepping BACK the near segment [m,t] (paper Eq. sg-intermediate):
      R_m = R_t exp(-(t-m) A^avg_th(m,t,R_t)^),   x_m = x_t - (t-m) v^avg_th(m,t,x_t).

KEY: the normalization scalar (t-s) stays OUTSIDE log(exp.exp) (paper remark) -> BCH cross
term preserved AND no 1/(t-s)^2 blow-up (we regress the bounded log-DISPLACEMENT, not the
velocity). Curvature is exact: D(r,t)=D(r,s)D(s,t) is group associativity; BCH only matters
because we keep log(exp.exp) un-collapsed (which we do).

------------------------------------------------------------------------------
INTERFACE — mimics ProteinSE3AlphaFlowLoss (alphaflow_se3_loss.py), ROTMAT only.
  forward(model_fn, *, Rt, xt, t, s, ...) -> {"L_rot": (B,), "L_trans": (B,), "final_rigids": (x0,R0), ...}
  model_fn(R, x, our_t, our_s) -> (A_out, v_out, x0, R0).  Time args LARGER first (our_t >= our_s).
  Convention (OURS): our_t=1 noise, our_t=0 data; paper t=our_t, s=our_s, m in (our_s, our_t).
  L_rot/L_trans are summed over residues+components (B,); the trainer divides by loss_denom.

SMALL-T mode (this base class): model returns t*velocity  (A_out = t*A^avg, v_out = t*v^avg),
so A^avg = A_out / (from-time).  REGULAR-t mode (subclass below): model returns velocity directly.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn

from se3meanflow.utilities.so3_geometry import exp_so3, log_so3


def _b1(z: torch.Tensor, B: int, device, dtype) -> torch.Tensor:
    """-> (B, 1)."""
    z = z.to(device=device, dtype=dtype)
    if z.dim() == 0:
        z = z.expand(B)
    if z.dim() == 1:
        z = z.view(B, 1)
    return z


class ProteinSE3SemigroupLoss(nn.Module):
    """Semigroup loss: model_fn returns the average velocity directly (A_out = A^avg)."""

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
        Omegat: Optional[torch.Tensor] = None,            # interface-compat (unused; FM handled separately)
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

        # SO(3) numerics are fp32-fragile -> no autocast (same as alpha-Flow / MeanFlow loss).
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
                R_m = Rt @ exp_so3(-A_mt)                           # R_t exp(-(A^{m->t})^)  (step back)
                x_m = xt - p_mt
                far = model_fn(R_m, x_m, m, s)
                A_avg_sm, v_avg_sm = far[0], far[1]
                A_sm = (m3 - s3) * A_avg_sm                         # A^{s->m} = (m-s) A^avg(s,m)
                p_sm = (m3 - s3) * v_avg_sm                         # p^{s->m}
                # BCH-exact group composition: log( D(s,m) D(m,t) )^ ; scalar (t-s) stays outside.
                A_st_tgt = log_so3(exp_so3(A_sm) @ exp_so3(A_mt))   # (B,N,3)
                p_st_tgt = p_sm + p_mt                              # (B,N,3)

            # ── DIRECT one-step prediction (the ONLY gradient-tracked path): [s,t]. ──
            direct = model_fn(Rt, xt, t, s)
            A_avg_st, v_avg_st = direct[0], direct[1]
            A_st_dir = (t3 - s3) * A_avg_st                         # (t-s) A^avg(s,t)  (log-displacement)
            p_st_dir = (t3 - s3) * v_avg_st
            final_rigids = direct[2:] if len(direct) > 2 else None  # (x0,R0) endpoint pass-through (aux reuse)

            # ── losses: 3-vector L2 on the log-displacement (paper Eq. sg-rot/trans-loss). ──
            rot_err = A_st_dir - A_st_tgt                          # target already detached
            trans_err = (p_st_dir - p_st_tgt) * trans_scale
            L_rot = rot_err.pow(2).sum(-1).sum(1)                  # (B,) sum over components + residues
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

