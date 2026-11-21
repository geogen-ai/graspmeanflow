"""SPATIAL-frame (robotics) alpha-Flow SE(3) loss.

Spatial-frame counterpart of `alphaflow_se3_loss.ProteinSE3AlphaFlowFullTLoss`.
The body-frame file is left untouched — the protein experiments depend on its
numerics.

                       BODY (protein)                     SPATIAL (robotics)
    trajectory         Rdot = R·[w]                       Rdot = [w]·R
    transport          D(s,t) = R_s^T R_t                 D(s,t) = R_t R_s^T
    composition        D(s,t) = D(s,m) D(m,t)             D(s,t) = D(m,t) D(s,m)
    step back          R_m = R_t exp(-A^{m->t})           R_m = exp(-A^{m->t}) R_t

Exactly two lines change versus the body version:

    R_m      = Rt @ exp_so3(-delta3 * a_t_axis)   ->  exp_so3(...) @ Rt
    log_comp = log_so3(D_sm @ D_mt)               ->  log_so3(D_mt @ D_sm)

Everything else is convention-independent and is copied verbatim:
  * the translation branch (R^3 is abelian — NEVER reorder it),
  * the first-order BCH branch `A_bch = a·a_t + (1-a)·A_m`, since to first
    order log(e^X e^Y) = X + Y regardless of order,
  * `A_exact = log_comp / h_safe3` (the scalar stays outside the log),
  * the definitions of D_sm / D_mt themselves, the loss weights, and the
    returned dict.

NO JACOBIAN IS INVOLVED.  This loss is JVP-free and Jacobian-free, so the
left/right-Jacobian question that governs `spatial_meanflow_se3_loss.py` does
not arise here — do not introduce one.

FULL-t ONLY.  The small-t variant is not ported and is not wanted: small-t
exists for ENDPOINT-parameterised heads, where the model emits t·A so the loss
avoids a 1/t blow-up as t→0.  The grasp field here is a VELOCITY head, so the
full-t form is the right one and the small-t machinery would only add a t²
reweighting.  The body-frame small-t parent lives in
`se3meanflow/loss/history/alphaflow_se3_loss.py` if it is ever needed again.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn

from se3meanflow.utilities.so3_geometry import exp_so3, log_so3


# Inlined (not imported from the archived body-frame module) so that nothing
# live depends on se3meanflow/loss/history/.
def _bcast(v: Any, B: int, device, dtype, name: str) -> torch.Tensor:
    """Broadcast a scalar / (1,) / (B,) value to shape (B,)."""
    v = torch.as_tensor(v, device=device, dtype=dtype)
    if v.ndim == 0 or (v.ndim == 1 and v.shape[0] == 1):
        v = v.reshape(()).expand(B)
    if tuple(v.shape) != (B,):
        raise ValueError(f"{name} must broadcast to (B,)={B}, got {tuple(v.shape)}")
    return v.contiguous()


def _vee(W: torch.Tensor) -> torch.Tensor:
    """Skew (..,3,3) -> vector (..,3). MUST match the codebase's hat_operator_mat:
    hat([wx,wy,wz]) = [[0,-wz,wy],[wz,0,-wx],[-wy,wx,0]]."""
    return torch.stack((W[..., 2, 1], W[..., 0, 2], W[..., 1, 0]), dim=-1)


class SpatialSE3AlphaFlowFullTLoss(nn.Module):
    """alpha-Flow SE(3) loss, FULL-t variant, SPATIAL rotation frame.

    Drop-in for `ProteinSE3AlphaFlowFullTLoss`: same constructor, same call
    signature, same returned keys.  The only difference is that `Omegat` (and
    the model's rotation output) are interpreted in the spatial frame, i.e.
    related to the body ones by  w_spatial = R_t · w_body.

    Args:
        t_eps:     accepted for API parity; UNUSED in the full-t variant.
        alpha_min: floor for alpha (> 0).
        h_eps:     BCH-branch threshold: h = t - s < h_eps selects the
                   first-order BCH limit instead of the group-composition form.
    """

    def __init__(
        self,
        t_eps: float = 0.01,
        alpha_min: float = 5e-3,
        h_eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.t_eps = float(t_eps)
        self.alpha_min = float(alpha_min)
        self.h_eps = float(h_eps)

    def forward(
        self,
        model_fn: Callable[..., Tuple[torch.Tensor, ...]],
        *,
        Rt: torch.Tensor,
        xt: torch.Tensor,
        t: torch.Tensor,
        s: torch.Tensor,
        Omegat: torch.Tensor,
        v_target: torch.Tensor,
        alpha: torch.Tensor,
        t_eps: Optional[float] = None,    # accepted for API parity; UNUSED
        alpha_min: Optional[float] = None,
        h_eps: Optional[float] = None,
        return_avg_velocities: bool = True,
    ) -> Dict[str, Any]:
        if Omegat.ndim != 4 or Omegat.shape[-2:] != (3, 3):
            raise ValueError(f"Omegat must be (B,N,3,3), got {tuple(Omegat.shape)}")
        if Rt.ndim != 4 or Rt.shape[-2:] != (3, 3):
            raise ValueError(f"Rt must be (B,N,3,3), got {tuple(Rt.shape)}")
        if Omegat.shape[:2] != Rt.shape[:2]:
            raise ValueError("Batch/residue mismatch between Omegat and Rt")

        alpha_min = self.alpha_min if alpha_min is None else float(alpha_min)
        h_eps = self.h_eps if h_eps is None else float(h_eps)

        B = Rt.shape[0]
        device, dtype = Rt.device, Rt.dtype

        with torch.amp.autocast("cuda", enabled=False):
            t = _bcast(t, B, device, dtype, "t")
            s = _bcast(s, B, device, dtype, "s")
            alpha = _bcast(alpha, B, device, dtype, "alpha").clamp(alpha_min, 1.0)
            if torch.any(s > t + 1e-6):
                raise ValueError("alpha-Flow loss requires s <= t for every sample")
            v_target = v_target.to(device=device, dtype=dtype)

            # time grid (identical to the body version)
            h = (t - s).clamp(min=0.0)              # (B,)
            m = alpha * s + (1.0 - alpha) * t       # (B,) intermediate time
            delta = t - m                            # (B,) = α(t-s)
            mms = m - s                              # (B,) = (1-α)(t-s)
            a3 = alpha.view(B, 1, 1)
            delta3 = delta.view(B, 1, 1)
            mms3 = mms.view(B, 1, 1)
            h_safe3 = h.clamp(min=h_eps).view(B, 1, 1)

            # near-segment velocity: the DATA target (full-t convention, not
            # t-scaled). The old `shortcut=True` branch took the near segment
            # from a detached model call at (t, m) instead; it was never used by
            # any script and is removed.
            a_t_axis = _vee(Omegat)         # (B, N, 3) data axis-angle (spatial)
            v_t_pred = v_target             # (B, N, 3) data trans

            # intermediate state (pure function of inputs, no model)
            # SPATIAL: step back left-multiplies.  Translation is abelian.
            x_m = xt - delta3 * v_t_pred
            R_m = exp_so3(-delta3 * a_t_axis) @ Rt

            # far segment [s, m]: detached model call → A_m, v_m (direct velocity)
            with torch.no_grad():
                far = model_fn(R_m, x_m, m, s)
            A_m, v_m = far[0], far[1]           # (B, N, 3) each

            # translation target: convex combination (frame-independent)
            v_tgt = a3 * v_t_pred + (1.0 - a3) * v_m

            # rotation target: exact group-composition vs BCH limit.
            # SPATIAL: D(s,t) = D(m,t) D(s,m) — the reversed order.
            D_sm = exp_so3(mms3 * A_m)
            D_mt = exp_so3(delta3 * a_t_axis)
            log_comp = log_so3(D_mt @ D_sm)         # (B, N, 3)
            A_exact = log_comp / h_safe3
            # First-order BCH is order-independent: log(e^X e^Y) = X + Y + O([X,Y]).
            A_bch = a3 * a_t_axis + (1.0 - a3) * A_m
            A_tgt = torch.where((h >= h_eps).view(B, 1, 1), A_exact, A_bch)

            v_tgt = v_tgt.detach()
            A_tgt = A_tgt.detach()

            # primal: the ONLY gradient-tracked path
            primal = model_fn(Rt, xt, t, s)
            A_theta, v_theta = primal[0], primal[1]

            # loss: no t² denom; just 1/α
            denom = alpha                       # (B,)
            L_rot   = (A_theta - A_tgt).pow(2).sum(-1).sum(1) / denom    # (B,)
            L_trans = (v_theta - v_tgt).pow(2).sum(-1).sum(1) / denom    # (B,)

            A_avg = v_avg = None
            if return_avg_velocities:
                A_avg = A_theta
                v_avg = v_theta

        return {
            "L_rot":   L_rot,
            "L_trans": L_trans,
            "A_avg":   A_avg,
            "v_avg":   v_avg,
            "A_theta": A_theta,
            "v_theta": v_theta,
            "A_tgt":   A_tgt,
            "v_tgt":   v_tgt,
            "A_m":     A_m,
            "v_m":     v_m,
        }
