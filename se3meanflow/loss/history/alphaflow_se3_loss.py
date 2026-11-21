"""SE(3) alpha-Flow consistency loss (matches the MeanFlow-loss interface).

Same contract as ProteinSE3SmallTLoss:
  * model_fn(R, x, t, s) -> (B_tA, B_t_v, ...) in the SMALL-T displacement
    convention, i.e. B_tA = t * A_avg(s,t; R,x)  and  B_t_v = t * v_avg.
  * data instantaneous velocities are passed in directly: Omegat (B,N,3,3)
    body-angular-velocity skew matrices, v_target (B,N,3).
  * shapes carry the residue axis: (B,N,3,3) / (B,N,3); t, s, alpha are (B,).

Unlike the MeanFlow loss, alpha-Flow is JVP-FREE: the consistency target is built
from ONE extra stop-gradient forward pass (the far segment), so there is no
forward-mode AD, no trajectory tangents, and no left-Jacobian here.

Math (per sample; t = 1 noise -> t = 0 data, SO(3) body/right convention)
    m = alpha s + (1-alpha) t,   delta = t - m = alpha (t-s),   h = t - s,
    m - s = (1-alpha) h.
  Data velocities:  v_t = v_target,   a_t = vee(Omegat).
  Intermediate state (no model):
    x_m = x_t - delta v_t,        R_m = R_t exp(-delta a_t^).
  Far segment [s,m] from a DETACHED model call at (R_m, x_m, m, s):
    B_tA_m = m * A_m  (= [0,m] rotation displacement),   B_t_v_m = x_m - x0_hat_m.

  The tensor A_m = B_tA_m / m is NEVER materialised -- it blows up as m -> 0.
  Every 1/m is instead folded into a BOUNDED scalar coefficient in [0,1]:
      c_sm  = (m-s)/m          in [0,1]   (0 <= m-s <= m)
      c_far = (1-alpha) t / m  in [0,1]   (0 <= (1-alpha)t <= m)
  Targets (deferred-1/t "x t" displacement scale, same as the model output):
    B_x_tgt = alpha t v_t + c_far * B_t_v_m
    D_sm = exp((c_sm * B_tA_m)^)              far [s,m];  c_sm*B_tA_m = (m-s)A_m
    D_mt = exp((delta a_t)^)                  near [m,t]
    B_A_tgt = (t/h) log(D_sm D_mt)^v              if h >= h_eps   (group comp.)
            = c_far * B_tA_m + t alpha a_t         if h <  h_eps   (BCH limit)
  The scalar t/(t-s) stays OUTSIDE the log: A_m and a_t do not commute, so folding
  it into the exponentials would corrupt the BCH cross term. The h < h_eps branch
  is the analytic first-order limit (no 1/h, no log near identity).

  h_eps is a SEPARATE, small threshold (~1e-4): the branch must switch only when
  the amplification factor t/(t-s) is large, NOT when t itself is small. It is
  deliberately NOT t_eps -- t_eps (~1e-2) is the larger floor on t used only in
  the loss weight, and is too big to gate this branch.

  Primal (the ONLY gradient-tracked call) at (R_t, x_t, t, s):
    B_A_theta = B_tA = t A_avg,   B_x_theta = B_t_v = x_t - x0_hat.

Losses (same form as MeanFlow, with the extra 1/alpha of alpha-Flow):
    L_* = sum_residues || B_*_theta - sg(B_*_tgt) ||^2 / (alpha max(t,t_eps)^2)
returned per-sample, shape (B,) -- the caller means over the batch.

Caller must avoid m = 0 (alpha = 1 & s = 0, or t = 0): the c_sm / c_far scalars
divide by m and are 0/0 there (no internal floor by design).
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn

from se3meanflow.utilities.so3_geometry import exp_so3, log_so3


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
    hat([wx,wy,wz]) = [[0,-wz,wy],[wz,0,-wx],[-wy,wx,0]]. Flip if yours differs."""
    return torch.stack((W[..., 2, 1], W[..., 0, 2], W[..., 1, 0]), dim=-1)


class _AlphaFlowBase(nn.Module):
    """Constructor shared by the alpha-Flow losses.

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


class ProteinSE3AlphaFlowFullTLoss(_AlphaFlowBase):
    """αFlow SE(3) loss — FULL-t variant (`small_t=False` analogue).

    Naming mirrors MeanFlow `ProteinSE3SmallTLoss` (small_t=True) /
    `ProteinSE3FullTLoss` (small_t=False).  The parent `ProteinSE3AlphaFlowLoss`
    is the `small_t=True` αFlow variant; this class is the `small_t=False` one.

    DIFFERENCE FROM PARENT (`ProteinSE3AlphaFlowLoss`, small_t=True):
      * model_fn returns (A_avg, v_avg, ...) — per-unit-time velocity DIRECTLY
        (NOT t·A_avg, t·v_avg as in the parent).
      * Loss has NO t² denominator — no `t_eps` clamp on the weight.
      * No "bounded ratio" tricks (`r_dm`, `c_sm`, `c_far`); intervals are raw
        scalars (m-s), δ, h — possible because we never divide by t.

    Math equivalence (for any t > 0):
        L_parent  = ||(t·A_θ) - sg(t·A_target_classic)||² / (α · max(t, t_eps)²)
        L_regular = ||A_θ      - sg(A_target_regular)||² / α
      Substituting A_target_classic = t·A_target_fullt gives identical values;
      the t² in numerator and denominator cancel. Equivalence is verified by
      tests/test_alphaflow_fullt_equiv.py.

    Target derivation (the full-t forms):
      Exact (h >= h_eps): A_tgt = log( exp((m-s)·A_m) · exp(δ·a_t) )^v / h
      BCH limit (h <  h_eps): A_tgt = α·a_t + (1-α)·A_m
      Translation:        v_tgt = α·v_t + (1-α)·v_m   (convex combination)
    """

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
        shortcut: bool = False,
        t_eps: Optional[float] = None,    # accepted for API parity; UNUSED in regular variant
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

            # time grid (same as parent)
            h = (t - s).clamp(min=0.0)              # (B,)
            m = alpha * s + (1.0 - alpha) * t       # (B,) intermediate time
            delta = t - m                            # (B,) = α(t-s)
            mms = m - s                              # (B,) = (1-α)(t-s)
            a3 = alpha.view(B, 1, 1)
            delta3 = delta.view(B, 1, 1)
            mms3 = mms.view(B, 1, 1)
            h_safe3 = h.clamp(min=h_eps).view(B, 1, 1)

            # near-segment velocity (DIRECT, NOT t-scaled — full-t convention)
            if shortcut:
                with torch.no_grad():
                    sc = model_fn(Rt, xt, t, m)
                a_t_axis = sc[0]                # (B, N, 3) axis-angle velocity
                v_t_pred = sc[1]                # (B, N, 3) trans velocity
            else:
                a_t_axis = _vee(Omegat)         # (B, N, 3) data axis-angle
                v_t_pred = v_target             # (B, N, 3) data trans

            # intermediate state (pure function of inputs, no model)
            x_m = xt - delta3 * v_t_pred
            R_m = Rt @ exp_so3(-delta3 * a_t_axis)

            # far segment [s, m]: detached model call → A_m, v_m (direct velocity)
            with torch.no_grad():
                far = model_fn(R_m, x_m, m, s)
            A_m, v_m = far[0], far[1]           # (B, N, 3) each

            # translation target: convex combination
            v_tgt = a3 * v_t_pred + (1.0 - a3) * v_m

            # rotation target: exact group-composition vs BCH limit
            D_sm = exp_so3(mms3 * A_m)
            D_mt = exp_so3(delta3 * a_t_axis)
            log_comp = log_so3(D_sm @ D_mt)         # (B, N, 3)
            A_exact = log_comp / h_safe3
            A_bch = a3 * a_t_axis + (1.0 - a3) * A_m
            A_tgt = torch.where((h >= h_eps).view(B, 1, 1), A_exact, A_bch)

            v_tgt = v_tgt.detach()
            A_tgt = A_tgt.detach()

            # primal: the ONLY gradient-tracked path
            primal = model_fn(Rt, xt, t, s)
            A_theta, v_theta = primal[0], primal[1]

            # loss: no t² denom; just 1/α  (the t² in classic num cancels classic 1/t²)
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
