"""α-Flow inference (rotation-matrix state) — model-agnostic.

Mirrors `alphaflow_quat.py` but operates on SO(3) matrices directly:
  • `sample_alphaflow_ode(...)`         — Euler integration via so(3) body-frame
  • `sample_alphaflow_consistency(...)`  — predict-then-renoise with SLERP

──────────────────────────────────────────────────────────────────────────
MODEL CONTRACT
──────────────────────────────────────────────────────────────────────────
    model_fn(R_t, x_t, our_t, our_s) -> dict containing:
        "pred_trans":   (B, N, 3)    data-endpoint translation
        "pred_rotmats": (B, N, 3, 3) data-endpoint rotation matrix
        (extra keys OK; not used.)

Time convention IN args (BOTH α-Flow native):
    our_t : (B, 1) tensor — current time (0=data, 1=noise)
    our_s : (B, 1) tensor — next-step time (closer to data, our_s <= our_t)
    `mf_h = our_t - our_s` is implicit.

If your model uses ReQFlow convention (so3_t = 1 - our_t), you MUST flip
BOTH our_t and our_s inside the wrapper — flipping only one corrupts the
implicit mf_h direction.

──────────────────────────────────────────────────────────────────────────
EXAMPLE WRAPPER (ReQFlow IPA-style trainer, rotmat-state model)
──────────────────────────────────────────────────────────────────────────
    def wrap_reqflow(self, R_t, x_t, our_t, our_s):
        so3_t = 1.0 - our_t
        so3_s = 1.0 - our_s          # so3_s > so3_t (s is closer to data)
        mf_h  = our_t - our_s        # = so3_s - so3_t
        batch = {..., "so3_t": so3_t, "r3_t": so3_t.clone(),
                 "trans_t": x_t, "rotmats_t": R_t, "mf_h": mf_h}
        return self.model(batch)     # has pred_trans, pred_rotmats
"""
from __future__ import annotations
from typing import Callable, Dict, List, Optional, Tuple

import torch

from se3meanflow.utilities.so3_geometry import (
    sample_uniform_so3_like, exp_so3, log_so3,
)


# ─────────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────────

def _default_init(num_batch: int, num_res: int, device, dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    R0 = sample_uniform_so3_like(torch.zeros(num_batch, num_res, 3, 3, device=device, dtype=dtype))
    x0 = torch.randn(num_batch, num_res, 3, device=device, dtype=dtype)
    return R0, x0


def _scalar_t(value: float, num_batch: int, device, dtype) -> torch.Tensor:
    return torch.full((num_batch, 1), float(value), device=device, dtype=dtype)


# ─────────────────────────────────────────────────────────────────────────
# ODE: Euler integration via SO(3) body-frame exp
# ─────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def sample_alphaflow_ode(
    model_fn: Callable[..., Dict[str, torch.Tensor]],
    *,
    R_init: Optional[torch.Tensor] = None,
    x_init: Optional[torch.Tensor] = None,
    num_batch: Optional[int] = None,
    num_res: Optional[int] = None,
    num_timesteps: int = 100,
    min_t: float = 1e-3,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    self_cond: bool = False,        # toggle: feed pred endpoint back as self-cond (needs a trans_sc-aware model_fn)
    rot_schedule: str = "linear",   # "linear" (natural ODE, = robot's original default) | "exp" (frac=exp_rate·dt)
    exp_rate: float = 10.0,         # only used when rot_schedule="exp"
) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]],
            List[Tuple[torch.Tensor, torch.Tensor]]]:
    """ODE sampler — Euler integration on SO(3) × R³ toward pred data endpoint.

    Math (at our_t=t, dt = current step size, pred_R = data-endpoint pred):
        step_frac = dt / t                            # ∈ (0, 1]
        x_new = (1 - step_frac) * x + step_frac * pred_x
        rot_vf = log_so3(R⁻¹ · pred_R)               # body-frame axis-angle 3-vec
        R_new = R · exp_so3(step_frac · rot_vf)

    Returns: (prot_traj, clean_traj) — see module docstring of alphaflow_quat.py.
    `prot_traj` is list of (x_t, R_t) tuples.
    """
    if R_init is None or x_init is None:
        assert num_batch is not None and num_res is not None
        R_init, x_init = _default_init(num_batch, num_res, device, dtype)
    B = R_init.shape[0]
    device = R_init.device
    dtype = R_init.dtype

    ts = torch.linspace(1.0, min_t, num_timesteps, device=device, dtype=dtype)

    R_t = R_init
    x_t = x_init
    trans_sc = torch.zeros_like(x_t) if self_cond else None      # self-conditioning state (toggle)
    prot_traj: List[Tuple[torch.Tensor, torch.Tensor]] = [(x_t.detach().cpu(), R_t.detach().cpu())]
    clean_traj: List[Tuple[torch.Tensor, torch.Tensor]] = []

    for i in range(len(ts) - 1):
        our_t_now = float(ts[i])
        our_t_next = float(ts[i + 1])
        dt = our_t_now - our_t_next

        # Pass trans_sc ONLY when self-conditioning (keeps plain model_fn signatures working).
        _sc_kw = {"trans_sc": trans_sc} if self_cond else {}
        out = model_fn(
            R_t, x_t,
            _scalar_t(our_t_now,  B, device, dtype),
            _scalar_t(our_t_next, B, device, dtype),         # s = next step (closer to data)
            **_sc_kw,
        )
        pred_x = out["pred_trans"]
        pred_R = out["pred_rotmats"]
        clean_traj.append((pred_x.detach().cpu(), pred_R.detach().cpu()))
        if self_cond:
            trans_sc = pred_x                                    # feed this step's endpoint next

        step_frac = min(dt / max(our_t_now, 1e-6), 1.0)

        x_t = (1.0 - step_frac) * x_t + step_frac * pred_x
        # SO(3) body-frame partial step toward pred_R.
        # rotation: "linear" = natural ODE (frac=step_frac); "exp" = ReQFlow EXP (frac=exp_rate·dt).
        rot_frac = min(exp_rate * dt, 1.0) if rot_schedule == "exp" else step_frac
        rot_vf = log_so3(R_t.transpose(-1, -2) @ pred_R)          # (B, N, 3) axis-angle (current → pred)
        R_t = R_t @ exp_so3(rot_frac * rot_vf)

        prot_traj.append((x_t.detach().cpu(), R_t.detach().cpu()))

    # Final clean prediction at (our_t=min_t, our_s=0) — predict all the way to data.
    last_t = float(ts[-1])
    out = model_fn(
        R_t, x_t,
        _scalar_t(last_t, B, device, dtype),
        _scalar_t(0.0,    B, device, dtype),                 # s = 0 (data side)
        **({"trans_sc": trans_sc} if self_cond else {}),
    )
    pred_x = out["pred_trans"]
    pred_R = out["pred_rotmats"]
    clean_traj.append((pred_x.detach().cpu(), pred_R.detach().cpu()))
    prot_traj.append((pred_x.detach().cpu(), pred_R.detach().cpu()))

    return prot_traj, clean_traj


# ─────────────────────────────────────────────────────────────────────────
# CONSISTENCY: predict data, re-noise to our_t_next via SLERP/lerp
# ─────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def sample_alphaflow_consistency(
    model_fn: Callable[..., Dict[str, torch.Tensor]],
    *,
    R_init: Optional[torch.Tensor] = None,
    x_init: Optional[torch.Tensor] = None,
    num_batch: Optional[int] = None,
    num_res: Optional[int] = None,
    num_timesteps: int = 100,
    min_t: float = 1e-3,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    noise_fn: Optional[Callable[[int, int, torch.device, torch.dtype], Tuple[torch.Tensor, torch.Tensor]]] = None,
    self_cond: bool = False,        # toggle: feed pred endpoint back as self-cond (needs a trans_sc-aware model_fn)
) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]],
            List[Tuple[torch.Tensor, torch.Tensor]]]:
    """Consistency sampler — predict data endpoint then re-noise to our_t_next.

    Math (at our_t=t, our_t_next=s with 0 ≤ s < t):
        fresh = (fresh_R, fresh_x) ← noise_fn(B, N) (default uniform SO(3) + Gaussian)
        x_new = (1 - s) * pred_x + s * fresh_x                    (R³ lerp)
        rot_vf = log_so3(pred_R⁻¹ · fresh_R)
        R_new = pred_R · exp_so3(s · rot_vf)                       (SO(3) SLERP)
    """
    if R_init is None or x_init is None:
        assert num_batch is not None and num_res is not None
        R_init, x_init = _default_init(num_batch, num_res, device, dtype)
    B, N = R_init.shape[0], R_init.shape[1]
    device = R_init.device
    dtype = R_init.dtype

    if noise_fn is None:
        noise_fn = _default_init

    ts = torch.linspace(1.0, min_t, num_timesteps, device=device, dtype=dtype)

    R_t = R_init
    x_t = x_init
    trans_sc = torch.zeros_like(x_t) if self_cond else None      # self-conditioning state (toggle)
    prot_traj: List[Tuple[torch.Tensor, torch.Tensor]] = [(x_t.detach().cpu(), R_t.detach().cpu())]
    clean_traj: List[Tuple[torch.Tensor, torch.Tensor]] = []

    for i in range(len(ts) - 1):
        our_t_now = float(ts[i])
        our_t_next = float(ts[i + 1])

        _sc_kw = {"trans_sc": trans_sc} if self_cond else {}
        out = model_fn(
            R_t, x_t,
            _scalar_t(our_t_now, B, device, dtype),
            _scalar_t(0.0,       B, device, dtype),          # s = 0 (data side)
            **_sc_kw,
        )
        pred_x = out["pred_trans"]
        pred_R = out["pred_rotmats"]
        clean_traj.append((pred_x.detach().cpu(), pred_R.detach().cpu()))
        if self_cond:
            trans_sc = pred_x

        fresh_R, fresh_x = noise_fn(B, N, device, dtype)
        x_t = (1.0 - our_t_next) * pred_x + our_t_next * fresh_x
        # SO(3) SLERP from pred_R toward fresh_R by our_t_next
        R_rel = pred_R.transpose(-1, -2) @ fresh_R
        rot_vf = log_so3(R_rel)
        R_t = pred_R @ exp_so3(our_t_next * rot_vf)

        prot_traj.append((x_t.detach().cpu(), R_t.detach().cpu()))

    last_t = float(ts[-1])
    out = model_fn(
        R_t, x_t,
        _scalar_t(last_t, B, device, dtype),
        _scalar_t(0.0,    B, device, dtype),                 # s = 0 (data side)
        **({"trans_sc": trans_sc} if self_cond else {}),
    )
    pred_x = out["pred_trans"]
    pred_R = out["pred_rotmats"]
    clean_traj.append((pred_x.detach().cpu(), pred_R.detach().cpu()))
    prot_traj.append((pred_x.detach().cpu(), pred_R.detach().cpu()))

    return prot_traj, clean_traj
