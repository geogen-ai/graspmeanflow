"""SE3NMeanFlowLoss — full-t SE(3) MeanFlow loss in BOTH rotation frames.

This is the convention-explicit successor to `se3_n_loss.SE3NLoss`.  Two things
differ from that file, both deliberate:

  1. `frame` selects a *self-consistent* pair of (trajectory tangent, Jacobian).
     `SE3NLoss` hard-codes the body tangent `Rdot = R·Omega` but the LEFT
     Jacobian, which is the spatial one — see "THE MIX-UP" below.  `SE3NLoss` is
     intentionally left untouched so its numerics stay reproducible.
     PRODUCTION IS ALWAYS `frame="spatial"`; `frame="body"` and
     `jacobian_override` are TEST-ONLY controls (see the class docstring).

  2. The rotation residual is taken in the Lie algebra (3-vectors) instead of
     on 3x3 skew matrices.  Since ||hat(w)||_F^2 = 2||w||^2, this equals
     `SE3NLoss`'s `0.5 * ||.||_F^2` form exactly, and is half of the un-scaled
     `||.||_F^2` form used by `se3_loss_general.py` / `se3_loss.py`.

Full-t and total-JVP ONLY, by construction -- neither is a flag here.
small-t exists for ENDPOINT-parameterised heads (the model emits t*A so the
loss avoids a 1/t blow-up); the grasp field is a VELOCITY head, so it is not
applicable. The 2-JVP "half-total" form drops the cross terms dA/dx.x' and
dv/dR.R' and was simply wrong; only the 1-JVP total derivative is implemented.


THE TWO CONVENTIONS
-------------------
Write [w] for the hat map R^3 -> so(3), and D(s,t) for the transport that the
model parameterises as D(s,t) = exp([A_st]) with A_st = (t-s)·A_avg.

                       BODY (protein / current code)     SPATIAL (robotics)
    trajectory         Rdot = R·[w]                      Rdot = [w]·R
    transport          D(s,t) = R_s^T R_t                D(s,t) = R_t R_s^T
    semigroup          D(s,t) = D(s,m) D(m,t)            D(s,t) = D(m,t) D(s,m)
    data velocity      w = log(R_0^T R_1)^vee            w = log(R_1 R_0^T)^vee
    interpolant        R_t = R_0 exp(t[w])               R_t = exp(t[w]) R_0
    Jacobian           J_r  (right)                      J_l  (left)

The Jacobian row is forced, not a choice.  Differentiating D(a(t)) = exp([a]):

    d/dt D = D · [J_r(a)·da/dt]  =  [J_l(a)·da/dt] · D

BODY:    R_t = R_s·D  =>  Rdot = R_s·D·[J_r·Ȧ] = R_t·[J_r·Ȧ]
         and body defines Rdot = R_t·[w]        =>  w = J_r(A_st)·dA_st/dt
SPATIAL: R_t = D·R_s  =>  Rdot = [J_l·Ȧ]·D·R_s = [J_l·Ȧ]·R_t
         and spatial defines Rdot = [w]·R_t     =>  w = J_l(A_st)·dA_st/dt

`tests/test_so3_jacobian_frames.py` pins this down by finite difference.


THE MIX-UP (why `SE3NLoss` gets away with it)
---------------------------------------------
`SE3NLoss` pairs the BODY tangent with `left_jacobian_SO3` (= J_l).  Because
[a]a = 0, J_l(a)v = J_r(a)v = v whenever v is parallel to a — and at the
optimum of a geodesic path A_avg is constant, so dA_st/dt = A_avg is parallel
to A_st = (t-s)·A_avg.  The loss VALUE at the optimum is therefore identical
under either Jacobian; only off-optimum values and gradient directions differ.
That is why the bug survived.  Set `jacobian_override="left"` on
`frame="body"` to reproduce the old behaviour bit-for-bit.


WHICH FRAME SHOULD I USE?
-------------------------
It depends on how the model's rotation head transforms.  Under a global
rotation g (R_i -> g R_i):

    w_body    = log(R_0^T R_1)^vee   is INVARIANT    (w_b -> w_b)
    w_spatial = R_t · w_body         is EQUIVARIANT  (w_s -> g·w_s)

An SO(3)-equivariant head — e.g. the Vector-Neuron field in EquiGraspFlow —
can only emit vectors that transform as g·v, so asking it to regress the
invariant body velocity pushes its output toward the only vector that is both,
namely zero.  That is what was observed on the grasp set: rotation-only EMD
~0.84 (= random) with the body target, 0.52 after switching to the spatial one
in an earlier revision of this code.  A head that predicts in the sample's own frame (protein
backbone / IPA-style local frames) would want a body-frame objective, but
this repo does not ship one outside the tests.

Note both velocities are CONSTANT in t along a geodesic, since exp(c[w])w = w
and hence w_spatial = R_t·w_body = R_0·w_body = R_1·w_body.  t-dependence is
not what separates the two frames; the transformation law is.

`frame="spatial"` is what the grasp adapter now uses. It replaced an earlier
adapter-level `mf_args.spatial_rot` patch that rotated the TARGET into the
spatial frame but left the JVP tangent in the body order `Rdot = Rt @ Omega`
-- ~135% wrong against the true derivative. That flag no longer exists.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn

from se3meanflow.utilities.so3_geometry import (
    hat_operator_mat,
    left_jacobian_SO3,
    right_jacobian_SO3,
    left_jacobian_inv_SO3,
    right_jacobian_inv_SO3,
    vee_operator_mat,
)

FRAMES = ("body", "spatial")


# ---------------------------------------------------------------------------
# Time normalisation. (The JVP is torch.func.jvp -- forward mode, one pass. The
# finite-difference and autograd.functional backends the archived se3_n_loss.py
# carried are gone: they existed because forward-mode AD was broken on ReQFlow's
# IPA, which is not this network. On the VN field all three agree with a
# converged central difference to 4e-8, and forward vs autograd agree to 5.6e-16
# -- see the check in the commit message. One correct backend beats three.)
# ---------------------------------------------------------------------------

def _normalize_ts(t: torch.Tensor, s: torch.Tensor, B: int,
                  device, dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    """Broadcast (t, s) to shape (B,) on the right device / dtype."""
    if t.dim() == 0:
        t = t.expand(B)
    if s.dim() == 0:
        s = s.expand(B)
    t = t.to(device=device, dtype=dtype)
    s = s.to(device=device, dtype=dtype)
    if t.shape != (B,) or s.shape != (B,):
        raise ValueError(f"t and s must broadcast to (B,)={B}, got t={tuple(t.shape)} s={tuple(s.shape)}")
    return t, s


def _as_algebra_vec(Omegat: torch.Tensor, name: str = "Omegat") -> torch.Tensor:
    """Accept a target rotation velocity as (B,N,3) vector or (B,N,3,3) skew."""
    if Omegat.ndim == 4 and Omegat.shape[-2:] == (3, 3):
        return vee_operator_mat(Omegat)
    if Omegat.ndim == 3 and Omegat.shape[-1] == 3:
        return Omegat
    raise ValueError(f"{name} must be (B,N,3) or (B,N,3,3), got {tuple(Omegat.shape)}")


class SE3NMeanFlowLoss(nn.Module):
    """Full-t SO(3)^N + R^3N MeanFlow consistency loss, body or spatial frame.

    Drop-in for the retired `SE3NLoss`, minus its `small_t` and 2-JVP options,
    plus the `frame` argument.  See the module docstring for the convention
    table.
    """

    def __init__(self, frame: str = "spatial") -> None:
        """SPATIAL (robotics) frame, hence the LEFT Jacobian.

        `frame="body"` EXISTS FOR THE TESTS, NOT FOR TRAINING.  Production runs
        go through `EquiGraspFlowMeanFlow`, which hard-codes `frame="spatial"`;
        the rest of the live pipeline (sampler, alpha-Flow / semigroup losses,
        inference step) has no body-frame path at all, so a body-frame run would
        be mixed-convention.

        The body branch is kept because it is what gives the tests their
        discriminating power -- without a control arm they could only assert
        "this number is small", not "it is small BECAUSE the convention is
        right".  That distinction matters here: on a geodesic J_l and J_r agree
        exactly (since [a]a = 0), which is how the `SE3NLoss` mix-up survived so
        long.  See `tests/test_spatial_meanflow_frames.py` and
        `tests/test_spatial_pipeline.py::test_frame_selects_the_right_trajectory_tangent`.
        """
        super().__init__()
        if frame not in FRAMES:
            raise ValueError(f"frame must be one of {FRAMES}, got {frame!r}")
        self.frame = frame
        self.dbg: Optional[Dict[str, torch.Tensor]] = None
        # observability for the rot_clip safety net (set when rot_clip is on)
        self.last_rot_clip_frac = 0.0
        self.last_rot_resid_max = 0.0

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
        frame: Optional[str] = None,
        version: str = "mf",
        jacobian: str = "inverse",
        eps2: float = 1e-11,
        jacobian_override: Optional[str] = None,
        rot_clip: Optional[float] = None,
        verbose: bool = False,
        return_avg_velocities: bool = True,
    ) -> Dict[str, Any]:
        """
        Args:
            model_fn:  callable(Rt, xt, t, s) -> (A_avg, v_avg, *passthrough).
                       A_avg: (B,N,3) rotation Lie-algebra average velocity,
                       expressed in `frame`.  v_avg: (B,N,3) translation.
            Rt:        (B,N,3,3) interpolated rotations.
            xt:        (B,N,3)   interpolated translations.
            t, s:      (B,)      with s <= t.
            Omegat:    (B,N,3) algebra vector or (B,N,3,3) skew — the target
                       rotation velocity, IN THE SAME FRAME as `frame`.
                       Body and spatial targets are related by w_sp = R_t·w_body.
            v_target:  (B,N,3) target translation velocity.
            frame:     overrides the frame chosen at construction.
            version:   "mf" (target-driven tangent) or "imf" (model-driven,
                       tangent from model_fn(Rt, xt, t, t)).
            rot_clip: if set, apply a Huber transition to the ROTATION residual
                       at this radius: r^2 for ||r|| <= c, else 2c||r|| - c^2.
                       Value and first derivative are continuous at c, so the
                       gradient is bounded by 2c instead of growing with ||r||.
                       A hard truncation would be worse than useless here -- it
                       makes the loss constant past c, i.e. ZERO gradient on
                       exactly the samples that are worst. None = off.
            jacobian: "inverse" (default) or "forward" -- two ALGEBRAICALLY
                       EQUIVALENT ways to write the same rotation identity
                       J(A_st)*dA_st/dt = omega_t (same optimum, same zero):
                         "inverse": target form. Regress the direct prediction
                            A_avg onto the fully-detached target
                            J^{-1}(A_st)*omega_t - (t-s)*dA_avg/dt.  This is the
                            proper MeanFlow objective -- identity-metric MSE with
                            stop-grad on the whole target -- and matches the R^3
                            branch verbatim.  PREFERRED.
                         "forward": residual form. w_pred = J(A_st)*dA_st/dt,
                            loss ||w_pred - omega_t||^2. Same minimiser but the
                            residual is weighted by the metric J^T J, so
                            off-optimum values/gradients differ. Kept for the
                            frame/Jacobian-pairing tests.
                       In BOTH forms J (or J^{-1}) is evaluated on a detached
                       A_st -- the Jacobian never carries a gradient.
            jacobian_override: "left"/"right" forces a Jacobian regardless of
                       `frame`.  Only for reproducing the `SE3NLoss` mix-up;
                       leave None for correct math.

        Returns: dict with L_rot, L_trans, A_avg, v_avg, A_times_t, v_times_t,
                 final_rigids, dbg.  L_rot / L_trans are (B,), summed over N.
        """
        frame = self.frame if frame is None else frame
        if frame not in FRAMES:
            raise ValueError(f"frame must be one of {FRAMES}, got {frame!r}")
        if version not in ("mf", "imf"):
            raise ValueError(f"version must be 'mf' or 'imf', got {version!r}")
        if jacobian not in ("forward", "inverse"):
            raise ValueError(f"jacobian must be 'forward' or 'inverse', got {jacobian!r}")
        if Rt.ndim != 4 or Rt.shape[-2:] != (3, 3):
            raise ValueError(f"Rt must be (B,N,3,3), got {tuple(Rt.shape)}")

        omega_t = _as_algebra_vec(Omegat)                      # (B,N,3)
        if omega_t.shape[:2] != Rt.shape[:2]:
            raise ValueError("Batch/residue mismatch between Omegat and Rt")

        # Frame -> (tangent composition order, Jacobian). Forced pairing.
        # body <-> right Jacobian, spatial <-> left Jacobian; the override is
        # test-only (reproduces the SE3NLoss mix-up).
        if jacobian_override is None:
            use_left = frame != "body"
        elif jacobian_override in ("left", "right"):
            use_left = jacobian_override == "left"
        else:
            raise ValueError(f"jacobian_override must be None/'left'/'right', got {jacobian_override!r}")
        jac_fn = left_jacobian_SO3 if use_left else right_jacobian_SO3
        jac_inv_fn = left_jacobian_inv_SO3 if use_left else right_jacobian_inv_SO3

        B = Rt.shape[0]
        device, dtype = Rt.device, Rt.dtype

        with torch.amp.autocast("cuda", enabled=False):
            t, s = _normalize_ts(t, s, B, device, dtype)
            v_target_d = v_target.to(device=device, dtype=dtype)
            omega_t = omega_t.to(device=device, dtype=dtype)

            # ----------------------------------------------------------------
            # Trajectory tangent (Ṙ, ẋ) used as the JVP direction.
            #   body:    Ṙ = R_t · [w]
            #   spatial: Ṙ = [w] · R_t
            # ----------------------------------------------------------------
            if version == "imf":
                imf_out = model_fn(Rt, xt, t, t)
                Omegat_eff = hat_operator_mat(imf_out[0])
                dz = imf_out[1]
            else:
                Omegat_eff = hat_operator_mat(omega_t)
                dz = v_target_d

            R_dot = Rt @ Omegat_eff if frame == "body" else Omegat_eff @ Rt
            tangent_t = torch.ones_like(t)

            # ----------------------------------------------------------------
            # Single combined JVP — total derivative along the (R, x) path.
            # Tangent (Ṙ, ẋ, ṫ=1, ṡ=0) so the model tangents include the
            # cross terms dA/dx·ẋ and dv/dR·Ṙ.
            # ----------------------------------------------------------------
            def fn_combined(Rt_in, xt_in, t_in, s_in):
                return model_fn(Rt_in, xt_in, t_in, s_in)

            primals, tangents = torch.func.jvp(
                fn_combined,
                (Rt, xt, t, s),
                (R_dot, dz, tangent_t, torch.zeros_like(s)),
            )
            if len(primals) < 2:
                raise ValueError("model_fn must return at least (A_avg, v_avg)")

            A_avg, v_avg = primals[0], primals[1]
            final_rigids = primals[2:] if len(primals) > 2 else None
            dA_dt = tangents[0].detach()
            dv_dt = tangents[1].detach()

            h_b3 = (t - s)[:, None, None]                       # (B,1,1)
            A_st = h_b3 * A_avg
            dA_st_dt = A_avg + h_b3 * dA_dt

            h_bx = (t - s).view((B,) + (1,) * (xt.ndim - 1))
            vtgt = v_avg + h_bx * dv_dt

            # ----------------------------------------------------------------
            # SO(3) loss, in the Lie algebra. The MeanFlow rotation identity is
            #   J(A_st) · dA_st/dt = omega_t     (J = J_r body / J_l spatial),
            # written two algebraically-equivalent ways (same optimum, same
            # zero). The Jacobian is NOT optional: dropping J silently replaces
            # the objective with its small-rotation linearisation.
            #
            # J (or J^{-1}) is ALWAYS evaluated on a detached A_st -- the
            # Jacobian never carries a gradient. Equivalent to
            # 0.5·||hat(.) - hat(.)||_F^2 on the respective residual.
            # ----------------------------------------------------------------
            A_st_det = A_st.detach()
            if jacobian == "inverse":
                # Target form (default): regress the direct prediction A_avg onto
                # a fully-detached target. dA_dt is already detached, so the whole
                # target is stop-grad; gradient flows only through A_avg.
                #   A_tgt = J^{-1}(A_st) · omega_t - (t-s) · dA_avg/dt
                J_mat = jac_inv_fn(A_st_det, eps2=0.0)
                A_tgt = (torch.einsum("...ij,...j->...i", J_mat, omega_t)
                         - h_b3 * dA_dt).detach()
                diff_rot = A_avg - A_tgt
                w_pred = None
            else:  # "forward"
                # Residual form: w_pred = J(A_st) · dA_st/dt, regress onto omega_t.
                # Gradient flows through A_avg inside dA_st_dt (dA_dt detached).
                J_mat = jac_fn(A_st_det, eps2=0.0)
                w_pred = torch.einsum("...ij,...j->...i", J_mat, dA_st_dt)
                diff_rot = w_pred - omega_t
                A_tgt = None
            if rot_clip is None:
                loss_per_component = (diff_rot * diff_rot).sum(dim=-1)
            else:
                if rot_clip <= 0:
                    raise ValueError(f"rot_clip must be > 0, got {rot_clip}")
                r = diff_rot.norm(dim=-1)
                c = rot_clip
                loss_per_component = torch.where(r <= c, r * r, 2 * c * r - c * c)
                self.last_rot_clip_frac = float((r > c).float().mean().detach())
                self.last_rot_resid_max = float(r.max().detach())
            L_rot = loss_per_component.sum(dim=1)

            # ----------------------------------------------------------------
            # R^3 loss — frame-independent (R^3 is abelian).
            # ----------------------------------------------------------------
            L_trans = ((v_target_d - vtgt) ** 2).sum(dim=-1).sum(dim=1)

            dbg = None
            if verbose:
                dbg = {
                    "frame": frame,
                    "jacobian": jacobian,
                    "A_st": A_st.detach(),
                    "dA_st_dt": dA_st_dt.detach(),
                    "w_pred": None if w_pred is None else w_pred.detach(),
                    "A_tgt": None if A_tgt is None else A_tgt.detach(),
                    "diff_rot": diff_rot.detach(),
                    "omega_t": omega_t.detach(),
                    "J_mat": J_mat.detach() if J_mat is not None else None,
                    "loss_per_component": loss_per_component.detach(),
                    "vtgt": vtgt.detach(),
                    "A_avg": A_avg.detach(),
                    "v_avg": v_avg.detach(),
                    "dA_dt": dA_dt,
                    "dv_dt": dv_dt,
                }
                self.dbg = dbg

        return {
            "L_rot": L_rot,
            "L_trans": L_trans,
            "A_avg": A_avg if return_avg_velocities else None,
            "v_avg": v_avg if return_avg_velocities else None,
            "A_times_t": A_avg * t[:, None, None],
            "v_times_t": v_avg * t.view((B,) + (1,) * (xt.ndim - 1)),
            "final_rigids": final_rigids,
            "dbg": dbg,
        }
