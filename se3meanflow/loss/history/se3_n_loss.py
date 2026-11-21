"""SE3NLoss — combined SO(3)^N + R^3N MeanFlow consistency loss.

Replaces the legacy 2-JVP + 1 standard forward sequence in
train_meanflow_ReQ.py with 2 JVPs only (the standard forward is dropped
because the JVPs already produce A_avg, v_avg, and final_rigids as primals).

Peak activation memory drops from ~5× single forward to ~4× single forward
(no standard-forward 1× layer).  Mathematically identical to the legacy
sequence (verified in tests/test_se3_loss_merged.py: max_rel_diff = 0).

Usage:
    from se3meanflow.loss.se3_n_loss import SE3NLoss

    proteinSE3 = SE3NLoss()
    out = proteinSE3(
        model_fn   = my_combined_fn,    # (Rt, xt, t, s) -> (A_avg, v_avg, final_rigids)
        Rt         = Rt,
        xt         = xt,
        t          = t, s = s,
        Omegat     = Omegat,
        v_target   = vt_sc,
        version    = "imf",
        small_t    = True,
    )
    L_rot       = out["L_rot"]         # (B,)
    L_trans     = out["L_trans"]       # (B,)
    A_avg       = out["A_avg"]
    v_avg       = out["v_avg"]
    final_rigids = out["final_rigids"]    # whatever model_fn's 3rd output is
    dbg          = out["dbg"]              # diagnostic tensors (verbose=True)

The legacy SO3NAlgebraLoss / MeanFlowEuclidean_loss in se3_loss.py are
kept intact for backward compatibility and for cases where rotation and
translation loss must be computed independently.
"""
from __future__ import annotations

import os
import warnings
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn

# Module-level warning state — emit only once per process.
_TOTAL_DERIV_WARNED = False


def _warn_half_total_form_once() -> None:
    """Warn when use_total_derivative=False is used with a shared model.

    The 2-JVP "half-total" form drops cross terms ∂A/∂x · ẋ and ∂v/∂R · Ṙ.
    These are zero only when the model has fully separate rot_net + trans_net
    branches (model_split=True). For shared networks (FoldFlow IpaNetwork,
    ReQFlow FlowModel, etc.), the cross terms are non-zero and this form
    gives a biased gradient. Empirically: toy W2² plateaus at ~0.27 vs the
    ~0.20 reachable with use_total_derivative=True (1-JVP combined form).

    Additional cost of the legacy 2-JVP + 1 standard forward layout:
    with dropout/batchnorm, the 3 forwards see 3 different model states,
    so the aux loss and consistency loss become mutually inconsistent.
    1-JVP fixes this — all primals come from a single forward.
    """
    global _TOTAL_DERIV_WARNED
    if _TOTAL_DERIV_WARNED:
        return
    _TOTAL_DERIV_WARNED = True
    warnings.warn(
        "use_total_derivative=False uses 2-JVP 'half-total' form which DROPS "
        "cross terms (∂A/∂x · ẋ and ∂v/∂R · Ṙ). This is biased on shared "
        "models (model_split=False — e.g. FoldFlow IpaNetwork, ReQFlow "
        "FlowModel). On shared models, training plateaus / fails to converge. "
        "Use use_total_derivative=True (1-JVP combined form) unless you have "
        "fully separate rot_net + trans_net branches.",
        UserWarning,
        stacklevel=3,
    )

def _fd_jvp(model_fn, primals, tangents, eps: float = 1e-3):
    """Central finite-difference replacement for torch.func.jvp.

    Same signature as torch.func.jvp: returns (primal_out, tangent_out).
    Cost: 3× forward passes. Numerically correct even when forward-mode AD
    is broken on a particular module (e.g. ReQFlow IPA).
    """
    primal_out = model_fn(*primals)
    plus_in  = tuple(p + eps * t for p, t in zip(primals, tangents))
    minus_in = tuple(p - eps * t for p, t in zip(primals, tangents))
    out_plus  = model_fn(*plus_in)
    out_minus = model_fn(*minus_in)

    def _diff(p, m):
        if p is None or m is None:
            return None
        return (p - m) / (2 * eps)

    if isinstance(primal_out, (tuple, list)):
        tangent_out = type(primal_out)(_diff(p, m) for p, m in zip(out_plus, out_minus))
    else:
        tangent_out = _diff(out_plus, out_minus)
    return primal_out, tangent_out


def _jvp_dispatch(model_fn, primals, tangents, *, use_fd_jvp: bool, fd_eps: float,
                  jvp_mode: str = None):
    """Pick the JVP backend. jvp_mode (if set) overrides use_fd_jvp:
    'forward' = torch.func.jvp, 'autograd' = torch.autograd.functional.jvp
    (reverse/double-backward), 'fd' = central finite-difference."""
    mode = jvp_mode if jvp_mode else ("fd" if use_fd_jvp else "forward")
    if mode == "fd":
        return _fd_jvp(model_fn, primals, tangents, eps=fd_eps)
    if mode == "autograd":
        import torch.autograd.functional as _AF
        return _AF.jvp(model_fn, primals, tangents, create_graph=torch.is_grad_enabled())
    return torch.func.jvp(model_fn, primals, tangents)


from se3meanflow.utilities.so3_geometry import (
    hat_operator_mat,
    left_jacobian_SO3,
)


# ---------------------------------------------------------------------------
# Helpers (replicated from se3_loss.py to avoid coupling).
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


# ---------------------------------------------------------------------------
# Combined SE(3) MeanFlow loss
# ---------------------------------------------------------------------------

class SE3NLoss(nn.Module):
    """Combined SO(3)^N + R^3N MeanFlow consistency loss.

    Internally runs two JVPs (one per manifold) with disjoint tangent
    directions — same math as legacy SO3NAlgebraLoss + MeanFlowEuclidean_loss.
    The 3rd "standard forward" present in the legacy training code is dropped:
    A_avg, v_avg, and final_rigids are recovered from the JVP primals.

    Why two JVPs (not one):
        Combining both manifold tangents into a single JVP introduces
        ∂A/∂xt · dz and ∂v/∂Rt · R_dot cross terms that the original code
        ignores. In ReQFlow's coupled IPA architecture these are non-zero
        (see tests/test_se3_loss_merged.py — Merge-B diverges by ~15%
        on L_rot). Two-JVP / shared-primal is the safe optimum.
    """

    def __init__(self) -> None:
        super().__init__()

    # ----- forward ----------------------------------------------------------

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
        version: str = "mf",
        small_t: bool = False,
        Jacobian_grad: bool = False,
        eps2: float = 1e-11,
        verbose: bool = False,
        use_total_derivative: bool = True,   # the False (2-JVP) path raises; default flipped so callers need not pass it
        with_jacobian: bool = True,
        use_fd_jvp: bool = False,
        fd_jvp_eps: float = 1e-3,
        jvp_mode: str = None,
        t_eps: float = 0.01,
        return_avg_velocities: bool = True,
    ) -> Dict[str, Any]:
        """Compute combined SE(3) MeanFlow loss.

        Args:
            model_fn:    callable(Rt, xt, t, s) -> (A_avg, v_avg, final_rigids).
                         A_avg: (B,N,3) — rotation Lie-algebra velocity (or B_t = t·A_avg if small_t)
                         v_avg: (B,N,3) — translation velocity (or B_t = t·v_avg if small_t)
                         final_rigids: any pass-through (e.g. for FM/aux losses)
            Rt:          (B,N,3,3) interpolated rotations (model input)
            xt:          (B,N,3)   interpolated translations (model input, in scaled or angstrom space — caller's choice but consistent with v_target)
            t,s:         (B,)      time and integration interval start
            Omegat:      (B,N,3,3) target rotation velocity (skew-symmetric matrix)
            v_target:    (B,N,3)   target translation velocity (same units as v_avg)
            version:     "mf" or "imf" — see legacy SO3NAlgebraLoss docstring
            small_t:     if True, model_fn returns B_t = t·A and B_t = t·v rather than A,v
            Jacobian_grad: True allows gradients through left_jacobian_SO3 (more memory)
            eps2:        Jacobian regulariser (only used when Jacobian_grad=True)
            verbose:     if True, also return diagnostic tensors
            use_total_derivative:
                If False (default): two JVPs, "half-total" form — A's tangent
                includes ∂A/∂R · Ṙ but NOT ∂A/∂x · ẋ; v's tangent includes
                ∂v/∂x · ẋ but NOT ∂v/∂R · Ṙ.  Matches the original MeanFlow
                paper's partial-derivative-across-spaces assumption.
                If True: single JVP with combined tangent (R_dot, dz, 1, 0)
                for (Rt, xt, t, s); A's and v's tangents are full total
                derivatives along the (R, x) trajectory, including the
                cross-space terms ∂A/∂x · ẋ and ∂v/∂R · Ṙ.  Mathematically
                more accurate when the model has cross-coupling (e.g. shared
                IPA trunk); has no numerical effect when ∂A/∂x = 0 and
                ∂v/∂R = 0 by construction (e.g. decoupled networks).

        Returns:
            dict with:
              "L_rot":        (B,)   per-sample SO(3) loss (sum over residues)
              "L_trans":      (B,)   per-sample R^3 loss   (sum over residues)
              "A_avg":        (B,N,3) primal rotation velocity (recovered from B_t/t when small_t)
              "v_avg":        (B,N,3) primal translation velocity (same)
              "final_rigids": pass-through from model_fn's 3rd output
              "dbg":          dict of debug tensors (None unless verbose)
        """
        if version not in ("mf", "imf"):
            raise ValueError(f"Unsupported version {version}, expected 'mf' or 'imf'")
        if Omegat.ndim != 4 or Omegat.shape[-2:] != (3, 3):
            raise ValueError(f"Omegat must be (B,N,3,3), got {tuple(Omegat.shape)}")
        if Rt.ndim != 4 or Rt.shape[-2:] != (3, 3):
            raise ValueError(f"Rt must be (B,N,3,3), got {tuple(Rt.shape)}")
        if Omegat.shape[:2] != Rt.shape[:2]:
            raise ValueError("Batch mismatch between Omegat and Rt")

        B = Rt.shape[0]
        device, dtype = Rt.device, Rt.dtype

        with torch.amp.autocast("cuda", enabled=False):
            t, s = _normalize_ts(t, s, B, device, dtype)
            v_target_d = v_target.to(device=device, dtype=dtype)

            # ============================================================
            # Compute the trajectory tangents Ṙ = R · Omega and ẋ = dz.
            # These are reused by both partial (2-JVP) and total (1-JVP) modes.
            # For imf, A and v at (s=t) come from a single shared model_fn call.
            # ============================================================
            # ============================================================
            # small_t h-tangent rescaling (applies to BOTH mf and imf):
            # Instead of computing JVP with unit t-tangent (output = dB/dt)
            # and multiplying by h=(t-s) afterward, we absorb h into ALL
            # tangents (R_dot, dz, t). By JVP linearity the output becomes
            # h·dB/dt directly. This:
            #   1. For imf, eliminates the explicit `/t` in Omegat_eff/dz
            #      (which amplifies model-output error by 1/t when t→0).
            #      Algebraic identity: (h/t)·hat(A_at_tt)=(h/t)·hat(t·A)=h·hat(A).
            #   2. For mf, removes the post-JVP h_b3*dB_dt multiplication and
            #      naturally bounds the JVP output by h (≤ t ≤ 1).
            #   3. Removes the need for _clip_dB_dt (no /t blowup possible).
            # large_t (small_t=False) path is unchanged.
            # ============================================================
            if version == "imf":
                imf_out = model_fn(Rt, xt, t, t)
                A_at_tt, v_at_tt = imf_out[0], imf_out[1]
                if small_t:
                    # imf small_t: scale A_at_tt (a 3-vec, B,N,3) by h/t BEFORE
                    # hat, so resulting Omegat_eff = hat((h/t)·A_at_tt) =
                    # hat(h·A) algebraically — no explicit /t division.
                    h_over_t_vec = ((t - s) / t)[:, None, None]  # (B, 1, 1)
                    Omegat_eff = hat_operator_mat(h_over_t_vec * A_at_tt)
                    h_over_t_x = ((t - s) / t).view((B,) + (1,) * (xt.ndim - 1))
                    dz = h_over_t_x * v_at_tt
                else:
                    Omegat_eff = hat_operator_mat(A_at_tt)
                    dz = v_at_tt
            else:                                              # version == "mf"
                if small_t:
                    # mf small_t: target Omegat is (B,N,3,3); broadcast h with
                    # 4-dim singleton to match. v_target is (B,N,3).
                    h_rot4 = (t - s)[:, None, None, None]  # (B, 1, 1, 1)
                    Omegat_eff = h_rot4 * Omegat
                    h_x = (t - s).view((B,) + (1,) * (xt.ndim - 1))
                    dz = h_x * v_target_d
                else:
                    Omegat_eff = Omegat
                    dz = v_target_d

            # t-tangent: h for small_t (both versions), 1 otherwise.
            if small_t:
                tangent_t = (t - s)
            else:
                tangent_t = torch.ones_like(t)
            R_dot = Rt @ Omegat_eff

            if use_total_derivative:
                # ========================================================
                # Single combined JVP — total derivative along (R, x) trajectory.
                # Tangent: (Rt = Ṙ, xt = ẋ, t = 1, s = 0)
                # A's tangent = ∂A/∂R · Ṙ + ∂A/∂x · ẋ + ∂A/∂t      (full total)
                # v's tangent = ∂v/∂R · Ṙ + ∂v/∂x · ẋ + ∂v/∂t      (full total)
                # ========================================================
                def fn_combined(Rt_in: torch.Tensor, xt_in: torch.Tensor,
                                t_in: torch.Tensor, s_in: torch.Tensor):
                    return model_fn(Rt_in, xt_in, t_in, s_in)

                primals_combined, tangents_combined = _jvp_dispatch(
                    fn_combined,
                    (Rt, xt, t, s),
                    (R_dot, dz, tangent_t, torch.zeros_like(s)),
                    use_fd_jvp=use_fd_jvp, fd_eps=fd_jvp_eps, jvp_mode=jvp_mode,
                )
                if len(primals_combined) < 2:
                    raise ValueError("model_fn must return at least (A_avg, v_avg) as tensors")
                U_rot = primals_combined[0]
                final_rigids = primals_combined[2:] if len(primals_combined) > 2 else None
                dU_rot = tangents_combined[0]
                U_trans = primals_combined[1]                     # v_avg primal
                dU_trans = tangents_combined[1]

                # DEBUG (env-gated, no behavior change): compare the JVP tangent
                # computed three ways on the SAME primals/tangents — forward-mode
                # (torch.func.jvp), reverse/autograd (torch.autograd.functional.jvp),
                # and central finite-difference (FD). If they agree, the JVP is
                # trustworthy; if they diverge, forward-mode AD is unreliable here.
                if os.environ.get("DEBUG_JVP_COMPARE", "0") == "1":
                    import torch.autograd.functional as _AF
                    _p = (Rt, xt, t, s)
                    _v = (R_dot, dz, tangent_t, torch.zeros_like(s))
                    _, _tan_fwd = torch.func.jvp(fn_combined, _p, _v)
                    with torch.no_grad():
                        _, _tan_ag = _AF.jvp(fn_combined, _p, _v)
                        _, _tan_fd = _fd_jvp(fn_combined, _p, _v, eps=fd_jvp_eps)
                    def _rel(a, b):
                        return ((a - b).norm() / b.norm().clamp(min=1e-8)).item()
                    for _nm, _k in (("rot", 0), ("trans", 1)):
                        _f, _a, _d = _tan_fwd[_k], _tan_ag[_k], _tan_fd[_k]
                        print(f"[JVP-CMP {_nm}] |fwd|={_f.norm().item():.3e} "
                              f"|autograd|={_a.norm().item():.3e} |fd|={_d.norm().item():.3e} | "
                              f"rel(fwd,fd)={_rel(_f,_d):.2e} rel(autograd,fd)={_rel(_a,_d):.2e} "
                              f"rel(fwd,autograd)={_rel(_f,_a):.2e}", flush=True)
            else:
                # ========================================================
                # DEPRECATED: 2-JVP "half-total" form (use_total_derivative=False).
                # Biased on shared models (FoldFlow IPA, ReQFlow) — drops the
                # cross terms ∂A/∂x·ẋ and ∂v/∂R·Ṙ. Empirically caused training
                # plateaus before being replaced by the 1-JVP combined form.
                # Kept disabled to prevent accidental use.
                # ========================================================
                raise NotImplementedError(
                    "use_total_derivative=False (2-JVP 'half-total' form) is "
                    "deprecated and disabled. Use use_total_derivative=True "
                    "(1-JVP combined form), which is the validated mathematically "
                    "correct path on shared models. See git history for the old "
                    "split implementation if needed."
                )
                # ----- ORIGINAL 2-JVP IMPLEMENTATION (commented out) ------
                # _warn_half_total_form_once()
                # def fn_rot(Rt_in: torch.Tensor, t_in: torch.Tensor, s_in: torch.Tensor):
                #     return model_fn(Rt_in, xt, t_in, s_in)
                #
                # primals_rot, tangents_rot = _jvp_dispatch(
                #     fn_rot,
                #     (Rt, t, s),
                #     (R_dot, tangent_t, torch.zeros_like(s)),
                #     use_fd_jvp=use_fd_jvp, fd_eps=fd_jvp_eps,
                # )
                # if len(primals_rot) < 2:
                #     raise ValueError("model_fn must return at least (A_avg, v_avg) as tensors")
                # U_rot = primals_rot[0]
                # final_rigids = primals_rot[2:] if len(primals_rot) > 2 else None
                # dU_rot = tangents_rot[0]
                #
                # def fn_trans(xt_in: torch.Tensor, t_in: torch.Tensor, s_in: torch.Tensor):
                #     return model_fn(Rt, xt_in, t_in, s_in)
                #
                # primals_trans, tangents_trans = _jvp_dispatch(
                #     fn_trans,
                #     (xt, t, s),
                #     (dz, tangent_t, torch.zeros_like(s)),
                #     use_fd_jvp=use_fd_jvp, fd_eps=fd_jvp_eps,
                # )
                # U_trans = primals_trans[1]
                # dU_trans = tangents_trans[1]

            # ============================================================
            # Recover A_avg / v_avg from primals (handle small_t case).
            # ============================================================
            if not small_t:
                A_avg = U_rot
                dA_dt = dU_rot.detach()
                A_st = (t - s)[:, None, None] * A_avg
                dA_st_dt = A_avg + (t - s)[:, None, None] * dA_dt

                v_avg = U_trans
                dv_dt = dU_trans.detach()
                h_b = (t - s).view((B,) + (1,) * (xt.ndim - 1))
                vtgt = v_avg + h_b * dv_dt
            else:
                # small_t: model_fn returns B_t = t * A (or v).
                # MeanFlow adaptation: callers should sample t >= 1e-8
                # (current trainers use t_min=1e-6). Do not clamp t here:
                # using the raw sampler value keeps denominator bugs visible.
                if torch.any(t <= 0):
                    raise ValueError("SE3NLoss small_t expects positive t; recommended t >= 1e-8.")
                if torch.any(t < 1e-8):
                    warnings.warn(
                        "SE3NLoss small_t received t < 1e-8; denominator is unclamped.",
                        stacklevel=2,
                    )
                t_b = t[:, None, None]
                h_b3 = (t - s)[:, None, None]
                h_over_t = h_b3 / t_b
                s_over_t = s[:, None, None] / t_b
                B_tA = U_rot
                A_st = h_over_t * B_tA
                # JVP tangents are h-scaled at the call site → dU_rot is
                # h·dB/dt directly. No need to multiply by h_b3 here, and no
                # _clip_dB_dt needed (output naturally bounded by h ≤ t ≤ 1).
                h_dB_dt = dU_rot.detach()
                # MeanFlow small_t rescaling: t * dA_st_dt. The eventual loss
                # divides the squared residual by t^2, so this is algebraically
                # identical to the original formula, while preserving the
                # stop-gradient on the original -A_theta term.
                t_dA_st_dt = B_tA + (h_dB_dt - h_over_t * B_tA).detach()
                dA_st_dt = None

                t_b_x = t.view((B,) + (1,) * (xt.ndim - 1))
                h_b_x = (t - s).view((B,) + (1,) * (xt.ndim - 1))
                s_over_t_x = s.view((B,) + (1,) * (xt.ndim - 1)) / t_b_x
                B_t_v = U_trans
                # Same: dU_trans is h·dB_v/dt directly (h-tangent absorbed).
                h_dB_dt_v = dU_trans.detach()
                # Same rescaling for translation: t * vtgt.
                h_over_t_x = h_b_x / t_b_x
                t_vtgt = B_t_v + (h_dB_dt_v - h_over_t_x * B_t_v).detach()
                vtgt = None

            # ============================================================
            # SO(3) loss
            #   with_jacobian=True (default, replicates SO3NAlgebraLoss):
            #     Omega_pred = hat( J(A_st) · dA_st/dt )
            #     Mathematically correct: dA_st/dt is the time-derivative of
            #     the Lie algebra element, J converts it to the SO(3) tangent
            #     (left-Jacobian for SO(3)).
            #   with_jacobian=False (ablation, for stability):
            #     Omega_pred = hat( dA_st/dt )
            #     Drops left-Jacobian. Approximates the tangent in the
            #     small-rotation limit. May be more numerically stable when
            #     ‖A_st‖ is large (J becomes ill-conditioned at angle → π).
            # ============================================================
            if with_jacobian:
                if Jacobian_grad:
                    J_mat = left_jacobian_SO3(A_st, eps2=eps2)
                    if small_t:
                        lhs_vec_scaled = torch.einsum("...ij,...j->...i", J_mat, t_dA_st_dt)
                        lhs_vec = None
                    else:
                        lhs_vec = torch.einsum(
                            "...ij,...j->...i",
                            J_mat, dA_st_dt,
                        )
                else:
                    J_mat = left_jacobian_SO3(A_st.detach(), eps2=0.0)
                    if small_t:
                        lhs_vec_scaled = torch.einsum("...ij,...j->...i", J_mat, t_dA_st_dt)
                        lhs_vec = None
                    else:
                        lhs_vec = torch.einsum(
                            "...ij,...j->...i",
                            J_mat, dA_st_dt,
                        )
            else:
                # Skip Jacobian — directly treat dA_st/dt as the SO(3) tangent vector.
                if small_t:
                    lhs_vec_scaled = t_dA_st_dt
                    lhs_vec = None
                else:
                    lhs_vec = dA_st_dt
            if small_t:
                t_b_rot = t[:, None, None, None]
                diff_rot = hat_operator_mat(lhs_vec_scaled) - t_b_rot * Omegat
                Omega_pred = None
            else:
                Omega_pred = hat_operator_mat(lhs_vec)
                diff_rot = Omega_pred - Omegat
            # 0.5 normalises the 3x3 skew Frobenius^2 to the axis-angle 3-vec
            # MSE scale (||hat(w)||_F^2 = 2||w||^2), matching the alpha-Flow /
            # quaternion losses and the EquiGraspFlow FM rotation loss. (This is
            # the +0.5 fix from main; the adapter branch predated it.)
            loss_per_component = 0.5 * (diff_rot * diff_rot).sum(dim=(-1, -2))
            L_rot = loss_per_component.sum(dim=1)
            if small_t:
                small_t_denom = t.clamp(min=t_eps).square()
                L_rot = L_rot / small_t_denom

            # ============================================================
            # R^3 loss (Euclidean MSE on velocity target).
            # ============================================================
            if small_t:
                t_b_x_loss = t.view((B,) + (1,) * (xt.ndim - 1))
                diff_trans = t_b_x_loss * v_target_d - t_vtgt
                diff_trans2 = diff_trans ** 2
            else:
                diff_trans2 = (v_target_d - vtgt) ** 2
            L_trans = diff_trans2.sum(dim=-1).sum(dim=1)
            if small_t:
                L_trans = L_trans / small_t_denom

            dbg: Optional[Dict[str, torch.Tensor]] = None
            if verbose:
                dbg = {
                    "A_st": A_st.detach(),
                    "dA_st_dt": dA_st_dt.detach() if dA_st_dt is not None else None,
                    "B_t": B_tA.detach() if small_t else None,
                    "h_dB_dt": dU_rot.detach() if small_t else None,
                    "lhs_vec": lhs_vec.detach() if lhs_vec is not None else None,
                    "lhs_vec_scaled": lhs_vec_scaled.detach() if small_t else None,
                    "Omega_pred": Omega_pred.detach() if Omega_pred is not None else None,
                    "Omegat": Omegat.detach(),
                    "loss_per_component": loss_per_component.detach(),
                    "vtgt": vtgt.detach() if vtgt is not None else None,
                    "v_avg": v_avg.detach() if not small_t else None,
                    "dv_dt": dU_trans.detach() if not small_t else None,
                    "dB_dt_v": dU_trans.detach() if small_t else None,
                }
                self.dbg = dbg
            if small_t and return_avg_velocities:
                # Return conventional average velocities for caller compatibility,
                # but only after the scaled residuals are built.
                A_avg = B_tA / t_b
                v_avg = B_t_v / t_b_x

        return {
            "L_rot": L_rot,
            "L_trans": L_trans,
            "A_avg": A_avg if return_avg_velocities else None,
            "v_avg": v_avg if return_avg_velocities else None,
            "A_times_t": B_tA if small_t else A_avg * t[:, None, None],
            "v_times_t": B_t_v if small_t else v_avg * t.view((B,) + (1,) * (xt.ndim - 1)),
            "final_rigids": final_rigids,
            "dbg": dbg,
        }

    # ----- helpers (kept compatible with SO3NAlgebraLoss) -------------------

    @staticmethod
    def _clip_dB_dt(
        dB_dt: torch.Tensor,
        dBdt_clip: float = 5.0,
    ) -> torch.Tensor:
        if dBdt_clip > 0:
            dB_norms = dB_dt.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            scale = (dBdt_clip / dB_norms).clamp(max=1.0)
            dB_dt = dB_dt * scale
        return dB_dt
