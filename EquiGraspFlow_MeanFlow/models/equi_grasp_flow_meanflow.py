"""EquiGraspFlow trunk trained with the SE(3) MeanFlow loss.

`EquiGraspFlowMeanFlow` mirrors `EquiGraspFlow`'s public interface (`step`,
`sample`) so trainers/grasp_trainer.py works unchanged. The encoder and the
(two-time) VN vector field are reused as-is; only the training objective and
the inference integrator change:

  * training  -- SE3NMeanFlowLoss (spatial-frame MeanFlow) instead of plain FM MSE
  * inference -- 1-NFE (single Euler step) instead of multi-step ODE solve

Time-direction convention (see ADAPTER_DESIGN.md): EquiGraspFlow flows
noise(t=0) -> data(t=1); the reference library flows data(t=0) -> noise(t=1). We
therefore feed the grasp poses as (R0, x0) and the noise as (R1, x1).

Requires the `se3meanflow` package at the repository root to be on
PYTHONPATH.
"""
import math
from types import SimpleNamespace

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from se3meanflow.loss.spatial_meanflow_se3_loss import SE3NMeanFlowLoss
from se3meanflow.loss.spatial_alphaflow_se3_loss import SpatialSE3AlphaFlowFullTLoss
from se3meanflow.loss.spatial_semigroup_se3_loss_ours import SpatialSE3SemigroupLoss
from se3meanflow.utilities.spatial_se3_sampler import SpatialSE3MeanFlowSampler
from se3meanflow.utilities.spatial_so3_geometry import spatial_so3_step
from se3meanflow.utilities.so3_geometry import (
    so3_exp, exp_so3, log_so3, sample_uniform_so3_like,
    vee_operator, hat_operator,
)
from se3meanflow.inference.alphaflow_rotmat import (
    sample_alphaflow_ode, sample_alphaflow_consistency,
)
from se3meanflow.models.time_sampler import sample_two_timesteps


def default_mf_args():
    """SE(3) MeanFlow / alpha-Flow hyper-parameters.

    Default objective is the FULL-t MeanFlow loss: per the
    AAAI plan (Step 1) we wire the full-t version, since the model returns the
    interval-averaged velocity directly. `objective` selects the training loss:
        "meanflow" -> SE3NMeanFlowLoss    (JVP-based, spatial frame)
        "alpha"    -> SpatialSE3AlphaFlowFullTLoss (JVP-free, alpha curriculum)
    """
    return SimpleNamespace(
        # objective + loss
        # objective: "alpha" (phase 1) or "<anchor>+<consistency>" (phase 2),
        # anchor in {fm, endpoint}, consistency in {semigroup, meanflow}.
        objective="fm+semigroup",
        loss_version="mf",     # "mf" is the stable target-driven tangent
        # Rotation-velocity frame. spatial_rot=True is the pipeline (sampler,
        # loss, JVP tangent, Jacobian and inference step are all spatial).
        # spatial_sign flips the sign of the spatial target (ablation).
        spatial_rot=True, spatial_sign=1.0,
        # jacobian: which of the two equivalent writings of the rotation
        # identity J(A_st).dA_st/dt = omega_t to use.
        #   "inverse" (default, preferred): target form -- regress A_avg onto the
        #      detached target J^{-1}(A_st).omega_t - (t-s).dA_avg/dt (identity
        #      metric, stop-grad on the whole target; matches the R^3 branch).
        #   "forward": residual form ||J(A_st).dA_st/dt - omega_t||^2 (same
        #      optimum, metric weighted by J^T J).
        # J / J^{-1} are ALWAYS on a detached A_st -- the Jacobian never carries
        # a gradient (the old Jacobian_grad knob is gone; it was always False).
        # There is no `with_jacobian` key -- J is never optional.
        jacobian="inverse",
        # Robustness knobs, both OFF by default (None) so nothing changes
        # unless asked. rot_clip: Huber radius on the rotation residual
        # inside the MeanFlow loss. grad_clip: global grad-norm cap before
        # optimizer.step() -- there was no gradient clipping anywhere in
        # this repo, and JVP objectives are prone to occasional spikes.
        # Safety nets, sized to almost never fire. rot_clip is a Huber radius
        # on the rotation residual (100 rad is far outside anything sane);
        # grad_clip caps the global grad norm. Both report their trigger rate
        # so 'almost never' is measured, not assumed.
        rot_clip=100.0, grad_clip=2.0,
        t_eps=0.01,
        # Adaptive reweight, applied ONLY to the alpha / MeanFlow terms and
        # to rot / trans independently. norm_p_warmup ramps p from 0 over
        # that many steps (0 = straight to norm_p).
        normalize=True, norm_p=0.5, norm_eps=1e-6, norm_p_warmup=0,
        w_rot=0.5, w_trans=0.5,
        # L = w_anchor * anchor + w_consistency * consistency.
        # w_anchor is a plain constant for now; once MeanFlow is shown to be
        # stable it is the knob to decay so the consistency term takes over.
        w_anchor=1.0, w_consistency=1.0,
        # alpha-Flow sigmoid curriculum (only used when objective=="alpha")
        alpha_fixed=None, alpha_k_s=0, alpha_k_e=80000,
        alpha_gamma=25.0, alpha_floor=5e-3,
        # degenerate FM-recovery: force s=t (MeanFlow collapses to flow-matching)
        force_s_equal_t=False,
        # adapter-only spatial-frame rotation fix (no loss change). The body-frame
        # rotation velocity's conditional marginal cancels to ~0 (model won't
        # rotate); training on the SPATIAL velocity (R_noise . vee(Omega)) and
        # converting back to body in the sampler fixes it. Works for the FM target;
        # the MeanFlow/alpha-Flow average-velocity geodesic math stays body-frame.
        # OT-paired interpolation sampler
        # case="ot" pairs noise to data by OT. ot_per_object=True does it WITHIN
        # each object's grasps; the global alternative pairs across objects,
        # which breaks the per-object conditioning the model is trained on (each
        # grasp carries its own object's encoder feature z) and costs O(B'^3) --
        # measured 3.1 s for B'=4096 vs 80 ms for 16 x 256.
        case="ot", ot_method="exact_ot", ot_per_object=True, obtain_zt=False,
        # two-timestep sampler (see se3meanflow/models/time_sampler.py)
        tr_sampler="v2", t_min=1e-6, t_max=1.0, ratio=0.75,
        P_mean_t=-0.6, P_std_t=1.6, P_mean_r=-4.0, P_std_r=1.6, warmup_epochs=0,
    )


def baseline_aligned_mf_args(objective="fm+semigroup", degenerate=False):
    """mf_args aligned to the EquiGraspFlow baseline loss.

    The loss-equivalence test (tests/loss_equivalence_test.py) shows our loss
    recovers EquiGraspFlow's MSE-mean flow-matching loss EXACTLY when:
        normalize = False           (baseline applies no per-sample reweighting)
        w_rot = w_trans = 1/6       (their MSE means over all 6 components)
    and case='base' (identity pairing, no OT) to match a fixed seed.

    `degenerate=True` additionally forces the FM-collapse used for verification:
        alpha-Flow -> alpha_fixed=1 ;  MeanFlow -> force_s_equal_t=True.
    Leave degenerate=False for the formal (aligned-weighting) training run.
    """
    a = default_mf_args()
    a.objective = objective
    a.normalize = False
    a.w_rot = a.w_trans = 1.0 / 6.0
    a.case = "base"
    if degenerate:
        if objective in ("alpha", "alphaflow"):
            a.alpha_fixed = 1.0
        else:
            a.force_s_equal_t = True
    return a


# ---------------------------------------------------------------------------
# Objective = anchor + w * consistency
#
#   anchor       weight 1, stabilises training by tying the field to the data
#                  "fm"        model(t,t) vs the flow-matching velocity target
#                  "endpoint"  predicted data endpoint vs the true endpoint (RVFM)
#   consistency  weight w_consistency, buys few-step quality by enforcing that
#                the flow MAP is self-consistent
#                  "semigroup" two composed steps == one direct step (JVP-free)
#                  "meanflow"  the JVP MeanFlow identity
#
# semigroup and meanflow are ALTERNATIVES -- they enforce the same
# self-consistency by different routes -- so they are never combined, and
# neither is ever used as the other's anchor.
#
# Phase 1 is "alpha" (pure alpha-Flow); phase 2 is one of the four combinations.
# ---------------------------------------------------------------------------

ANCHORS = ("fm", "endpoint")
CONSISTENCIES = ("semigroup", "meanflow")
OBJECTIVES = ("alpha",) + tuple(f"{a}+{c}" for a in ANCHORS for c in CONSISTENCIES)


def _parse_objective(objective: str):
    """'fm+semigroup' -> ('fm', 'semigroup'). Raises on anything else."""
    anchor, sep, consistency = objective.partition("+")
    if not sep or anchor not in ANCHORS or consistency not in CONSISTENCIES:
        raise ValueError(
            f"objective must be one of {OBJECTIVES}, got {objective!r}"
        )
    return anchor, consistency


class EquiGraspFlowMeanFlow(torch.nn.Module):
    def __init__(self, p_uncond, guidance, init_dist, encoder, vector_field,
                 ode_solver, mf_args=None):
        super().__init__()

        self.p_uncond = p_uncond
        self.guidance = guidance

        self.init_dist = init_dist
        self.encoder = encoder
        self.vector_field = vector_field    # two-time VNVectorFields
        self.ode_solver = ode_solver        # kept for optional multi-step fallback

        self.mf_args = mf_args if mf_args is not None else default_mf_args()

        # Rotation frame. `spatial_rot` used to gate an adapter-level patch that
        # rotated the body target into the spatial frame but left the JVP tangent
        # in the body order (Rdot = Rt @ Omega) -- ~135% wrong against the true
        # derivative. It is now a genuine end-to-end frame selector: the sampler,
        # the loss (SE3NMeanFlowLoss.frame), the JVP tangent, the Jacobian and the
        # inference step all follow it.
        #
        # spatial_rot=False is currently refused, not because the MeanFlow loss
        # cannot do body (it can -- SE3NMeanFlowLoss(frame="body")), but because
        # the JVP-free alpha-Flow / semigroup losses only exist in spatial form in
        # se3meanflow/loss/; their body-frame counterparts were archived to
        # se3meanflow/loss/history/. Re-wiring those is a deliberate change, so it
        # fails loudly instead of silently running a mixed-frame objective.
        if not getattr(self.mf_args, "spatial_rot", True):
            raise ValueError(
                "mf_args.spatial_rot=False is not wired up. The MeanFlow loss "
                "supports frame='body', but the alpha-Flow and semigroup losses "
                "live only in spatial form under se3meanflow/loss/ (their body "
                "versions are in se3meanflow/loss/history/). Ask before enabling "
                "a body-frame run so the objective stays self-consistent."
            )
        # `with_jacobian` is retired, not merely defaulted: MeanFlow's rotation
        # identity IS w = J(A_st).dA_st/dt, so dropping J does not ablate this
        # objective, it swaps in the small-rotation linearisation of a different
        # one. There is no such key in default_mf_args; refuse it if someone sets
        # it anyway, rather than silently training WITH the Jacobian.
        if hasattr(self.mf_args, "with_jacobian") and not self.mf_args.with_jacobian:
            raise ValueError(
                "mf_args.with_jacobian=False is retired: the SO(3) Jacobian is "
                "intrinsic to the MeanFlow objective, not a flag. Use "
                "objective='semigroup' or 'alpha' for a Jacobian-free loss."
            )

        # Cross-object OT pairs one object's grasps with another object's noise,
        # which contradicts the per-object conditioning (z is repeat_interleaved
        # per object) and costs O(B'^3): measured 3.1 s at B'=4096 versus 80 ms
        # for the same work split as 16 x 256. Refuse it rather than let a run
        # silently pay for a pairing it should not want.
        if (self.mf_args.case == "ot"
                and not getattr(self.mf_args, "ot_per_object", True)):
            raise ValueError(
                "case='ot' requires ot_per_object=True. Global OT pairs across "
                "objects, contradicting the per-object conditioning, and is "
                "O(B'^3). Use ot_per_object=True, or case='base' for no OT."
            )

        self.spatial_sign = float(getattr(self.mf_args, "spatial_sign", 1.0))
        if self.spatial_sign not in (1.0, -1.0):
            raise ValueError(f"spatial_sign must be +1 or -1, got {self.spatial_sign}")

        self.sampler = SpatialSE3MeanFlowSampler(method=self.mf_args.ot_method)
        self.se3_n_loss = SE3NMeanFlowLoss(frame="spatial")
        # All four objectives use the SPATIAL-frame losses: the VN field emits the
        # world-frame (spatial) velocity, so every convention-carrying site --
        # interpolant, target, JVP tangent, Jacobian, step-back, composition order
        # -- must be spatial. No spatial->body wrapping remains anywhere.
        self.alpha_flow_loss_full_t = SpatialSE3AlphaFlowFullTLoss()
        self.semigroup_loss_ours = SpatialSE3SemigroupLoss()   # log-displacement semigroup

        # Step counter driving the alpha-Flow sigmoid curriculum. Buffer so it
        # moves with .to(device) and is saved/restored in checkpoints.
        self.register_buffer("num_updates", torch.zeros((), dtype=torch.long))
        self.last_alpha = 1.0

    # ── helpers ─────────────────────────────────────────────────────────
    def alpha_at(self, step: int) -> float:
        """Sigmoid alpha curriculum: 1.0 at step 0 -> alpha_floor (mirrors
        MeanFlowSE3.alpha_at). `alpha_fixed` overrides with a constant."""
        a = self.mf_args
        if getattr(a, "alpha_fixed", None) is not None:
            return float(a.alpha_fixed)
        k_s = int(getattr(a, "alpha_k_s", 0))
        k_e = int(getattr(a, "alpha_k_e", 80000))
        gamma = float(getattr(a, "alpha_gamma", 25.0))
        floor = float(getattr(a, "alpha_floor", getattr(a, "alpha_min", 5e-3)))
        if step <= k_s:
            return 1.0
        if step >= k_e:
            return floor
        scale = 1.0 / (k_e - k_s)
        offset = -(k_s + k_e) / 2.0 / (k_e - k_s)
        val = 1.0 - 1.0 / (1.0 + math.exp(-(scale * step + offset) * gamma))
        return max(val, floor)

    def _norm_p_at(self, step: int) -> float:
        """norm_p curriculum, 0 -> norm_p over the same window as alpha.

        The adaptive reweight is what stabilises the JVP objective, but at the
        very start every sample has a large loss and reweighting them all makes
        the signal uniform; ramping it in mirrors the alpha schedule.
        `norm_p_fixed` (or norm_p_warmup=0) pins it to the final value.
        """
        a = self.mf_args
        p_end = float(getattr(a, "norm_p", 0.5))
        warm = int(getattr(a, "norm_p_warmup", 0))
        if warm <= 0:
            return p_end
        return p_end * min(1.0, max(0.0, step / warm))

    def _reweight(self, loss: torch.Tensor) -> torch.Tensor:
        """Per-sample adaptive reweight  L / (L.detach() + eps)^p.

        APPLIES ONLY to the alpha-Flow and MeanFlow terms -- never to the FM or
        endpoint anchor. The anchor is a plain regression whose scale is already
        meaningful; reweighting it would flatten exactly the samples it is there
        to pull in. Rotation and translation are passed through separately, so
        each gets its own normalisation and neither can drag the other.
        """
        if not getattr(self.mf_args, "normalize", True):
            return loss
        p = self._norm_p_at(int(self.num_updates.item()))
        if p <= 0:
            return loss
        return loss / (loss.detach() + self.mf_args.norm_eps) ** p

    @staticmethod
    def _to_x_t(R, p):
        """(B,3,3) rotation + (B,3) translation -> (B,3,4) pose block.

        VNVectorFields reads only x_t[:, :3], so the homogeneous bottom row is
        unnecessary. Built with cat (no in-place writes) to stay clean under
        torch.func.jvp.
        """
        return torch.cat((R, p.unsqueeze(-1)), dim=-1)

    # ── training step: same interface as EquiGraspFlow.step ─────────────
    def step(self, data, losses, split, optimizer=None):
        pc = data['pc']
        x_1 = data['Ts_grasp']                       # list of (K_i, 4, 4)

        nums_grasps = torch.tensor([len(g) for g in x_1], device=pc.device)
        x_1 = torch.cat(x_1, dim=0)                  # (B', 4, 4)
        B = x_1.shape[0]
        device, dtype = x_1.device, x_1.dtype

        # Encode point cloud, broadcast each object's feature to its grasps
        z = self.encoder(pc).repeat_interleave(nums_grasps, dim=0)   # (B', C, 3)

        # Classifier-free-guidance dropout (pre-applied to z)
        if self.training and self.p_uncond > 0:
            mask = torch.bernoulli(
                torch.full((B,), self.p_uncond, device=device)
            ).bool()
            z = z.clone()
            z[mask] = 0.0

        # Convention: grasp data = (R0, x0), noise = (R1, x1)
        R0 = x_1[:, :3, :3].unsqueeze(1)             # (B', 1, 3, 3)
        x0 = x_1[:, :3,  3].unsqueeze(1)             # (B', 1, 3)
        # reflow: use the pre-paired noise from the buffer (noise that the model
        # itself mapped to each x0_gen) instead of fresh random noise.
        if data.get("reflow_noise") is not None:
            x_noise = data["reflow_noise"].to(device, dtype)   # (B', 4, 4)
        else:
            x_noise = self.init_dist(B, device)          # (B', 4, 4)
        R1 = x_noise[:, :3, :3].unsqueeze(1)
        x1 = x_noise[:, :3,  3].unsqueeze(1)

        # Per-object OT pairing (case='ot' + ot_per_object): reorder the NOISE
        # within each object's grasp group to its OT-optimal match against that
        # object's grasps, then run the sampler with case='base' on the pre-paired
        # noise. Unlike the library's global OT (which pairs across all objects in
        # the batch and so violates the per-object conditioning z), this respects
        # the per-object conditional, matching the independent-noise inference.
        sampler_case = self.mf_args.case
        if self.mf_args.case == "ot" and getattr(self.mf_args, "ot_per_object", False):
            ow_r = getattr(self.mf_args, "ot_w_rot", self.mf_args.w_rot)
            ow_t = getattr(self.mf_args, "ot_w_trans", self.mf_args.w_trans)
            perm = torch.arange(B, device=device)
            off = 0
            for k in nums_grasps.tolist():
                if k > 1:
                    sl = slice(off, off + k)
                    p = self.sampler.se3_ot_sampler.get_plan(
                        (x0[sl], R0[sl]), (x1[sl], R1[sl]), w_rot=ow_r, w_trans=ow_t)
                    _, ci = linear_sum_assignment(-np.asarray(p))   # data i -> noise ci[i]
                    perm[sl] = off + torch.as_tensor(ci, device=device, dtype=torch.long)
                off += k
            R1 = R1[perm]; x1 = x1[perm]
            sampler_case = "base"

        # Sample (t, s) and the OT-paired interpolant + targets
        t, s = sample_two_timesteps(self.mf_args, num_samples=B,
                                    device=device, dtype=dtype)
        # Degenerate FM-recovery: s=t makes MeanFlow's average velocity collapse
        # to the instantaneous flow-matching velocity (used for the baseline
        # loss-equivalence check; leave False for real training).
        if getattr(self.mf_args, "force_s_equal_t", False):
            s = t.clone()
        t, Rt, xt, Omegat, vt, _ = self.sampler.sample_location_and_velocity_by_se3_pair(
            R0, R1, x0, x1, t=t, case=sampler_case,
            obtain_zt=self.mf_args.obtain_zt,
            w_rot=getattr(self.mf_args, "ot_w_rot", self.mf_args.w_rot),
            w_trans=getattr(self.mf_args, "ot_w_trans", self.mf_args.w_trans),
        )

        # Omegat is already the SPATIAL rotation velocity: the sampler is
        # SpatialSE3MeanFlowSampler and the loss is SE3NMeanFlowLoss(frame="spatial"),
        # so no target rewriting is needed here any more (the old `spatial_rot`
        # patch rotated a body target but left the JVP tangent in the body order).
        # `spatial_sign` is kept as the sign ablation it always was.
        if self.spatial_sign != 1.0:
            Omegat = self.spatial_sign * Omegat

        if getattr(self.mf_args, "debug_shapes", False):
            sh = lambda x: tuple(x.shape)
            print(f"[shapes] pc={sh(pc)}  Ts_grasp(list len)={len(data['Ts_grasp'])}  "
                  f"nums_grasps={nums_grasps.tolist()}  B'={B}", flush=True)
            print(f"[shapes] z={sh(z)}  R0={sh(R0)} x0={sh(x0)}  R1={sh(R1)} x1={sh(x1)}",
                  flush=True)
            print(f"[shapes] t={sh(t)} s={sh(s)}  Rt={sh(Rt)} xt={sh(xt)}  "
                  f"Omegat={sh(Omegat)} vt={sh(vt)}", flush=True)

        # model_fn(Rt, xt, t, s) -> (A_avg, v_avg). The VN field is a velocity
        # head, so it emits the average velocity directly.
        def model_fn(Rt_in, xt_in, t_in, s_in):
            x_t = self._to_x_t(Rt_in.squeeze(1), xt_in.squeeze(1))   # (B', 3, 4)
            v6 = self.vector_field(z, t_in, s_in, x_t)               # (B', 6)
            A = v6[:, :3].unsqueeze(1)                               # (B', 1, 3)
            v = v6[:, 3:].unsqueeze(1)
            return A, v

        objective = str(getattr(self.mf_args, "objective", "fm+semigroup"))

        if objective in ("alpha", "alphaflow"):
            # Phase 1. alpha annealed 1 -> alpha_floor by the sigmoid curriculum.
            step_i = int(self.num_updates.item())
            alpha_val = self.alpha_at(step_i)
            self.last_alpha = alpha_val
            alpha = torch.full((B,), alpha_val, device=device, dtype=dtype)
            if alpha_val > 1.0 - 1e-6:      # avoid m = a*s + (1-a)*t = 0
                s = torch.minimum(s.clamp(min=1e-6), t)
            o = self.alpha_flow_loss_full_t(
                model_fn=model_fn, Rt=Rt, xt=xt, t=t, s=s,
                Omegat=Omegat, v_target=vt, alpha=alpha,
                t_eps=self.mf_args.t_eps, return_avg_velocities=False)
            out = {"L_rot": self._reweight(o["L_rot"]),
                   "L_trans": self._reweight(o["L_trans"])}
        else:
            # Phase 2:  L = anchor + w * consistency
            anchor, consistency = _parse_objective(objective)
            a_rot, a_trans = self._anchor_loss(anchor, model_fn, Rt, xt, R0, x0,
                                               t, Omegat, vt, B)
            c_rot, c_trans = self._consistency_loss(consistency, model_fn, Rt, xt,
                                                    t, s, Omegat, vt, B)
            wa = float(getattr(self.mf_args, "w_anchor", 1.0))
            wc = float(getattr(self.mf_args, "w_consistency", 1.0))
            out = {"L_rot": wa * a_rot + wc * c_rot,
                   "L_trans": wa * a_trans + wc * c_trans}
            # Record the WEIGHTED contribution of each arm. The consistency arm
            # is reweighted by norm_p and the anchor is not, so "which raw loss
            # is bigger" is not the same question as "which dominates the
            # gradient" -- this is the latter, which is what the weights should
            # be tuned against.
            with torch.no_grad():
                A = float((wa * (a_rot + a_trans)).mean())
                C = float((wc * (c_rot + c_trans)).mean())
                self.last_anchor = A
                self.last_consistency = C
                self.last_anchor_frac = A / max(A + C, 1e-12)

        # No normalisation here: it was already applied inside the alpha and
        # MeanFlow terms only. Anchors (FM / endpoint) stay un-reweighted.
        L_rot   = out["L_rot"].mean()   * self.mf_args.w_rot
        L_trans = out["L_trans"].mean() * self.mf_args.w_trans
        loss = L_rot + L_trans

        if optimizer is not None:
            loss.backward()
            gc = getattr(self.mf_args, "grad_clip", None)
            if gc is not None:
                # returns the total norm BEFORE clipping -- keep it so the
                # trigger rate is observable instead of guessed
                self.last_grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(self.parameters(), float(gc)))
            optimizer.step()
            self.num_updates += 1

        extra = {}
        if hasattr(self, "last_anchor"):
            extra = {f'scalar/{split}/anchor':      self.last_anchor,
                     f'scalar/{split}/consistency': self.last_consistency,
                     f'scalar/{split}/anchor_frac': self.last_anchor_frac}
        return {
            **extra,
            f'scalar/{split}/loss':    loss.item(),
            f'scalar/{split}/L_rot':   L_rot.item(),
            f'scalar/{split}/L_trans': L_trans.item(),
        }

    # ── inference ───────────────────────────────────────────────────────
    # ── objective pieces: anchor (weight 1) + consistency (weight w) ─────────

    def _anchor_loss(self, kind, model_fn, Rt, xt, R0, x0, t, Omegat, vt, B):
        """Stabilising term. Both variants read the model at s=t only."""
        A_tt, v_tt = model_fn(Rt, xt, t, t)          # (B,1,3) SPATIAL velocity

        if kind == "fm":
            # flow matching: the instantaneous velocity must match the target
            omega_tgt = vee_operator(Omegat)
            return ((A_tt - omega_tgt).pow(2).sum(-1).reshape(B),
                    (v_tt - vt).pow(2).sum(-1).reshape(B))

        # "endpoint": RVFM (arXiv 2502.12981). Integrate the instantaneous
        # velocity all the way to data (t -> 0) and regress that endpoint.
        #   x0_pred = x_t - t v_t ,  R0_pred = Exp(-t[A_t]) R_t   (spatial step)
        t_b3 = t.reshape(-1, 1, 1)
        x0_pred = xt - t_b3 * v_tt
        R0_pred = spatial_so3_step(Rt, A_tt, -t_b3)
        R_rel = torch.einsum('bnji,bnjk->bnik', R0, R0_pred)      # R0^T R0_pred
        return (log_so3(R_rel.reshape(-1, 3, 3)).pow(2).sum(-1).reshape(B),
                (x0_pred - x0).pow(2).sum(-1).reshape(B))

    def _consistency_loss(self, kind, model_fn, Rt, xt, t, s, Omegat, vt, B):
        """Few-step term. Two routes to the same self-consistency; pick one."""
        if kind == "meanflow":
            o = self.se3_n_loss(
                model_fn, Rt=Rt, xt=xt, t=t, s=s, Omegat=Omegat, v_target=vt,
                version=self.mf_args.loss_version,
                jacobian=getattr(self.mf_args, 'jacobian', 'inverse'),
                rot_clip=getattr(self.mf_args, 'rot_clip', None),
                return_avg_velocities=False)
            # the reweight applies to the MeanFlow term only (see _reweight)
            return (self._reweight(o["L_rot"].reshape(B)),
                    self._reweight(o["L_trans"].reshape(B)))

        # "semigroup": log-displacement form, spatial frame. Composes as
        # D(s,t) = D(m,t) D(s,m) and steps back by left multiplication, so the
        # model's spatial output feeds it directly.
        t_hi, t_lo = torch.maximum(t, s), torch.minimum(t, s)
        o = self.semigroup_loss_ours(model_fn, Rt=Rt, xt=xt, t=t_hi, s=t_lo)
        return o["L_rot"].reshape(B), o["L_trans"].reshape(B)

    def _guided_v6(self, z, z_unc, t, s, x_t):
        """CFG-blended (omega, v) 6-vector from the two-time VN field."""
        v6_c = self.vector_field(z,     t, s, x_t)
        v6_u = self.vector_field(z_unc, t, s, x_t)
        return (1 - self.guidance) * v6_u + self.guidance * v6_c

    @torch.no_grad()
    def sample(self, pc, nums_grasps, T=1, sampler="euler", min_t=1e-3, init_noise=None,
               rot_schedule="linear", exp_rate=10.0):
        """Generate grasp poses.

        sampler:
          * "euler"        average-velocity Euler over T steps (T=1 -> 1-NFE).
                            Deterministic given the start noise. Default.
          * "ode"          alpha-Flow Euler-to-endpoint sampler (predict data
                            endpoint at s=0, step a fraction toward it).
          * "consistency"  predict data endpoint, then re-noise to the next time
                            (SLERP/lerp). Usually beats ODE.

        Returns a list of (K_i, 4, 4) pose tensors, one per input object.
        """
        B = int(nums_grasps.sum())
        device = pc.device
        dtype = next(self.parameters()).dtype

        # Start from noise (the t=1 end). For reflow buffer generation we
        # pass the noise in so the (noise -> generated) pairing can be recorded.
        x_noise = self.init_dist(B, device) if init_noise is None else init_noise.to(device, dtype)
        Rt = x_noise[:, :3, :3]                      # (B', 3, 3)
        xt = x_noise[:, :3,  3]                      # (B', 3)

        z = self.encoder(pc).repeat_interleave(nums_grasps, dim=0)
        z_unc = torch.zeros_like(z)

        if sampler in ("ode", "consistency"):
            # Endpoint model_fn for the alpha-Flow samplers: query the avg
            # velocity over [t,0] (s=0) and convert to the data endpoint.
            def endpoint_fn(R_t, x_t, our_t, our_s):
                R = R_t.squeeze(1)                    # (B',3,3)
                p = x_t.squeeze(1)                    # (B',3)
                t_scalar = our_t.reshape(-1)
                zero_s = torch.zeros_like(t_scalar)
                v6 = self._guided_v6(z, z_unc, t_scalar, zero_s, self._to_x_t(R, p))
                A = v6[:, :3]                         # (B',3) avg velocity
                v = v6[:, 3:]
                # spatial-frame fix (must match the euler path): model output is the
                # SPATIAL rotation velocity -> convert to body (R_t^T . A) before the
                # body-frame exp. Without this the ODE/consistency samplers integrate
                # rotation in the wrong frame and degrade with more steps.
                t_b = our_t.view(-1, 1)
                pred_R = spatial_so3_step(R, A, -t_b).unsqueeze(1)   # (B',1,3,3)
                pred_x = (p - t_b * v).unsqueeze(1)             # (B',1,3)
                return {"pred_rotmats": pred_R, "pred_trans": pred_x}

            def noise_fn(b, n, dev, dt):
                xn = self.init_dist(b, dev)
                return (xn[:, :3, :3].unsqueeze(1).to(dev, dt),
                        xn[:, :3,  3].unsqueeze(1).to(dev, dt))

            sample_fn = (sample_alphaflow_consistency if sampler == "consistency"
                         else sample_alphaflow_ode)
            prot_traj, _ = sample_fn(
                endpoint_fn, R_init=Rt.unsqueeze(1), x_init=xt.unsqueeze(1),
                num_timesteps=max(T, 2), min_t=min_t,
                **({"noise_fn": noise_fn} if sampler == "consistency"
                   else {"rot_schedule": rot_schedule, "exp_rate": exp_rate}),
            )
            x_final, R_final = prot_traj[-1]
            Rt = R_final.squeeze(1).to(device, dtype)
            xt = x_final.squeeze(1).to(device, dtype)
        else:
            for k in range(T, 0, -1):
                t = torch.full((B,), k / T,       device=device, dtype=dtype)
                s = torch.full((B,), (k - 1) / T, device=device, dtype=dtype)
                dt = t - s                           # = 1/T
                v6 = self._guided_v6(z, z_unc, t, s, self._to_x_t(Rt, xt))
                A = v6[:, :3]                         # raw avg velocity (B', 3)
                v = v6[:, 3:]
                # spatial-frame fix: model output is SPATIAL rotation velocity ->
                # convert to body at the current Rt (R_t^T . A) before integrating.
                # Flow noise(t=1)->data(t=0): displacement over [s,t] is -dt*vel
                Rt = spatial_so3_step(Rt, A, -dt.view(-1, 1))
                xt = xt - dt.view(-1, 1) * v

        x_out = torch.eye(4, device=device, dtype=dtype).repeat(B, 1, 1)
        x_out[:, :3, :3] = Rt
        x_out[:, :3,  3] = xt

        return x_out.split(nums_grasps.tolist())
