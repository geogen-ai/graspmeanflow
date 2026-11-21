"""Formal training run (staged schedule). Trains a fresh two-time model on the
robot grasp data with:

  * loss schedule: alpha-Flow for the first SWITCH_FRAC (90%) with alpha annealed
    1 -> ALPHA_FLOOR (0.1), then MeanFlow (full-t) for the last 10%.
  * normalization schedule: rot/trans loss normalization OFF for the first 90%,
    ON for the last 10% (when alpha is small / MeanFlow), as scheduled.
  * adaLN: USE_ADALN on/off (two runs to compare).
  * full point clouds (baseline setting); start on a SMALL dataset (Mug), expand
    to all 4 categories later via OBJ_TYPES.
  * resumable: checkpoints model+optimizer+step every CKPT_EVERY (survives
    preemption). Multi-NFE EMD eval (T=1/5/20) every EVAL_EVERY.

    USE_ADALN=1 OBJ_TYPES=Mug N_STEPS=100000 python -u tests/formal_train.py
"""
import os
import pathlib, json, time
import sys

_EGFMF = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _EGFMF)                     # loaders/, models/, utils/
sys.path.insert(0, os.path.dirname(_EGFMF))    # bundled se3meanflow package

import torch
import numpy as np
from scipy.optimize import linear_sum_assignment
from omegaconf import OmegaConf

from loaders import get_dataloader
from loaders.acronym import AcronymFullPointCloud
from models.vn_dgcnn import VNDGCNNEncoder
from models.vn_vector_fields import VNVectorFields
from models.equi_grasp_flow_meanflow import EquiGraspFlowMeanFlow, default_mf_args
from utils.distributions import SO3_uniform_R3_normal
from se3meanflow.utilities.so3_geometry import log_so3

# Derive the repo root from this file's location, or take REPO from the env,
# rather than hardcoding one user's path (previously an absolute path).
REPO = os.environ.get(
    "REPO",
    str(pathlib.Path(__file__).resolve().parents[1]),   # .../EquiGraspFlow_MeanFlow
)
OBJ_TYPES = os.environ.get("OBJ_TYPES", "Mug").split(",")
USE_ADALN = os.environ.get("USE_ADALN", "0").lower() in {"1", "true", "yes"}
N_STEPS = int(os.environ.get("N_STEPS", "100000"))
SWITCH_FRAC = float(os.environ.get("SWITCH_FRAC", "0.9"))
ALPHA_FLOOR = float(os.environ.get("ALPHA_FLOOR", "0.1"))
LR = float(os.environ.get("LR", "1e-4"))
WD = float(os.environ.get("WD", "1e-6"))
PRINT_EVERY = int(os.environ.get("PRINT_EVERY", "500"))
EVAL_EVERY = int(os.environ.get("EVAL_EVERY", "5000"))
CKPT_EVERY = int(os.environ.get("CKPT_EVERY", "2000"))
EVAL_OBJ = int(os.environ.get("EVAL_OBJ", "6"))
EVAL_MAXG = int(os.environ.get("EVAL_MAXG", "512"))
# grasps sampled per object per step (minibatch over grasps). All ~1800 grasps
# per object -> B'~7200 makes the OT pairing (exact_ot) O(B'^3) the bottleneck;
# 256 -> B'~1024 keeps OT cheap and adds per-step diversity. 0 = use all.
GRASPS_PER_OBJ = int(os.environ.get("GRASPS_PER_OBJ", "256"))
NFE_LIST = [int(x) for x in os.environ.get("NFE_LIST", "1,5,20").split(",")]
SCALE = 8.0
TAG = os.environ.get("TAG", f"formal_{'adaln' if USE_ADALN else 'plain'}_{'-'.join(OBJ_TYPES)}")
CKPT = os.environ.get("CKPT", f"{REPO}/ckpt/{TAG}.pth")
LOG = os.environ.get("LOG", f"{REPO}/ckpt/{TAG}.jsonl")
RESET = os.environ.get("RESET_CKPT", "0").lower() in {"1", "true", "yes"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SWITCH = int(SWITCH_FRAC * N_STEPS)


@torch.no_grad()
def emd_se3(gen, gt):
    Rg, pg = gen[:, :3, :3], gen[:, :3, 3] / SCALE
    Rt, pt = gt[:, :3, :3], gt[:, :3, 3] / SCALE
    M, N = Rg.shape[0], Rt.shape[0]
    rot = log_so3(torch.einsum('mji,njk->mnik', Rg, Rt).reshape(M * N, 3, 3)).reshape(M, N, 3)
    dp = pg[:, None, :] - pt[None, :, :]
    cost = (rot.pow(2).sum(-1) + dp.pow(2).sum(-1)).sqrt()
    ri, ci = linear_sum_assignment(cost.cpu().numpy())
    return cost[ri, ci].mean().item()


@torch.no_grad()
def eval_nfe(model, eval_set):
    model.eval()
    out = {}
    for T in NFE_LIST:
        es = [emd_se3(model.sample(pc, torch.tensor([gt.shape[0]], device=DEVICE),
                                   T=T, sampler="euler")[0], gt) for pc, gt in eval_set]
        out[f"emd_nfe{T}"] = float(np.mean(es))
    model.train()
    return out


def set_schedule(model, step):
    """alpha-Flow (anneal, norm off) for first 90%; MeanFlow (norm on) for last 10%."""
    a = model.mf_args
    a.small_t = False
    a.alpha_k_s, a.alpha_k_e, a.alpha_floor = 0, SWITCH, ALPHA_FLOOR
    if step < SWITCH:
        a.objective, a.normalize = "alpha", False
    else:
        # final-phase objective/normalization are configurable (disentangle A/B/C)
        a.objective = os.environ.get("FINAL_OBJ", "fm+semigroup")
        a.normalize = os.environ.get("FINAL_NORM", "1") in {"1", "true"}


def main():
    torch.manual_seed(int(os.environ.get("SEED", "0")))
    os.makedirs(os.path.dirname(CKPT), exist_ok=True)
    print(f"=== FORMAL TRAIN | obj_types={OBJ_TYPES} adaLN={USE_ADALN} steps={N_STEPS} "
          f"switch@{SWITCH} alpha_floor={ALPHA_FLOOR} dev={DEVICE} ===", flush=True)

    encoder = VNDGCNNEncoder(num_neighbors=40, dims=[1, 21, 21, 42, 85, 170, 341], use_bn=False)
    if os.environ.get("MODEL") == "onetime":
        # isolation: baseline ONE-TIME field (ignores s) trained with OUR loss,
        # to test whether the bug is the two-time model vs the loss/convention.
        from models.vn_vector_fields_onetime import OneTimeVNVectorFields
        from models.baseline_wrapper import TrainTimeWrapper
        vf = TrainTimeWrapper(OneTimeVNVectorFields(
            dims=[346, 256, 256, 128, 128, 128, 2], use_bn=False))
    else:
        # VF_DIMS overrides the flow-head channel widths (capacity ablation for global
        # multi-category training). Input 347 (encoder feat) and output 2 are fixed.
        vf_dims = ([int(x) for x in os.environ["VF_DIMS"].split(",")]
                   if os.environ.get("VF_DIMS") else [347, 256, 256, 128, 128, 128, 2])
        vf = VNVectorFields(dims=vf_dims, use_bn=False, use_adaln=USE_ADALN)
    model = EquiGraspFlowMeanFlow(
        p_uncond=float(os.environ.get("P_UNCOND", "0.2")),
        guidance=float(os.environ.get("GUIDANCE", "2.0")), init_dist=SO3_uniform_R3_normal,
        encoder=encoder, vector_field=vf, ode_solver=None, mf_args=default_mf_args()).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    # debug overrides
    if os.environ.get("CASE"):
        model.mf_args.case = os.environ["CASE"]
    if os.environ.get("ALPHA_FIXED"):
        model.mf_args.alpha_fixed = float(os.environ["ALPHA_FIXED"])
    if os.environ.get("SPATIAL_ROT", "0") in {"1", "true"}:
        model.mf_args.spatial_rot = True
        model.mf_args.spatial_sign = float(os.environ.get("SPATIAL_SIGN", "1.0"))
    if os.environ.get("OT_W_ROT"):           # OT-pairing cost weight only (not loss weight)
        model.mf_args.ot_w_rot = float(os.environ["OT_W_ROT"])
    if os.environ.get("OT_W_TRANS"):
        model.mf_args.ot_w_trans = float(os.environ["OT_W_TRANS"])
    if os.environ.get("OT_PER_OBJECT", "0") in {"1", "true"}:
        model.mf_args.ot_per_object = True
    # MeanFlow JVP/Jacobian ablation flags (diagnostics)
    # WITH_JAC is retired: the Jacobian is not optional. MeanFlow's rotation
    # identity is w = J(A_st) . dA_st/dt, so dropping J does not ablate this
    # objective, it silently replaces it with the small-rotation linearisation of
    # a different one. WITH_JAC=1 is a no-op; WITH_JAC=0 fails loudly rather than
    # training with J anyway (scripts/run_mfablation.sh sets it).
    if os.environ.get("WITH_JAC") and os.environ["WITH_JAC"] not in {"1", "true"}:
        raise SystemExit(
            "WITH_JAC=0 is no longer supported: the SO(3) Jacobian is intrinsic to "
            "the MeanFlow objective, not a flag. Use FINAL_OBJ=semigroup or =alpha "
            "for a Jacobian-free loss."
        )
    if os.environ.get("JACOBIAN"):
        model.mf_args.jacobian = os.environ["JACOBIAN"]   # "forward" / "inverse"
    if os.environ.get("ROT_CLIP"):        # Huber radius on the MeanFlow rot residual
        model.mf_args.rot_clip = float(os.environ["ROT_CLIP"])
    if os.environ.get("W_ANCHOR"):
        model.mf_args.w_anchor = float(os.environ["W_ANCHOR"])
    if os.environ.get("W_CONSISTENCY"):
        model.mf_args.w_consistency = float(os.environ["W_CONSISTENCY"])
    if os.environ.get("SG_W"):        # weight on the consistency term
        model.mf_args.w_consistency = float(os.environ["SG_W"])
    if os.environ.get("LOSS_VERSION"):                # imf | mf
        model.mf_args.loss_version = os.environ["LOSS_VERSION"]
    if os.environ.get("NORM_P"):
        model.mf_args.norm_p = float(os.environ["NORM_P"])
    if os.environ.get("W_MEANFLOW"):                  # Stage-3 fm_mf weight (default 0.1)
        model.mf_args.w_meanflow = float(os.environ["W_MEANFLOW"])
    if os.environ.get("NORMALIZE"):
        model.mf_args.normalize = os.environ["NORMALIZE"] in {"1", "true"}
    # optional warm-start: load weights from another checkpoint at step 0
    # (continue-training ablations from a shared alpha-Flow init)
    if os.environ.get("INIT_CKPT") and not (not RESET and os.path.exists(CKPT)):
        ick = torch.load(os.environ["INIT_CKPT"], map_location=DEVICE, weights_only=False)
        model.load_state_dict(ick["model"])
        print(f"[init] warm-started weights from {os.environ['INIT_CKPT']}", flush=True)
    print(f"[model] params={sum(p.numel() for p in model.parameters()):,} "
          f"case={model.mf_args.case} alpha_fixed={getattr(model.mf_args,'alpha_fixed',None)}", flush=True)

    start = 1
    if not RESET and os.path.exists(CKPT):
        ck = torch.load(CKPT, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck["model"])
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        else:                       # released checkpoints ship weights only
            print("[resume] no optimizer state in checkpoint; "
                  "continuing with a fresh optimizer", flush=True)
        start = ck["step"] + 1
        print(f"[resume] {CKPT} from step {start}", flush=True)

    # ---- EMA : exponential moving average of weights ----
    USE_EMA = os.environ.get("USE_EMA", "1") == "1"
    EMA_DECAY = float(os.environ.get("EMA_DECAY", "0.999"))
    ema = None
    if USE_EMA:
        ema = {n: p.detach().clone() for n, p in model.named_parameters()}
        if not RESET and os.path.exists(CKPT):
            _ck = torch.load(CKPT, map_location=DEVICE, weights_only=False)
            if "ema" in _ck and _ck["ema"] is not None:
                ema = {n: v.to(DEVICE) for n, v in _ck["ema"].items()}
                print("[ema] resumed EMA weights", flush=True)
    def eval_ema(eval_set):  # swap EMA weights in, eval, restore
        backup = {n: p.detach().clone() for n, p in model.named_parameters()}
        with torch.no_grad():
            for n, p in model.named_parameters(): p.copy_(ema[n])
        r = eval_nfe(model, eval_set)
        with torch.no_grad():
            for n, p in model.named_parameters(): p.copy_(backup[n])
        return r

    cfg = OmegaConf.load(f"{REPO}/configs/equigraspflow_meanflow_full.yml")
    cfg.data.train.dataset.obj_types = OBJ_TYPES
    if os.environ.get("OBJECTS"):        # objects per step; overrides yaml at runtime
        cfg.data.train.batch_size = int(os.environ["OBJECTS"])
        print(f"[cfg] batch_size (objects/step) = {cfg.data.train.batch_size}", flush=True)
    if os.environ.get("NUM_WORKERS"):
        cfg.data.train.num_workers = int(os.environ["NUM_WORKERS"])
    loader = get_dataloader("train", cfg.data.train)

    # ReFlow: train on the model's own (noise -> generated) pairs from a buffer.
    REFLOW = os.environ.get("REFLOW_BUFFER")
    if REFLOW:
        buf = torch.load(REFLOW, map_location="cpu")           # list of {pc, x0_gen, x1}
        RBATCH = int(os.environ.get("REFLOW_OBJ", "8"))
        print(f"[reflow] buffer {REFLOW}: {len(buf)} objects, batch={RBATCH}", flush=True)
        def reflow_loader():
            while True:
                objs = [buf[i] for i in torch.randperm(len(buf))[:RBATCH].tolist()]
                pc = torch.stack([o["pc"] for o in objs]).to(DEVICE)
                ts, rn = [], []
                for o in objs:
                    m = o["x0_gen"].shape[0]
                    idx = (torch.randperm(m)[:GRASPS_PER_OBJ] if GRASPS_PER_OBJ > 0
                           else torch.arange(m))
                    ts.append(o["x0_gen"][idx].to(DEVICE))
                    rn.append(o["x1"][idx].to(DEVICE))
                yield {"pc": pc, "Ts_grasp": ts, "reflow_noise": torch.cat(rn, 0)}
        loader = reflow_loader()

    tds = AcronymFullPointCloud(split="test", obj_types=OBJ_TYPES, augmentation="SO3", scale=8, num_rots=1)
    eval_set = [(tds[i]["pc"].unsqueeze(0).to(DEVICE), tds[i]["Ts_grasp"][:EVAL_MAXG].to(DEVICE))
                for i in range(min(EVAL_OBJ, len(tds)))]

    def save(step):
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step,
                    "ema": ema}, CKPT)

    logf = open(LOG, "a")
    model.train(); step = start - 1; t0 = time.time(); tl = [t0, step]
    done = False
    while not done:
        for data in loader:
            step += 1
            if step > N_STEPS:
                done = True; break
            set_schedule(model, step)
            data["pc"] = data["pc"].to(DEVICE)
            gs = [g.to(DEVICE) for g in data["Ts_grasp"]]
            # reflow already subsampled (and paired x0_gen<->reflow_noise) — don't re-subsample
            if GRASPS_PER_OBJ > 0 and not REFLOW:
                gs = [g[torch.randperm(g.shape[0], device=g.device)[:GRASPS_PER_OBJ]] for g in gs]
            data["Ts_grasp"] = gs
            opt.zero_grad()
            res = model.step(data, None, "train", opt)
            if USE_EMA:
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        ema[n].mul_(EMA_DECAY).add_(p.detach(), alpha=1.0 - EMA_DECAY)
            if step % PRINT_EVERY == 0:
                ph = "alpha" if step < SWITCH else "meanflow"
                inst = (time.time() - tl[0]) / max(1, step - tl[1]) * 1000   # instantaneous ms/it
                tl = [time.time(), step]
                mem = torch.cuda.max_memory_allocated() / 1e9 if DEVICE.type == "cuda" else 0
                print(f"[step {step}] {ph} a={model.last_alpha:.3f} norm={model.mf_args.normalize} "
                      f"loss={res['scalar/train/loss']:.4f} ({inst:.0f}ms/it, peak {mem:.1f}GB)", flush=True)
            if step % CKPT_EVERY == 0:
                save(step)
            if step % EVAL_EVERY == 0:
                row = {"step": step, **eval_nfe(model, eval_set), "loss": res['scalar/train/loss'],
                       "alpha": model.last_alpha, "phase": "alpha" if step < SWITCH else "meanflow"}
                if USE_EMA:
                    row.update({f"ema_{k}": v for k, v in eval_ema(eval_set).items()})
                print(f"[eval @ {step}] " + "  ".join(f"{k}={v:.4f}" for k, v in row.items() if "emd" in k), flush=True)
                logf.write(json.dumps(row) + "\n"); logf.flush()
    save(N_STEPS); logf.close()
    print("FORMAL TRAIN DONE", flush=True)


if __name__ == "__main__":
    main()
