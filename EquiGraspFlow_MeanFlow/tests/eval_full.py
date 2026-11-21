"""Rigorous EMD eval on the FULL test set, matching the published EquiGraspFlow
protocol (all test objects x num_rots, EMD with translation/scale=8, Hungarian),
averaged over multiple generation draws. Reports mean/std/median + per-instance
array saved to .npy for paired (po-vs-base) comparison.

Env: CKPT_EVAL=path  CAT=Mug|Laptop|Bowl|Pencil  NDRAW=3  NROT=3  NMAX=512
     NFE_LIST=1,5,20  OUT=path.npy
"""
import os, torch, numpy as np
from scipy.optimize import linear_sum_assignment
import sys
_EGFMF = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _EGFMF)                     # loaders/, models/, utils/
sys.path.insert(0, os.path.dirname(_EGFMF))    # bundled se3meanflow package

from loaders.acronym import AcronymFullPointCloud
from models.vn_dgcnn import VNDGCNNEncoder
from models.vn_vector_fields import VNVectorFields
from models.equi_grasp_flow_meanflow import EquiGraspFlowMeanFlow, default_mf_args
from utils.distributions import SO3_uniform_R3_normal
from se3meanflow.utilities.so3_geometry import log_so3

DEV = "cuda"; SCALE = 8.0
CKPT = os.environ["CKPT_EVAL"]; CAT = os.environ["CAT"]
NDRAW = int(os.environ.get("NDRAW", "3")); NROT = int(os.environ.get("NROT", "3"))
NMAX = int(os.environ.get("NMAX", "512"))
NFE = [int(x) for x in os.environ.get("NFE_LIST", "1,5,20").split(",")]
OUT = os.environ.get("OUT", "")

BASELINE = os.environ.get("BASELINE", "0") in {"1", "true"}
if os.environ.get("SE3DIF") == "1":
    # PoiNt-SE(3)-Dif baseline through the IDENTICAL EMD protocol (n = GT count,
    # full matching). T maps to Langevin steps (T_fit=0,k=1); SE3DIF_NATIVE=1 uses
    # their paper setting (T=70,T_fit=50,k=2) regardless of the requested T.
    import sys as _sys
    _sys.path.insert(0, os.path.join(os.path.dirname(_EGFMF), "simeval", "theseus_shim"))
    _sys.path.insert(0, os.path.join(os.path.dirname(_EGFMF), "simeval", "gd_ref"))
    from se3dif.models.loader import load_model as _sdload
    from se3dif.samplers.grasp_samplers import Grasp_AnnealedLD as _ALD
    _sdm = _sdload({"device": DEV, "pretrained_model": "grasp_dif_multi"})
    class _SD:
        def sample(self, pc, nums, T=20, **kw):
            n = int(nums[0])
            ctx = pc.to(DEV)[0].T[None, ...].float()
            outs = []
            with torch.enable_grad():
                for k0 in range(0, n, 256):                # chunk to bound memory
                    k = min(256, n - k0)
                    _sdm.set_latent(ctx, batch=k)
                    if os.environ.get("SE3DIF_NATIVE") == "1":
                        gen = _ALD(_sdm, batch=k, T=70, T_fit=50, k_steps=2, device=DEV)
                    else:
                        gen = _ALD(_sdm, batch=k, T=max(T, 1), T_fit=0, k_steps=1, device=DEV)
                    outs.append(gen.sample(batch=k).detach())
            return [torch.cat(outs, 0)]
    m = _SD()
    BASELINE = None    # sentinel: skip both model-construction branches below
if os.environ.get("BRIDGER") == "1":
    # BRIDGER (SI sampler, grasp_diffusion fork) through the identical EMD protocol.
    import sys as _sys
    import scipy.spatial.transform as _sst
    _sys.path.insert(0, os.path.join(os.path.dirname(_EGFMF), "simeval", "theseus_shim"))
    _sys.path.insert(0, os.path.join(os.path.dirname(_EGFMF), "simeval", "bridger_grasp"))
    from se3dif.models.loader import load_model as _brload
    from se3dif.samplers.grasp_si_samplers import Grasp_SI as _GSI
    _brm = _brload({"device": DEV, "pretrained_model": "pcl_heuristic"})
    class _BR:
        def sample(self, pc, nums, T=20, **kw):
            n = int(nums[0]); P = pc.to(DEV)[0].T.float()
            outs = []
            with torch.enable_grad():
                for k0 in range(0, n, 256):
                    k = min(256, n - k0)
                    rot = _sst.Rotation.random(k).as_matrix()
                    Hi = np.eye(4)[None].repeat(k, 0); Hi[:, :3, :3] = rot
                    pr = float(P.pow(2).sum(-1).sqrt().max().item())
                    base = np.zeros((k, 3, 1)); base[:, 2, :] = pr + 0.5
                    Hi[:, :3, 3:] -= np.matmul(rot, base)
                    Hi = torch.as_tensor(Hi).float().to(DEV)
                    _brm.set_latent(P[None, ...], batch=k)
                    gen = _GSI(_brm, batch=k, T=max(T, 1), device=DEV)
                    outs.append(gen.sample(Hi).detach())
            return [torch.cat(outs, 0)]
    m = _BR()
    BASELINE = None
enc = VNDGCNNEncoder(num_neighbors=40, dims=[1, 21, 21, 42, 85, 170, 341], use_bn=False)
if BASELINE is True:
    # Original pretrained EquiGraspFlow (one-time FM field) through our Euler sampler
    # via SamplerEquivWrapper (spatial<->body conversion). Lets us sweep NFE fairly.
    from models.vn_vector_fields_onetime import OneTimeVNVectorFields
    from models.baseline_wrapper import SamplerEquivWrapper
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    sd = ck["model_state"]
    enc.load_state_dict({k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}, strict=True)
    base_vf = OneTimeVNVectorFields(dims=[346, 256, 256, 128, 128, 128, 2], use_bn=False)
    base_vf.load_state_dict({k[len("vector_field."):]: v for k, v in sd.items() if k.startswith("vector_field.")}, strict=True)
    m = EquiGraspFlowMeanFlow(0.2, 2.0, SO3_uniform_R3_normal, enc,
                              SamplerEquivWrapper(base_vf), None, default_mf_args()).to(DEV)
    m.eval()
    print(f"loaded BASELINE {os.path.basename(CKPT)} cat={CAT} ndraw={NDRAW} nrot={NROT}", flush=True)
elif BASELINE is not None and os.environ.get("ONETIME") == "1":
    # our-trained EGF-equivalent (onetime FM) ckpt from formal_train MODEL=onetime
    from models.vn_vector_fields_onetime import OneTimeVNVectorFields
    from models.baseline_wrapper import TrainTimeWrapper
    vf = TrainTimeWrapper(OneTimeVNVectorFields(dims=[346, 256, 256, 128, 128, 128, 2], use_bn=False))
    mf = default_mf_args(); mf.spatial_rot = True; mf.spatial_sign = 1.0
    m = EquiGraspFlowMeanFlow(0.2, 2.0, SO3_uniform_R3_normal, enc, vf, None, mf).to(DEV)
    ck = torch.load(CKPT, map_location=DEV, weights_only=False)
    m.load_state_dict(ck["model"])
    if os.environ.get("EMA_EVAL") == "1" and ck.get("ema") is not None:
        with torch.no_grad():
            for n, p_ in m.named_parameters():
                if n in ck["ema"]: p_.copy_(ck["ema"][n].to(DEV))
    m.eval()
    print(f"loaded ONETIME {os.path.basename(CKPT)} step={ck.get('step')}", flush=True)
elif BASELINE is not None:
    vf_dims = ([int(x) for x in os.environ["VF_DIMS"].split(",")]
               if os.environ.get("VF_DIMS") else [347, 256, 256, 128, 128, 128, 2])
    vf = VNVectorFields(dims=vf_dims, use_bn=False, use_adaln=False)
    mf = default_mf_args(); mf.spatial_rot = True; mf.spatial_sign = 1.0
    m = EquiGraspFlowMeanFlow(0.2, 2.0, SO3_uniform_R3_normal, enc, vf, None, mf).to(DEV)
    ck = torch.load(CKPT, map_location=DEV, weights_only=False)
    m.load_state_dict(ck["model"])
    if os.environ.get("EMA_EVAL") == "1" and ck.get("ema") is not None:
        with torch.no_grad():
            for n, p in m.named_parameters():
                if n in ck["ema"]: p.copy_(ck["ema"][n].to(DEV))
        print("[ema] loaded EMA weights for eval", flush=True)
    m.eval()
    print(f"loaded {os.path.basename(CKPT)} step={ck.get('step')} cat={CAT} ndraw={NDRAW} nrot={NROT}", flush=True)

AUG = os.environ.get("AUG", "SO3")   # 'None' | 'z' | 'SO3' (paper reports None and SO3-aug)
ds = AcronymFullPointCloud(split="test", obj_types=[CAT], augmentation=AUG, scale=8,
                           num_rots=(1 if AUG == "None" else NROT))
print(f"test instances (objs x rots) = {len(ds)}", flush=True)


@torch.no_grad()
def emd(gen, gt):
    Rg, pg = gen[:, :3, :3], gen[:, :3, 3] / SCALE
    Rt, pt = gt[:, :3, :3], gt[:, :3, 3] / SCALE
    M, N = Rg.shape[0], Rt.shape[0]
    rot = log_so3(torch.einsum('mji,njk->mnik', Rg, Rt).reshape(M * N, 3, 3)).reshape(M, N, 3)
    dp = pg[:, None] - pt[None]
    c = (rot.pow(2).sum(-1) + dp.pow(2).sum(-1)).sqrt()
    ri, ci = linear_sum_assignment(c.cpu().numpy())
    return c[ri, ci].mean().item()


# SEED_BASE convention: seed = SEED_BASE + NFE (SEED_BASE=100 -> seed=nfe+100),
# so every method at a given NFE sees identical sampling noise (reproducible + seed-matched).
SEED_BASE = os.environ.get("SEED_BASE")
if SEED_BASE is not None:  # reproducible gt subsampling too
    torch.manual_seed(int(SEED_BASE)); torch.cuda.manual_seed_all(int(SEED_BASE))
# cache instances once (fixed gt subsample) so noise is matched across NFE/methods
insts = []
for i in range(len(ds)):
    it = ds[i]; pc = it["pc"].unsqueeze(0).to(DEV); gt = it["Ts_grasp"].to(DEV)
    if gt.shape[0] > NMAX:
        gt = gt[torch.randperm(gt.shape[0], device=DEV)[:NMAX]]
    insts.append((pc, gt, gt.shape[0]))

# per-instance EMD: rows = test instances, averaged over draws; one column per NFE
per_inst = {T: [] for T in NFE}
with torch.no_grad():
    for T in NFE:
        if SEED_BASE is not None:
            torch.manual_seed(int(SEED_BASE) + T); torch.cuda.manual_seed_all(int(SEED_BASE) + T)
        for pc, gt, n in insts:
            draws = [emd(m.sample(pc, torch.tensor([n], device=DEV), T=T,
                                  sampler=os.environ.get("SAMPLER", "euler"),
                                  rot_schedule=os.environ.get("ROT_SCHEDULE", "linear"),
                                  exp_rate=float(os.environ.get("EXP_RATE", "10.0")))[0], gt)
                     for _ in range(NDRAW)]
            per_inst[T].append(float(np.mean(draws)))
        print(f"  nfe{T} done", flush=True)

for T in NFE:
    a = np.array(per_inst[T])
    print(f"[FULL-EMD] {CAT} {os.path.basename(CKPT)} nfe{T}: "
          f"mean={a.mean():.4f} std={a.std():.4f} median={np.median(a):.4f} n_inst={len(a)}", flush=True)
if OUT:
    np.savez(OUT, **{f"nfe{T}": np.array(per_inst[T]) for T in NFE})
    print(f"saved per-instance EMD -> {OUT}", flush=True)
