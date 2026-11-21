"""Export grasps + matched meshes for Isaac Gym success-rate eval.

Frame handling (from loaders/acronym.py): the loader scales mesh by 8, centers on a
sampled-pc mean, rotates by R_r; generated grasps live in that frame. We export
(a) each instance's mesh transformed to METRIC units (scale 1/8 of the loader mesh,
same centering+rotation) as .obj, and (b) grasp poses with translation/8 — so the
sim consumes (mesh at identity, grasp poses) with zero bookkeeping.

Env: METHOD=gt|ours|egf  CKPT(ours)  NFE  AUG=None|SO3  NROT  N_GRASP=100
     OUTDIR  CATS  SEED_BASE=100
"""
import os, sys, json
from copy import deepcopy
import numpy as np
import torch
import open3d as o3d

REPO_OURS = os.environ.get("REPO_OURS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "EquiGraspFlow_MeanFlow"))
REPO_EGF = os.environ.get("REPO_EGF", "EquiGraspFlow")
DEV = "cuda"
METHOD = os.environ.get("METHOD", "gt")
AUG = os.environ.get("AUG", "SO3")
NROT = 1 if AUG == "None" else int(os.environ.get("NROT", "3"))
NFE = int(os.environ.get("NFE", "1"))
NG = int(os.environ.get("N_GRASP", "100"))
SEED_BASE = int(os.environ.get("SEED_BASE", "100"))
OUTDIR = os.path.abspath(os.environ["OUTDIR"])
CATS = os.environ.get("CATS", "Mug,Laptop,Bowl,Pencil").split(",")
os.makedirs(OUTDIR, exist_ok=True)

sys.path.insert(0, REPO_OURS)
sys.path.insert(0, os.path.dirname(os.path.abspath(REPO_OURS)))
os.chdir(REPO_OURS)
from loaders.acronym import AcronymFullPointCloud  # noqa: E402

sampler = None
if METHOD == "ours":
    from models.vn_dgcnn import VNDGCNNEncoder
    from models.vn_vector_fields import VNVectorFields
    from models.equi_grasp_flow_meanflow import EquiGraspFlowMeanFlow, default_mf_args
    from utils.distributions import SO3_uniform_R3_normal
    enc = VNDGCNNEncoder(num_neighbors=40, dims=[1, 21, 21, 42, 85, 170, 341], use_bn=False)
    vf_dims = ([int(x) for x in os.environ["VF_DIMS"].split(",")]
               if os.environ.get("VF_DIMS") else [347, 256, 256, 128, 128, 128, 2])
    if os.environ.get("ONETIME") == "1":
        from models.vn_vector_fields_onetime import OneTimeVNVectorFields
        from models.baseline_wrapper import TrainTimeWrapper
        vf = TrainTimeWrapper(OneTimeVNVectorFields(dims=[346, 256, 256, 128, 128, 128, 2], use_bn=False))
    else:
        vf = VNVectorFields(dims=vf_dims, use_bn=False, use_adaln=False)
    mf = default_mf_args(); mf.spatial_rot = True; mf.spatial_sign = 1.0
    GUID = float(os.environ.get("GUIDANCE", "2.0"))   # CFG weight (inference knob)
    m = EquiGraspFlowMeanFlow(0.2, GUID, SO3_uniform_R3_normal, enc, vf, None, mf).to(DEV)
    ck = torch.load(os.environ["CKPT"], map_location=DEV, weights_only=False)
    m.load_state_dict(ck["model"])
    if ck.get("ema") is not None:
        with torch.no_grad():
            for n, p in m.named_parameters():
                if n in ck["ema"]: p.copy_(ck["ema"][n].to(DEV))
    m.eval()
    SAMPLER = os.environ.get("SAMPLER", "euler")          # euler | ode | consistency
    ROT_SCHED = os.environ.get("ROT_SCHEDULE", "linear")  # linear | exp (exp inference)
    EXP_RATE = float(os.environ.get("EXP_RATE", "10.0"))
    def sampler(pc, n):
        return m.sample(pc.to(DEV), torch.tensor([n], device=DEV), T=NFE,
                        sampler=SAMPLER, rot_schedule=ROT_SCHED, exp_rate=EXP_RATE)[0]
elif METHOD == "se3dif":
    # PoiNt-SE(3)-Dif baseline (Urain et al. ICRA'23), pretrained grasp_dif_multi.
    # Same frame convention as ours: pc scaled x8, centered at pc-mean -> grasps in
    # that frame (their sample_pointcloud does P*8; P-=mean identically).
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "theseus_shim"))
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "gd_ref"))
    from se3dif.models.loader import load_model as se3dif_load
    from se3dif.samplers.grasp_samplers import Grasp_AnnealedLD
    T_ = int(os.environ.get("SE3DIF_T", "70"))
    TF_ = int(os.environ.get("SE3DIF_TFIT", "50"))
    K_ = int(os.environ.get("SE3DIF_K", "2"))
    m = se3dif_load({"device": DEV, "pretrained_model": "grasp_dif_multi"})
    def sampler(pc, n):
        ctx = pc.to(DEV)[0].T[None, ...].float()          # (1,3,N) -> (1,N,3)
        with torch.enable_grad():                          # AnnealedLD needs autograd
            m.set_latent(ctx, batch=n)
            gen = Grasp_AnnealedLD(m, batch=n, T=T_, T_fit=TF_, k_steps=K_, device=DEV)
            H = gen.sample(batch=n)
        return H.detach()
elif METHOD == "bridger":
    # BRIDGER grasp baseline (Chen et al. RSS'24) - stochastic-interpolant sampler,
    # fork of grasp_diffusion; ckpt pcl_heuristic (in-repo). Heuristic prior: random
    # rotations placed above the object; T = SI integration steps (= NFE).
    import scipy.spatial.transform as _sst
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "theseus_shim"))
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "bridger_grasp"))
    from se3dif.models.loader import load_model as _brload
    from se3dif.samplers.grasp_si_samplers import Grasp_SI
    BT_ = int(os.environ.get("BRIDGER_T", "40"))
    m = _brload({"device": DEV, "pretrained_model": "pcl_heuristic"})
    def sampler(pc, n):
        P = pc.to(DEV)[0].T.float()                        # (N,3) scale-8, centered
        rot = _sst.Rotation.random(n).as_matrix()
        Hi = np.eye(4)[None].repeat(n, 0); Hi[:, :3, :3] = rot
        pr = float(P.pow(2).sum(-1).sqrt().max().item())
        base = np.zeros((n, 3, 1)); base[:, 2, :] = pr + 0.5
        Hi[:, :3, 3:] -= np.matmul(rot, base)
        Hi = torch.as_tensor(Hi).float().to(DEV)
        with torch.enable_grad():
            m.set_latent(P[None, ...], batch=n)
            gen = Grasp_SI(m, batch=n, T=BT_, device=DEV)
            H = gen.sample(Hi)
        return H.detach()
elif METHOD == "egf":
    sys.path.insert(0, REPO_EGF)
    cwd = os.getcwd(); os.chdir(REPO_EGF)
    from omegaconf import OmegaConf
    from models import get_model
    from utils.ode_solvers import SE3_Euler
    cfg = OmegaConf.load(f"{REPO_EGF}/pretrained_models/equigraspflow_full/equigraspflow_full.yml")
    cfg.device = DEV
    cfg.model.checkpoint = f"{REPO_EGF}/pretrained_models/equigraspflow_full/model_best_val_loss.pkl"
    m = get_model(cfg.model).to(DEV); m.eval()
    m.ode_solver = SE3_Euler(num_steps=max(NFE, 1))
    os.chdir(cwd)
    def sampler(pc, n):
        return m.sample(pc.unsqueeze(0).to(DEV) if pc.dim() == 2 else pc.to(DEV),
                        torch.tensor([n], device=DEV))[0]

for cat in CATS:
    ds = AcronymFullPointCloud(split="test", obj_types=[cat], augmentation=AUG, scale=8, num_rots=NROT)
    print(f"[{cat}] instances={len(ds)} aug={AUG} nrot={NROT} method={METHOD} nfe={NFE}", flush=True)
    torch.manual_seed(SEED_BASE + NFE)
    np.random.seed(SEED_BASE + NFE)   # BRIDGER's prior uses scipy/numpy RNG
    all_grasps, mesh_files = [], []
    with torch.no_grad():
        for i in range(len(ds)):
            t_i, o_i, r_i = (x.item() for x in np.where(ds.data_idxs == i))
            # metric mesh matching this instance's frame
            # AUG in the filename: None and SO3 exports in the same OUTDIR previously
            # collided (SO3 reused unrotated None meshes for overlapping indices i,
            # silently deflating SO3 success for the first len(None) instances).
            mfile = f"{OUTDIR}/mesh_{AUG}_{cat}_{i}.obj"
            if not os.path.exists(mfile):
                mm = deepcopy(ds.mesh_list_types[t_i][o_i][r_i])
                mm.scale(1.0 / 8.0, center=(0, 0, 0))
                o3d.io.write_triangle_mesh(mfile, mm)
            mesh_files.append(os.path.basename(mfile))
            it = ds[i]
            if METHOD == "gt":
                gt = it["Ts_grasp"]
                idx = torch.randperm(gt.shape[0])[:NG]
                Ts = gt[idx].cpu().numpy().astype(np.float64)
            else:
                pc = it["pc"].unsqueeze(0)
                Ts = sampler(pc, NG).detach().cpu().numpy().astype(np.float64)
            Ts[:, :3, 3] /= 8.0
            all_grasps.append(Ts)
            if (i + 1) % 20 == 0: print(f"  ..{i+1}/{len(ds)}", flush=True)
    tag = f"{METHOD}{'' if METHOD in ('gt','') else f'_nfe{NFE}'}_{AUG}_{cat}"
    np.savez(f"{OUTDIR}/grasps_{tag}.npz",
             grasps=np.stack(all_grasps), meshes=json.dumps(mesh_files))
    print(f"[{cat}] saved grasps_{tag}.npz shape={np.stack(all_grasps).shape}", flush=True)
print("EXPORT_DONE", flush=True)
