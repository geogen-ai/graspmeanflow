"""ReQFlow post-training, step 1: generate (noise -> generated) grasp pairs from the
pretrained model on the TRAIN objects, and export them for grasp-success filtering.

Outputs (per category):
  rq_grasps_<cat>.npz : grasps (I,M,4,4) in METRIC frame + meshes json  -> Isaac eval
  rq_pairs_<cat>.pt   : list per instance of {pc, gen (M,4,4 scale-8), noise (M,4,4)}
                        -> buffer construction after filtering by the success mask

Env: CKPT  CATS  N_GEN=100  GEN_NFE=20  SAMPLER=euler  ROT_SCHEDULE=linear  EXP_RATE
     OUTDIR  SEED_BASE=100  VF_DIMS(optional)
"""
import os, sys, json
from copy import deepcopy
import numpy as np
import torch
import open3d as o3d

REPO_OURS = os.environ.get("REPO_OURS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "EquiGraspFlow_MeanFlow"))
DEV = "cuda"
CATS = os.environ.get("CATS", "Laptop,Mug,Bowl,Pencil").split(",")
N_GEN = int(os.environ.get("N_GEN", "100"))
GEN_NFE = int(os.environ.get("GEN_NFE", "20"))
SAMPLER = os.environ.get("SAMPLER", "euler")
ROT_SCHED = os.environ.get("ROT_SCHEDULE", "linear")
EXP_RATE = float(os.environ.get("EXP_RATE", "10.0"))
SEED_BASE = int(os.environ.get("SEED_BASE", "100"))
OUTDIR = os.environ["OUTDIR"]; os.makedirs(OUTDIR, exist_ok=True)

sys.path.insert(0, REPO_OURS); sys.path.insert(0, os.path.dirname(os.path.abspath(REPO_OURS))); os.chdir(REPO_OURS)
from loaders.acronym import AcronymFullPointCloud
from models.vn_dgcnn import VNDGCNNEncoder
from models.vn_vector_fields import VNVectorFields
from models.equi_grasp_flow_meanflow import EquiGraspFlowMeanFlow, default_mf_args
from utils.distributions import SO3_uniform_R3_normal

enc = VNDGCNNEncoder(num_neighbors=40, dims=[1, 21, 21, 42, 85, 170, 341], use_bn=False)
vf_dims = ([int(x) for x in os.environ["VF_DIMS"].split(",")]
           if os.environ.get("VF_DIMS") else [347, 256, 256, 128, 128, 128, 2])
vf = VNVectorFields(dims=vf_dims, use_bn=False, use_adaln=False)
mf = default_mf_args(); mf.spatial_rot = True; mf.spatial_sign = 1.0
m = EquiGraspFlowMeanFlow(0.2, 2.0, SO3_uniform_R3_normal, enc, vf, None, mf).to(DEV)
ck = torch.load(os.environ["CKPT"], map_location=DEV, weights_only=False)
m.load_state_dict(ck["model"])
if ck.get("ema") is not None:
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n in ck["ema"]: p.copy_(ck["ema"][n].to(DEV))
m.eval()

for cat in CATS:
    ds = AcronymFullPointCloud(split="train", obj_types=[cat], augmentation="None", scale=8, num_rots=1)
    print(f"[{cat}] train instances={len(ds)}", flush=True)
    torch.manual_seed(SEED_BASE)
    all_grasps, mesh_files, pairs = [], [], []
    with torch.no_grad():
        for i in range(len(ds)):
            t_i, o_i, r_i = (x.item() for x in np.where(ds.data_idxs == i))
            mfile = f"{OUTDIR}/rqmesh_{cat}_{i}.obj"
            if not os.path.exists(mfile):
                mm = deepcopy(ds.mesh_list_types[t_i][o_i][r_i])
                mm.scale(1.0 / 8.0, center=(0, 0, 0))
                o3d.io.write_triangle_mesh(mfile, mm)
            mesh_files.append(os.path.basename(mfile))
            it = ds[i]; pc = it["pc"].unsqueeze(0).to(DEV)
            noise = m.init_dist(N_GEN, DEV)                       # (M,4,4) scale-8 noise
            gen = m.sample(pc, torch.tensor([N_GEN], device=DEV), T=GEN_NFE,
                           sampler=SAMPLER, rot_schedule=ROT_SCHED, exp_rate=EXP_RATE,
                           init_noise=noise)[0]                    # (M,4,4) scale-8
            pairs.append({"pc": it["pc"].cpu(), "gen": gen.cpu(), "noise": noise.cpu()})
            Ts = gen.detach().cpu().numpy().astype(np.float64).copy()
            Ts[:, :3, 3] /= 8.0                                   # metric for Isaac
            all_grasps.append(Ts)
            if (i + 1) % 20 == 0: print(f"  ..{i+1}/{len(ds)}", flush=True)
    np.savez(f"{OUTDIR}/rq_grasps_{cat}.npz",
             grasps=np.stack(all_grasps), meshes=json.dumps(mesh_files))
    torch.save(pairs, f"{OUTDIR}/rq_pairs_{cat}.pt")
    print(f"[{cat}] saved rq_grasps/{cat} shape={np.stack(all_grasps).shape} + rq_pairs", flush=True)
print("REQFLOW_BUILD_DONE", flush=True)
