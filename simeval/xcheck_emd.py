"""Independent EMD cross-check: compute EMD directly from the exported grasp npzs
(the SAME grasps that produced the success numbers) for exp@5 vs euler@5, SO3.
If the exp-euler delta matches eval_full's (gemdX - gemd), the measurement is right.
"""
import os, sys, json
import numpy as np
import torch
REPO=os.environ.get("REPO_OURS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "EquiGraspFlow_MeanFlow"))
sys.path.insert(0, REPO); sys.path.insert(0, os.path.dirname(os.path.abspath(REPO))); os.chdir(REPO)
from loaders.acronym import AcronymFullPointCloud
from se3meanflow.utilities.so3_geometry import log_so3
from scipy.optimize import linear_sum_assignment
S=os.environ.get("SIMEVAL_DATA", os.path.join(os.path.dirname(os.path.abspath(REPO)), "simeval_data"))
def emd(gen, gt):
    Rg, pg = gen[:, :3, :3], gen[:, :3, 3]/8.0
    Rt, pt = gt[:, :3, :3], gt[:, :3, 3]/8.0
    M,N = Rg.shape[0], Rt.shape[0]
    rot = log_so3(torch.einsum('mji,njk->mnik',Rg,Rt).reshape(M*N,3,3)).reshape(M,N,3)
    dp = pg[:,None]-pt[None]
    c = (rot.pow(2).sum(-1)+dp.pow(2).sum(-1)).sqrt()
    ri,ci = linear_sum_assignment(c.numpy())
    return float(c[ri,ci].mean())
for cat in ["Mug","Bowl"]:
    ds = AcronymFullPointCloud(split="test", obj_types=[cat], augmentation="SO3", scale=8, num_rots=3)
    out={}
    for tag,f in [("exp5",f"{S}/so3fill_l2/grasps_fm_x5_{cat}.npz" if cat=="Mug" else f"{S}/so3fill_l3/grasps_fm_x5_{cat}.npz"),
                  ("eul5",f"{S}/so3fill_l2/grasps_fm_e5_{cat}.npz" if cat=="Mug" else f"{S}/so3fill_l3/grasps_fm_e5_{cat}.npz")]:
        d=np.load(f,allow_pickle=True); g=torch.tensor(d["grasps"],dtype=torch.float32)
        g[:,:,:3,3]*=8.0     # metric -> scale-8
        vals=[emd(g[i], ds[i]["Ts_grasp"]) for i in range(len(ds))]
        out[tag]=float(np.mean(vals))
    print(f"[{cat}] npz-EMD exp@5={out['exp5']:.4f} euler@5={out['eul5']:.4f} delta={out['exp5']-out['eul5']:+.4f}")
print("XCHECK_DONE")
