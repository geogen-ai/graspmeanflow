#!/bin/bash
# Quick check that the environment, the dataset path and the released
# checkpoints work together. Requires the EquiGraspFlow-preprocessed ACRONYM
# dataset under EquiGraspFlow_MeanFlow/dataset/ (see README, Section 2); no
# simulator involved.
#
#   bash scripts/smoke_test.sh
#
# It (1) loads the test split through the normal loader, (2) samples grasps from
# GMF-JVP at NFE 1 and NFE 5, and (3) reports EMD against the annotated grasps
# of the held-out objects (first 100 grasps per object, one rotation, one draw).
# The numbers are a sanity check and are NOT the paper's protocol, which
# averages over three rotations and three draws.
set -euo pipefail
cd "$(dirname "$0")/../EquiGraspFlow_MeanFlow"
export PYTHONPATH="$PWD/..:$PWD"

python - <<'PY'
import torch
from scipy.optimize import linear_sum_assignment
from loaders.acronym import AcronymFullPointCloud
from models.vn_dgcnn import VNDGCNNEncoder
from models.vn_vector_fields import VNVectorFields
from models.equi_grasp_flow_meanflow import EquiGraspFlowMeanFlow, default_mf_args
from utils.distributions import SO3_uniform_R3_normal
from se3meanflow.utilities.so3_geometry import log_so3

SCALE = 8.0
torch.manual_seed(0)
CATS = ["Bowl", "Laptop", "Mug", "Pencil"]
ds = AcronymFullPointCloud(split="test", obj_types=CATS, augmentation="SO3",
                           scale=SCALE, num_rots=1)
print(f"[data] {len(ds)} held-out instances "
      f"({len(CATS)} categories)")

enc = VNDGCNNEncoder(num_neighbors=40, dims=[1, 21, 21, 42, 85, 170, 341], use_bn=False)
vf = VNVectorFields(dims=[347, 256, 256, 128, 128, 128, 2], use_bn=False, use_adaln=False)
m = EquiGraspFlowMeanFlow(0.2, 2.0, SO3_uniform_R3_normal, enc, vf, None, default_mf_args())
ck = torch.load("ckpt/gmf_jvp.pth", map_location="cpu", weights_only=False)
m.load_state_dict(ck["model"])
if ck.get("ema"):
    sd = m.state_dict()
    sd.update(ck["ema"])
    m.load_state_dict(sd)
m.eval()
print(f"[ckpt] gmf_jvp.pth, step {ck['step']}")


def emd(gen, gt):
    Rg, pg = gen[:, :3, :3], gen[:, :3, 3] / SCALE
    Rt, pt = gt[:, :3, :3], gt[:, :3, 3] / SCALE
    M, N = Rg.shape[0], Rt.shape[0]
    rot = log_so3(torch.einsum("mji,njk->mnik", Rg, Rt).reshape(M * N, 3, 3)).reshape(M, N, 3)
    dp = pg[:, None] - pt[None]
    c = (rot.pow(2).sum(-1) + dp.pow(2).sum(-1)).sqrt()
    ri, ci = linear_sum_assignment(c.numpy())
    return c[ri, ci].mean().item()


for nfe in (1, 5):
    vals = []
    for i in range(len(ds)):
        d = ds[i]
        gt = d["Ts_grasp"][:100]
        with torch.no_grad():
            gen = m.sample(d["pc"].unsqueeze(0), torch.tensor([gt.shape[0]]),
                           T=nfe, sampler="euler")[0]
        vals.append(emd(gen, gt))
    print(f"[emd] NFE {nfe}: " + ", ".join(f"{v:.3f}" for v in vals)
          + f"  (mean {sum(vals)/len(vals):.3f})")
print("[ok] package runs end to end")
PY
