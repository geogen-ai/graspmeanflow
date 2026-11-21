"""Anchored reflow buffer (v2): success-filtered (noise->gen) pairs PLUS GT-data
anchor entries (GT grasps paired with fresh random noise, exactly the pre-training
pairing since poc training used CASE=base). 50/50 object sampling preserves the
data distribution (EMD) while the filtered pairs bias toward successful grasps.

Env: OUTDIR (has reflow_buffer.pt)  OUT_BUFFER  GT_PER_OBJ=256
"""
import os, sys, torch

REPO = os.environ.get("REPO_OURS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "EquiGraspFlow_MeanFlow"))
sys.path.insert(0, REPO); sys.path.insert(0, os.path.dirname(os.path.abspath(REPO))); os.chdir(REPO)
from loaders.acronym import AcronymFullPointCloud
from utils.distributions import SO3_uniform_R3_normal

OUTDIR = os.environ["OUTDIR"]
OUT = os.environ["OUT_BUFFER"]
GPO = int(os.environ.get("GT_PER_OBJ", "256"))

buf = torch.load(f"{OUTDIR}/reflow_buffer.pt")          # filtered success pairs
n_pairs = len(buf)
for cat in ["Laptop", "Mug", "Bowl", "Pencil"]:
    ds = AcronymFullPointCloud(split="train", obj_types=[cat], augmentation="None",
                               scale=8, num_rots=1)
    for i in range(len(ds)):
        it = ds[i]
        gt = it["Ts_grasp"]
        idx = torch.randperm(gt.shape[0])[:GPO]
        g = gt[idx]                                     # (K,4,4) scale-8 GT grasps
        noise = SO3_uniform_R3_normal(g.shape[0], "cpu")   # (K,4,4)
        buf.append({"pc": it["pc"].cpu(), "x0_gen": g.cpu(), "x1": noise.cpu()})
    print(f"[{cat}] anchors added, buffer={len(buf)}", flush=True)

torch.save(buf, OUT)
print(f"BUFFER_V2_DONE {OUT}: {n_pairs} success-pair objs + {len(buf)-n_pairs} GT-anchor objs", flush=True)
