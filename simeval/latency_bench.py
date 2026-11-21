"""Per-grasp generation latency benchmark (wall-clock, single GPU).

One method per process (se3dif/bridger both ship a `se3dif` module -> path collision):
  LB_METHOD=ours|egf|se3dif|bridger  CKPT(ours/egf)  OUT=latency_<m>.json
Protocol: Mug test instance 0, LB_N grasps per call, 2 warmup + 5 timed reps,
cuda-synchronized. Reports ms per call (`ms_batch`) and ms per grasp for each
NFE config. The paper's latency table is the single-grasp setting, LB_N=1; the
per-grasp throughput figure quoted alongside it is LB_N=100.
"""
import os, sys, json, time
import numpy as np
import torch

REPO_OURS = os.environ.get("REPO_OURS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "EquiGraspFlow_MeanFlow"))
DEV = "cuda"
METHOD = os.environ["LB_METHOD"]
OUT = os.environ["OUT"]
N = int(os.environ.get("LB_N", "1"))    # paper table = 1 grasp; LB_N=100 = throughput

sys.path.insert(0, REPO_OURS)
sys.path.insert(0, os.path.dirname(os.path.abspath(REPO_OURS)))
os.chdir(REPO_OURS)
from loaders.acronym import AcronymFullPointCloud  # noqa: E402

ds = AcronymFullPointCloud(split="test", obj_types=["Mug"], augmentation="None", scale=8, num_rots=1)
pc = ds[0]["pc"].unsqueeze(0).to(DEV)

configs = {}   # label -> callable(n) -> grasps
if METHOD in ("ours", "egf"):
    from models.vn_dgcnn import VNDGCNNEncoder
    from models.equi_grasp_flow_meanflow import EquiGraspFlowMeanFlow, default_mf_args
    from utils.distributions import SO3_uniform_R3_normal
    enc = VNDGCNNEncoder(num_neighbors=40, dims=[1, 21, 21, 42, 85, 170, 341], use_bn=False)
    if METHOD == "egf":
        from models.vn_vector_fields_onetime import OneTimeVNVectorFields
        from models.baseline_wrapper import TrainTimeWrapper
        vf = TrainTimeWrapper(OneTimeVNVectorFields(dims=[346, 256, 256, 128, 128, 128, 2], use_bn=False))
    else:
        from models.vn_vector_fields import VNVectorFields
        vf = VNVectorFields(dims=[347, 256, 256, 128, 128, 128, 2], use_bn=False, use_adaln=False)
    mf = default_mf_args(); mf.spatial_rot = True; mf.spatial_sign = 1.0
    m = EquiGraspFlowMeanFlow(0.2, 2.0, SO3_uniform_R3_normal, enc, vf, None, mf).to(DEV)
    ck = torch.load(os.environ["CKPT"], map_location=DEV, weights_only=False)
    m.load_state_dict(ck["model"])
    if ck.get("ema") is not None:
        with torch.no_grad():
            for nm, p in m.named_parameters():
                if nm in ck["ema"]: p.copy_(ck["ema"][nm].to(DEV))
    m.eval()
    Ts = [1, 2, 5, 10, 20] if METHOD == "ours" else [1, 2, 5, 10, 20]
    for T in Ts:
        configs[f"T={T}"] = (lambda n, T=T: m.sample(pc, torch.tensor([n], device=DEV), T=T)[0])
elif METHOD == "se3dif":
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "theseus_shim"))
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "gd_ref"))
    from se3dif.models.loader import load_model as _load
    from se3dif.samplers.grasp_samplers import Grasp_AnnealedLD
    m = _load({"device": DEV, "pretrained_model": "grasp_dif_multi"})
    ctx = pc[0].T[None, ...].float()
    def run_sd(n, T, TF, K):
        with torch.enable_grad():
            m.set_latent(ctx, batch=n)
            gen = Grasp_AnnealedLD(m, batch=n, T=T, T_fit=TF, k_steps=K, device=DEV)
            return gen.sample(batch=n).detach()
    configs["T=5"] = lambda n: run_sd(n, 5, 0, 1)
    configs["T=20"] = lambda n: run_sd(n, 20, 0, 1)
    configs["native(240)"] = lambda n: run_sd(n, 70, 50, 2)
elif METHOD == "bridger":
    import scipy.spatial.transform as _sst
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "theseus_shim"))
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "bridger_grasp"))
    from se3dif.models.loader import load_model as _load
    from se3dif.samplers.grasp_si_samplers import Grasp_SI
    m = _load({"device": DEV, "pretrained_model": "pcl_heuristic"})
    P = pc[0].T.float()
    def run_br(n, T):
        rot = _sst.Rotation.random(n).as_matrix()
        Hi = np.eye(4)[None].repeat(n, 0); Hi[:, :3, :3] = rot
        pr = float(P.pow(2).sum(-1).sqrt().max().item())
        base = np.zeros((n, 3, 1)); base[:, 2, :] = pr + 0.5
        Hi[:, :3, 3:] -= np.matmul(rot, base)
        Hi = torch.as_tensor(Hi).float().to(DEV)
        with torch.enable_grad():
            m.set_latent(P[None, ...], batch=n)
            return Grasp_SI(m, batch=n, T=T, device=DEV).sample(Hi).detach()
    configs["T=5"] = lambda n: run_br(n, 5)
    configs["native(40)"] = lambda n: run_br(n, 40)

res = {}
for label, fn in configs.items():
    with torch.no_grad() if METHOD in ("ours", "egf") else torch.enable_grad():
        for _ in range(2): fn(N)                       # warmup
        torch.cuda.synchronize()
        ts = []
        for _ in range(5):
            t0 = time.perf_counter(); fn(N); torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
    res[label] = {"ms_batch": float(np.median(ts)), "ms_per_grasp": float(np.median(ts) / N)}
    print(f"[{METHOD}] {label}: {np.median(ts):.1f} ms /batch{N} = {np.median(ts)/N:.2f} ms/grasp", flush=True)
json.dump({"method": METHOD, "batch": N, "results": res}, open(OUT, "w"), indent=1)
print("LATENCY_DONE", flush=True)
