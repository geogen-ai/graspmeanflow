"""Numerical validation of the SE(3)-equivariance of the two-time velocity
field, and of the flow map it induces.

For random T' = (R', x') in SE(3) the point cloud and the grasp poses are
transformed, the pipeline's mean-centering is re-applied, and the output is
compared against R' times the untransformed output:

    (omega, v)(s, t, T'P, T'T)  ==  R' . (omega, v)(s, t, P, T)          (field)
    Phi(T'P, T'eps)             ==  T' . Phi(P, eps)                  (flow map)

The flow-map test runs the full guided sampler (Euler and exp-SO(3)) from the
correspondingly transformed prior sample, so it checks the property that
actually matters at inference: the generated grasp set rotates with the object.

Run:  CKPT=/path/to/checkpoint.pth python verify_equivariance.py
      (optional: CAT=Pencil  N_GRASP=16  N_T=8  N_PTS=512)

The checkpoint is any model trained by tests/formal_train.py. Both tests run in
float64; single precision is also reported for the field, where k-nearest-
neighbor ties in the encoder graph flip under the round-off of the centering
subtraction and inflate the translation error without affecting the
architecture.
"""
import os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CWD0 = os.getcwd()          # resolve CKPT against this, not the chdir target
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "EquiGraspFlow_MeanFlow"))
os.chdir(os.path.join(ROOT, "EquiGraspFlow_MeanFlow"))

import numpy as np
import torch, roma

from loaders.acronym import AcronymFullPointCloud
from models.vn_dgcnn import VNDGCNNEncoder
from models.vn_vector_fields import VNVectorFields
from models.equi_grasp_flow_meanflow import EquiGraspFlowMeanFlow, default_mf_args
from utils.distributions import SO3_uniform_R3_normal

torch.manual_seed(0)
np.random.seed(0)          # SciPy/NumPy augmentation in the loader
CKPT = os.environ["CKPT"]
if not os.path.isabs(CKPT):
    # accept a path relative to where the user invoked the script (the README
    # documents EquiGraspFlow_MeanFlow/ckpt/...), falling back to the package
    # working directory this script chdir'd into
    _cand = os.path.join(_CWD0, CKPT)
    CKPT = _cand if os.path.exists(_cand) else CKPT
CAT = os.environ.get("CAT", "Pencil")
K = int(os.environ.get("N_GRASP", "16"))
N_T = int(os.environ.get("N_T", "8"))
N_PTS = int(os.environ.get("N_PTS", "512"))
OUT = os.path.dirname(os.path.abspath(__file__))


def build(dtype):
    enc = VNDGCNNEncoder(num_neighbors=40, dims=[1, 21, 21, 42, 85, 170, 341],
                         use_bn=False)
    vf = VNVectorFields(dims=[347, 256, 256, 128, 128, 128, 2], use_bn=False,
                        use_adaln=False)
    mf = default_mf_args()
    m = EquiGraspFlowMeanFlow(0.2, 2.0, SO3_uniform_R3_normal, enc, vf, None, mf)
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"])
    if ck.get("ema") is not None:                     # evaluate the EMA weights
        sd = m.state_dict()
        sd.update({k: v for k, v in ck["ema"].items()})
        m.load_state_dict(sd)
    return m.to(dtype).eval()


ds = AcronymFullPointCloud(split="train", obj_types=[CAT], augmentation="SO3",
                           scale=8, num_rots=1)
d = ds[0]
g = d["Ts_grasp"][torch.randperm(d["Ts_grasp"].shape[0])[:K]]


def field_errors(dtype):
    m = build(dtype)
    pc = d["pc"][:, :N_PTS].to(dtype).unsqueeze(0)     # (1, 3, P)
    R, x = g[:, :3, :3].to(dtype), g[:, :3, 3].to(dtype)
    t = (0.1 + 0.9 * torch.rand(K)).to(dtype)
    s = (torch.rand(K) * t).to(dtype)

    @torch.no_grad()
    def field(pc_in, R_in, x_in):
        mu = pc_in.mean(dim=2, keepdim=True)           # pipeline mean-centering
        z = m.encoder(pc_in - mu).repeat_interleave(torch.tensor([K]), dim=0)
        v6 = m.vector_field(z, t, s, m._to_x_t(R_in, x_in - mu.squeeze(2)))
        return v6[:, :3], v6[:, 3:]

    w0, v0 = field(pc, R, x)
    den = max(w0.norm(dim=-1).mean().item(), v0.norm(dim=-1).mean().item())
    out = {}
    for mode in ("SE3", "rot_only", "trans_only"):
        errs = []
        for _ in range(N_T):
            Rp = roma.random_rotmat(1, dtype=dtype).squeeze(0)
            xp = 3.0 * torch.randn(3, dtype=dtype)
            Rm = torch.eye(3, dtype=dtype) if mode == "trans_only" else Rp
            xm = torch.zeros(3, dtype=dtype) if mode == "rot_only" else xp
            pc2 = (Rm @ pc.squeeze(0) + xm[:, None]).unsqueeze(0)
            w2, v2 = field(pc2, Rm @ R, x @ Rm.T + xm)
            errs.append(max((w2 - w0 @ Rm.T).norm(dim=-1).max().item(),
                            (v2 - v0 @ Rm.T).norm(dim=-1).max().item()) / den)
        out[mode] = np.array(errs)
    return out


def flowmap_errors():
    dtype = torch.float64
    m = build(dtype)
    pc = d["pc"][:, :N_PTS].to(dtype).unsqueeze(0)
    eps = SO3_uniform_R3_normal(K, torch.device("cpu")).to(dtype)
    nums = torch.tensor([K])

    def run(pc_in, noise, sampler, sched):
        mu = pc_in.mean(dim=2, keepdim=True)
        o = m.sample(pc_in - mu, nums, T=5, sampler=sampler, init_noise=noise,
                     rot_schedule=sched, exp_rate=10.0)[0]
        return o[:, :3, :3], o[:, :3, 3]

    out = {}
    for name, sampler, sched in (("euler", "euler", "linear"),
                                 ("exp", "ode", "exp")):
        R0, x0 = run(pc, eps, sampler, sched)
        den = max(R0.abs().max().item(), x0.abs().max().item())
        errs = []
        for _ in range(N_T):
            Rp = roma.random_rotmat(1, dtype=dtype).squeeze(0)
            xp = 3.0 * torch.randn(3, dtype=dtype)
            pc2 = (Rp @ pc.squeeze(0) + xp[:, None]).unsqueeze(0)
            e2 = eps.clone()
            e2[:, :3, :3] = Rp @ eps[:, :3, :3]
            e2[:, :3, 3] = eps[:, :3, 3] @ Rp.T        # prior transforms with T'
            R2, x2 = run(pc2, e2, sampler, sched)
            errs.append(max((R2 - Rp @ R0).abs().max().item(),
                            (x2 - x0 @ Rp.T).abs().max().item()) / den)
        out[name] = np.array(errs)
    return out


f64 = field_errors(torch.float64)
f32 = field_errors(torch.float32)
fm = flowmap_errors()
np.savez(f"{OUT}/equivariance_data.npz",
         **{f"field_{k}": v for k, v in f64.items()},
         **{f"field32_{k}": v for k, v in f32.items()},
         **{f"flowmap_{k}": v for k, v in fm.items()})

print(f"checkpoint={os.path.basename(CKPT)} category={CAT} "
      f"{K} poses x {N_T} transformations")
print("field, float64          "
      + "  ".join(f"{k}={v.max():.2e}" for k, v in f64.items()))
print("field, float32          "
      + "  ".join(f"{k}={v.max():.2e}" for k, v in f32.items()))
print("flow map (NFE 5, f64)   "
      + "  ".join(f"{k}={v.max():.2e}" for k, v in fm.items()))
print(f"saved {OUT}/equivariance_data.npz")
