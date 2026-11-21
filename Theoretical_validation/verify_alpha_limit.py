"""Numerical validation of the alpha -> 0 limit: the alpha-Flow objective
converges to the differential SE(3) MeanFlow loss, and equals the
flow-matching loss at alpha = 1.

The alpha-Flow rotation loss is evaluated with the released implementation
(se3meanflow/loss/spatial_alphaflow_se3_loss.py), whose target is formed by the
exact group composition of the ratio-alpha consistency step -- not by the
first-order expansion the proposition predicts, which is the quantity being
tested. Since the statement is an identity for any C^2 field, no training is
needed: the field is a random smooth (tanh-MLP) two-time head, which also
exercises the total-derivative cross terms. Interpolated SE(3) states come from
grasp poses and prior noise through the released sampler when the ACRONYM data
is available, and from random Haar poses otherwise (the limit does not depend on
the states).

Run:  python verify_alpha_limit.py            (optional: CAT=Pencil N_STATES=256)
"""
import os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "EquiGraspFlow_MeanFlow"))

import numpy as np
import torch
import torch.nn as nn

from se3meanflow.loss.spatial_meanflow_se3_loss import SE3NMeanFlowLoss
from se3meanflow.loss.spatial_alphaflow_se3_loss import SpatialSE3AlphaFlowFullTLoss
from se3meanflow.utilities.spatial_se3_sampler import SpatialSE3MeanFlowSampler

torch.manual_seed(0)
np.random.seed(0)          # SciPy/NumPy augmentation in the loader
DT = torch.float64
B = int(os.environ.get("N_STATES", "256"))
CAT = os.environ.get("CAT", "Pencil")
ALPHAS = np.linspace(0.01, 1.0, 60)
OUT = os.path.dirname(os.path.abspath(__file__))


class SmoothHead(nn.Module):
    """Random C-infinity two-time velocity field of (R, x, t, s)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(14, 64), nn.Tanh(),
                                 nn.Linear(64, 64), nn.Tanh(),
                                 nn.Linear(64, 6)).to(DT)

    def forward(self, Rt, xt, t, s):
        n = Rt.shape[0]
        f = torch.cat([Rt.reshape(n, 9), xt.reshape(n, 3),
                       t.reshape(n, 1), s.reshape(n, 1)], dim=-1)
        v6 = self.net(f)
        return v6[:, :3].unsqueeze(1), v6[:, 3:].unsqueeze(1)


head = SmoothHead().eval()
model_fn = lambda R, x, t, s: head(R.squeeze(1), x.squeeze(1), t, s)

# ---- data endpoints: grasp poses if available, random poses otherwise ----
try:
    os.chdir(os.path.join(ROOT, "EquiGraspFlow_MeanFlow"))
    from loaders.acronym import AcronymFullPointCloud
    ds = AcronymFullPointCloud(split="train", obj_types=[CAT], augmentation="SO3",
                               scale=8, num_rots=1)
    n_use = min(4, len(ds))          # use at most four objects
    poses = torch.cat([ds[i]["Ts_grasp"] for i in range(n_use)], 0).to(DT)
    poses = poses[torch.randperm(poses.shape[0])[:B]]
    R0, x0 = poses[:, :3, :3].unsqueeze(1), poses[:, :3, 3].unsqueeze(1)
    src = f"{CAT} grasp poses"
except Exception as e:                                # dataset not present
    import roma
    R0 = roma.random_rotmat(B, dtype=DT).unsqueeze(1)
    x0 = torch.randn(B, 1, 3, dtype=DT)
    src = f"random poses ({type(e).__name__})"

import roma
R1 = roma.random_rotmat(B, dtype=DT).unsqueeze(1)
x1 = torch.randn(B, 1, 3, dtype=DT)
t = 0.15 + 0.85 * torch.rand(B, dtype=DT)
s = torch.rand(B, dtype=DT) * (t - 0.1)               # h >= 0.1: exact branch

sampler = SpatialSE3MeanFlowSampler(method="exact_ot")
_, Rt, xt, Omegat, vt, _ = sampler.sample_location_and_velocity_by_se3_pair(
    R0, R1, x0, x1, t=t, case="base", obtain_zt=False)
omega_t = torch.stack((Omegat[..., 2, 1], Omegat[..., 0, 2],
                       Omegat[..., 1, 0]), dim=-1)    # vee

# ---- the two limits ----
with torch.no_grad():
    A, v = model_fn(Rt, xt, t, s)
    L_fm = ((A - omega_t).pow(2).sum(-1).sum(1).mean().item(),
            (v - vt).pow(2).sum(-1).sum(1).mean().item())

mfl = SE3NMeanFlowLoss(frame="spatial")
o = mfl(model_fn, Rt=Rt, xt=xt, t=t, s=s, Omegat=Omegat, v_target=vt,
        version="mf", jacobian="forward", verbose=True)
dbg = mfl.dbg
r = torch.linalg.solve(dbg["J_mat"], (dbg["w_pred"] - dbg["omega_t"]).unsqueeze(-1))
L_mf = r.squeeze(-1).pow(2).sum(-1).sum(1).mean().item()        # J^{-1}-weighted
L_mf_free = o["L_rot"].detach().mean().item()                   # J-free residual

# ---- alpha sweep with the released alpha-Flow loss ----
afl = SpatialSE3AlphaFlowFullTLoss()
laf = []
with torch.no_grad():
    for al in ALPHAS:
        out = afl(model_fn, Rt=Rt, xt=xt, t=t, s=s, Omegat=Omegat, v_target=vt,
                  alpha=torch.full((B,), float(al), dtype=DT),
                  return_avg_velocities=False)
        laf.append(out["L_rot"].mean().item())
laf = np.array(laf)
scaled = laf / ALPHAS                                 # the implementation carries 1/alpha
gap_mf = np.abs(scaled - L_mf)
gap_fm = np.abs(scaled - L_fm[0])
m = ALPHAS <= 0.12
order = np.polyfit(np.log(ALPHAS[m]), np.log(gap_mf[m]), 1)[0]

np.savez(f"{OUT}/alpha_limit_data.npz", alphas=ALPHAS, laf_rot=laf,
         L_mf=L_mf, L_mf_free=L_mf_free, L_fm=L_fm[0])
print(f"{B} states from {src}, float64")
print(f"  gap to the MeanFlow loss at alpha=0.01 : {gap_mf[0]:.3e}")
print(f"  fitted convergence order (alpha<=0.12) : {order:.3f}   (theory: 1)")
print(f"  gap to the flow-matching loss at alpha=1: {gap_fm[-1]:.3e}")
print(f"  offset of the Jacobian-free residual    : {abs(L_mf_free - L_mf):.3e}")
print(f"saved {OUT}/alpha_limit_data.npz")
