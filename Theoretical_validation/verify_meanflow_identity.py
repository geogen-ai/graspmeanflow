"""Numerical validation of the SE(3) MeanFlow identity

    J(omega^{s->t}) d/dt omega^{s->t} = omega_t                        (Eq. 16)

on smooth, non-geodesic rotation trajectories, using the repo's released SO(3)
utilities. Self-contained: no dataset and no checkpoint required.

Construction (closed form, float64):
    R_t              = Exp([phi(t)]),  phi a random smooth curve
    omega_t          = J_l(phi) phi_dot                (exact spatial velocity)
    D(s,t)           = R_t R_s^T = Exp([phi(t)]) Exp(-[phi(s)])
    omega^{s->t}     = log(D(s,t))^vee
The total derivative d/dt omega^{s->t} along the trajectory (the state moves
with t) is obtained by automatic differentiation, so no finite differences are
involved. Two controls are reported: replacing the left Jacobian by the right
one, and dropping the Jacobian altogether (J = I); both must fail at O(1),
which is what makes the test discriminating rather than merely small.

Run:  python verify_meanflow_identity.py
"""
import os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from se3meanflow.utilities.so3_geometry import (
    log_so3, so3_exp, left_jacobian_SO3, right_jacobian_SO3)

torch.manual_seed(0)
np.random.seed(0)          # SciPy/NumPy augmentation in the loader
DT = torch.float64
B = int(os.environ.get("N_TRAJ", "256"))
OUT = os.path.dirname(os.path.abspath(__file__))

# random smooth curve phi(t) = a sin(f t + p) + b t, with exact derivative
a = 0.8 * torch.randn(B, 3, dtype=DT)
b = 0.5 * torch.randn(B, 3, dtype=DT)
f = 1.0 + 2.0 * torch.rand(B, 3, dtype=DT)
p = 2 * torch.pi * torch.rand(B, 3, dtype=DT)

def phi(tv):
    return a * torch.sin(f * tv[:, None] + p) + b * tv[:, None]

def phi_dot(tv):
    return a * f * torch.cos(f * tv[:, None] + p) + b

t = (0.15 + 0.85 * torch.rand(B, dtype=DT)).requires_grad_(True)
s = torch.rand(B, dtype=DT) * (t.detach() - 0.1)     # h = t - s >= 0.1

def omega_st(tv):
    D = so3_exp(phi(tv)) @ so3_exp(-phi(s))          # D(s,t) = R_t R_s^T
    return log_so3(D)

w_st = omega_st(t)
dw = torch.stack([torch.autograd.grad(w_st[:, i].sum(), t, retain_graph=True)[0]
                  for i in range(3)], dim=-1)        # exact total derivative
w_st, dw = w_st.detach(), dw.detach()
omega_t = torch.einsum("bij,bj->bi", left_jacobian_SO3(phi(t.detach())),
                       phi_dot(t.detach()))

den = omega_t.norm(dim=-1)
res_L = (torch.einsum("bij,bj->bi", left_jacobian_SO3(w_st), dw)
         - omega_t).norm(dim=-1) / den                # the identity
res_R = (torch.einsum("bij,bj->bi", right_jacobian_SO3(w_st), dw)
         - omega_t).norm(dim=-1) / den                # control: right Jacobian
res_I = (dw - omega_t).norm(dim=-1) / den             # control: J = I

np.savez(f"{OUT}/eq16_data.npz", res_L=res_L.numpy(), res_R=res_R.numpy(),
         res_I=res_I.numpy())
print(f"{B} random smooth trajectories, float64, autograd total derivative")
print(f"  left Jacobian (the identity) : max rel residual = {res_L.max():.3e}")
print(f"  right Jacobian (control)     : max rel residual = {res_R.max():.3e}")
print(f"  J = I, no Jacobian (control) : max rel residual = {res_I.max():.3e}")
print(f"saved {OUT}/eq16_data.npz")
