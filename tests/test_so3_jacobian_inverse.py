"""Inverse SO(3) Jacobians: J^{-1} @ J = I across the full angle range.

Validates left_jacobian_inv_SO3 / right_jacobian_inv_SO3 against the forward
Jacobians directly (no reliance on the closed form being transcribed right):

  - J_l^{-1}(w) @ J_l(w) = I  and  J_l(w) @ J_l^{-1}(w) = I
  - the same for the right pair
  - mirror identities  J_l^{-1}(w) = J_r^{-1}(-w) = J_l^{-1}(w)^T
  - small-angle branch (theta ~ 0) is continuous with the closed form and still
    inverts to machine precision (this is the whole point of the Taylor series)
  - theta -> pi stays finite and correct (half-angle form is nonsingular there)

Run: python tests/test_so3_jacobian_inverse.py     (or: pytest -q)
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from se3meanflow.utilities.so3_geometry import (  # noqa: E402
    left_jacobian_SO3,
    right_jacobian_SO3,
    left_jacobian_inv_SO3,
    right_jacobian_inv_SO3,
)

torch.manual_seed(0)
DTYPE = torch.float64
TOL = 1e-10


def _omega_with_norms(norms):
    """Unit directions * prescribed norms -> (len(norms), 3) rotation vectors."""
    dirs = torch.randn(len(norms), 3, dtype=DTYPE)
    dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    return dirs * torch.tensor(norms, dtype=DTYPE)[:, None]


def _check_inverse(omega, jac, jac_inv, label):
    J = jac(omega)
    Jinv = jac_inv(omega)
    I = torch.eye(3, dtype=DTYPE).expand_as(J)
    left = (Jinv @ J - I).abs().max().item()
    right = (J @ Jinv - I).abs().max().item()
    assert left < TOL, f"{label}: Jinv@J != I (max |.|={left:.3e})"
    assert right < TOL, f"{label}: J@Jinv != I (max |.|={right:.3e})"
    return left, right


def test_left_inverse_all_angles():
    # spans the tiny-angle series, mid angles, and up to just under pi
    norms = [0.0, 1e-12, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0, 2.0, 3.0,
             3.14159, 3.141592]
    omega = _omega_with_norms(norms)
    l, r = _check_inverse(omega, left_jacobian_SO3, left_jacobian_inv_SO3, "left")
    print(f"[left ] max|Jinv@J - I|={l:.2e}  max|J@Jinv - I|={r:.2e}")


def test_right_inverse_all_angles():
    norms = [0.0, 1e-8, 1e-4, 0.1, 1.0, 2.0, 3.0, 3.141592]
    omega = _omega_with_norms(norms)
    l, r = _check_inverse(omega, right_jacobian_SO3, right_jacobian_inv_SO3, "right")
    print(f"[right] max|Jinv@J - I|={l:.2e}  max|J@Jinv - I|={r:.2e}")


def test_mirror_identities():
    # J_l is not symmetric, so J_l^{-1}(w)^T = J_l^{-1}(-w) = J_r^{-1}(w),
    # NOT J_l^{-1}(w).  Also J_l^{-1}(w) = J_r^{-1}(-w) holds by construction.
    omega = _omega_with_norms([1e-9, 1e-3, 0.3, 1.7, 3.1])
    a = left_jacobian_inv_SO3(omega)
    assert (a - right_jacobian_inv_SO3(-omega)).abs().max().item() < 1e-14, \
        "J_l^{-1}(w) != J_r^{-1}(-w)"
    assert (a.transpose(-1, -2) - left_jacobian_inv_SO3(-omega)).abs().max().item() < 1e-14, \
        "J_l^{-1}(w)^T != J_l^{-1}(-w)"
    assert (a.transpose(-1, -2) - right_jacobian_inv_SO3(omega)).abs().max().item() < 1e-14, \
        "J_l^{-1}(w)^T != J_r^{-1}(w)"
    print("[mirror] J_l^{-1}(w)==J_r^{-1}(-w),  J_l^{-1}(w)^T==J_l^{-1}(-w)==J_r^{-1}(w)  OK")


def test_series_matches_closedform_at_boundary():
    """Series branch (theta < eps=1e-5) must agree with the closed form
    evaluated just above the threshold — no discontinuity."""
    eps = 1e-5
    omega = _omega_with_norms([eps * 0.5, eps * 2.0])   # one each side of eps
    Jinv = left_jacobian_inv_SO3(omega, eps=eps)
    # invert to I regardless of which branch was taken
    J = left_jacobian_SO3(omega, eps=eps)
    err = (Jinv @ J - torch.eye(3, dtype=DTYPE)).abs().max().item()
    assert err < TOL, f"boundary discontinuity: {err:.3e}"
    print(f"[series] boundary max|Jinv@J - I|={err:.2e}")


def test_batched_shape_preserved():
    omega = torch.randn(4, 7, 3, dtype=DTYPE) * 0.8
    Jinv = left_jacobian_inv_SO3(omega)
    assert Jinv.shape == (4, 7, 3, 3)
    J = left_jacobian_SO3(omega)
    err = (Jinv @ J - torch.eye(3, dtype=DTYPE)).abs().max().item()
    assert err < TOL, f"batched inverse wrong: {err:.3e}"
    print(f"[batch ] (4,7,3)->{tuple(Jinv.shape)}  max|Jinv@J - I|={err:.2e}")


if __name__ == "__main__":
    test_left_inverse_all_angles()
    test_right_inverse_all_angles()
    test_mirror_identities()
    test_series_matches_closedform_at_boundary()
    test_batched_shape_preserved()
    print("\nAll inverse-Jacobian tests passed.")
