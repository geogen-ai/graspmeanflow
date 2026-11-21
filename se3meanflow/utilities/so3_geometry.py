import numpy as np
from scipy.linalg import logm
import torch

from scipy.spatial.transform import Rotation

def sample_uniform_so3_like(like: torch.Tensor, ensure_det_pos: bool = False) -> torch.Tensor:
    """
    Sample Haar-uniform SO(3) matrices with the same leading shape/device/dtype as like.
    like shape must end with (3, 3), e.g. (B, N, 3, 3) or (B, 3, 3).
    """
    if like.ndim < 2 or like.shape[-2:] != (3, 3):
        raise ValueError(f"like must end with (3, 3), got {tuple(like.shape)}")

    lead_shape = like.shape[:-2]
    num = int(np.prod(lead_shape)) if len(lead_shape) > 0 else 1

    R = Rotation.random(num).as_matrix().astype(np.float32)   # (num, 3, 3), already det=+1 in theory
    out = torch.from_numpy(R).reshape(*lead_shape, 3, 3).to(device=like.device, dtype=like.dtype)

    # Optional safety guard for tiny numerical issues
    if ensure_det_pos:
        flat = out.reshape(-1, 3, 3)
        dets = torch.linalg.det(flat)
        bad = dets < 0
        if bad.any():
            flat[bad, :, 0] *= -1
        out = flat.reshape(*lead_shape, 3, 3)

    return out


def sample_orthogonal_matrices(N: int, seed: int | None = None) -> np.ndarray:
    """Generate N random 3x3 orthogonal matrices."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(N, 3, 3))

    # QR decomposition batched over the first dimension
    Q, R = np.linalg.qr(A)

    # Fix signs so each Q is a valid orthogonal draw (diagonal of R >= 0)
    d = np.sign(np.diagonal(R, axis1=-2, axis2=-1))
    d[d == 0] = 1.0
    Q = Q * d[:, None, :]

    return Q

def lie_algebra_dist(Omega1, Omega2):
    """Squared loss on so(3): -1/2 * tr((Omega1 - Omega2)^2)."""
    res = Omega1 - Omega2
    return -torch.diagonal(res @ res, dim1=-2, dim2=-1).sum(dim=-1) / 2


def so3_geodesic_distance(R: torch.Tensor, Q: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Geodesic distance on SO(3) between orthogonal matrices R and Q.

    Args:
        R: (..., 3, 3) orthogonal matrices.
        Q: (..., 3, 3) orthogonal matrices.
    Returns:
        (...,) geodesic distances in radians.
    """
    M = R.transpose(-1, -2) @ Q
    tr = M.diagonal(dim1=-2, dim2=-1).sum(-1)
    # theta = arccos((tr(M)-1)/2), clamp for numerical stability
    cos_theta = ((tr - 1.0) / 2.0).clamp(-1.0, 1.0) # d(R,Q)=arccos(Tr(R^TQ)-1/2)
    theta = torch.arccos(cos_theta)
    return theta





def _so3_log_orig(R, eps=1e-7):
    """
    Stable SO(3) matrix log.
    R: (..., 3, 3)
    return: (..., 3, 3) skew-symmetric Omega
    """
    tr = R.diagonal(dim1=-2, dim2=-1).sum(-1)
    cos_theta = ((tr - 1.0) * 0.5).clamp(-1.0 + eps, 1.0 - eps)
    theta = torch.acos(cos_theta)

    A = R - R.transpose(-1, -2)  # skew part (up to scale)
    Omega = torch.empty_like(R)

    small = theta.abs() < 1e-5
    near_pi = (torch.pi - theta).abs() < 1e-4
    general = ~(small | near_pi)

    if small.any():
        Omega[small] = 0.5 * A[small]  # small-angle approximation

    if near_pi.any():
        Rp = R[near_pi]
        th = theta[near_pi]
        axis = torch.sqrt(torch.clamp((Rp.diagonal(dim1=-2, dim2=-1) + 1.0) * 0.5, min=0.0))
        axis = torch.copysign(axis, torch.stack([Rp[..., 2, 1] - Rp[..., 1, 2], Rp[..., 0, 2] - Rp[..., 2, 0], Rp[..., 1, 0] - Rp[..., 0, 1]], dim=-1))
        axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(eps)
        omega = th[..., None] * axis
        wx, wy, wz = omega.unbind(-1)
        Om = torch.stack([torch.stack([0.0 * wx, -wz, wy], dim=-1), torch.stack([wz, 0.0 * wx, -wx], dim=-1), torch.stack([-wy, wx, 0.0 * wx], dim=-1)], dim=-2)
        Omega[near_pi] = Om

    if general.any():
        th = theta[general]
        scale = th / (2.0 * torch.sin(th))
        Omega[general] = scale[..., None, None] * A[general]

    return Omega


def _so3_log(R, eps=1e-7):
    """SO(3) matrix log via vectorized Shepperd's method (GPU-friendly, stable near θ=π).
    R: (..., 3, 3) → Omega: (..., 3, 3) skew-symmetric.
    """
    orig_shape = R.shape[:-2]
    M = R.reshape(-1, 3, 3)

    d0, d1, d2 = M[:,0,0], M[:,1,1], M[:,2,2]
    tr = d0 + d1 + d2

    q0 = torch.stack([1-tr+2*d0, M[:,1,0]+M[:,0,1], M[:,2,0]+M[:,0,2], M[:,2,1]-M[:,1,2]], -1)
    q1 = torch.stack([M[:,0,1]+M[:,1,0], 1-tr+2*d1, M[:,2,1]+M[:,1,2], M[:,0,2]-M[:,2,0]], -1)
    q2 = torch.stack([M[:,0,2]+M[:,2,0], M[:,1,2]+M[:,2,1], 1-tr+2*d2, M[:,1,0]-M[:,0,1]], -1)
    q3 = torch.stack([M[:,2,1]-M[:,1,2], M[:,0,2]-M[:,2,0], M[:,1,0]-M[:,0,1], 1+tr      ], -1)

    candidates = torch.stack([q0, q1, q2, q3], dim=1)          # (N, 4, 4)
    ch = torch.stack([d0, d1, d2, tr], dim=-1).argmax(dim=-1)  # (N,)
    q  = candidates[torch.arange(M.shape[0], device=M.device), ch]
    q  = q / torch.sqrt((q**2).sum(dim=-1, keepdim=True).clamp(min=1e-24))

    q = torch.where(q[..., 3:4] < 0, -q, q)
    angle  = 2.0 * torch.atan2(torch.sqrt((q[..., :3]**2).sum(dim=-1).clamp(min=1e-10)), q[..., 3])
    angle2 = angle * angle
    # Taylor threshold widened to 0.1 rad (~5.7°): reduces magnitude of false-branch
    # JVP (≈ 1/sin(ε)) leaking into torch.where when angle is small.
    # At θ=π, sin(θ/2).clamp(min=1e-6) = sin(π/2)=1, no explosion.
    scale  = torch.where(
        angle <= 0.1,
        2.0 + angle2/12.0 + 7.0*angle2*angle2/2880.0,
        angle / torch.sin(angle / 2.0).clamp(min=1e-6),
    )
    omega = scale[..., None] * q[..., :3]

    wx, wy, wz = omega.unbind(-1)
    z = torch.zeros_like(wx)
    Omega_flat = torch.stack([
        torch.stack([ z, -wz,  wy], -1),
        torch.stack([wz,   z, -wx], -1),
        torch.stack([-wy, wx,   z], -1),
    ], dim=-2)

    return Omega_flat.to(dtype=R.dtype).reshape(*orig_shape, 3, 3)

def so3_exp(omega: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """
    Stable Exp from so(3) to SO(3).
    omega: (...,3) rotation vector OR (...,3,3) skew matrix.
    Returns R in SO(3) with shape (...,3,3).
    """
    if omega.shape[-2:] == (3, 3):
        Omega = 0.5 * (omega - omega.transpose(-1, -2))
        w = torch.stack([Omega[..., 2, 1], Omega[..., 0, 2], Omega[..., 1, 0]], dim=-1)
    elif omega.shape[-1] == 3:
        w = omega
        wx, wy, wz = w.unbind(-1)
        Omega = torch.stack([torch.stack([0.0 * wx, -wz, wy], dim=-1), torch.stack([wz, 0.0 * wx, -wx], dim=-1), torch.stack([-wy, wx, 0.0 * wx], dim=-1)], dim=-2)
    else:
        raise ValueError(f"omega shape must end with (3,) or (3,3), got {tuple(omega.shape)}")

    theta2 = (w * w).sum(dim=-1, keepdim=True)                       # [..., 1]
    theta = torch.sqrt(torch.clamp(theta2, min=1e-12))               # [..., 1]
    Omega2 = Omega @ Omega

    # A = sinθ/θ, B = (1-cosθ)/θ^2  (Taylor series for small θ, exact for large θ)
    # torch.where keeps the full computation graph — no broken gradients from boolean indexing
    A_series = 1.0 - theta2 / 6.0 + theta2 * theta2 / 120.0
    B_series = 0.5 - theta2 / 24.0 + theta2 * theta2 / 720.0
    theta_safe = theta.clamp(min=eps)
    A = torch.where(theta < eps, A_series, torch.sin(theta) / theta_safe)
    B = torch.where(theta < eps, B_series, (1.0 - torch.cos(theta)) / theta_safe.pow(2))

    I = torch.eye(3, device=omega.device, dtype=omega.dtype).expand_as(Omega)
    return I + A[..., None] * Omega + B[..., None] * Omega2


def left_jacobian_SO3(omega: torch.Tensor, eps: float = 1e-5, eps2: float = 1e-8) -> torch.Tensor:
    """
    Left Jacobian J_l(omega) of SO(3) exponential map.

    Args:
        omega: (..., 3) rotation vectors.
        eps: threshold for small-angle series fallback.
        eps2: small value to avoid division by zero.
    Returns:
        (..., 3, 3) left Jacobian matrices.
    """
    if omega.shape[-1] != 3:
        raise ValueError(f"omega shape must end with (3,), got {tuple(omega.shape)}")

    Omega = hat_operator_mat(omega)
    Omega2 = Omega @ Omega

    theta2 = (omega * omega).sum(dim=-1, keepdim=True)  # (..., 1)
    small = theta2 < eps2
    theta2_safe = torch.where(small, theta2 + eps2, theta2)
    theta = torch.sqrt(torch.clamp(theta2_safe, min=0.0))    # (..., 1)
    small = theta < eps
    normal = ~small

    # J_l = I + a1 * Omega + a2 * Omega^2
    # a1 = (1 - cos(theta)) / theta^2
    # a2 = (theta - sin(theta)) / theta^3
    # series:
    # a1 = 1/2 - theta^2/24 + theta^4/720 + O(theta^6)
    # a2 = 1/6 - theta^2/120 + theta^4/5040 + O(theta^6)
    a1_series = 0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0
    a2_series = 1.0 / 6.0 - theta2 / 120.0 + (theta2 * theta2) / 5040.0

    a1 = torch.empty_like(theta)
    a2 = torch.empty_like(theta)
    a1[small], a2[small] = a1_series[small], a2_series[small]
    a1[normal] = (1.0 - torch.cos(theta[normal])) / (theta[normal]**2)
    a2[normal] = (theta[normal] - torch.sin(theta[normal])) / (theta[normal]**3)

    I = torch.eye(3, device=omega.device, dtype=omega.dtype).expand_as(Omega)
    return I + a1[..., None] * Omega + a2[..., None] * Omega2


def right_jacobian_SO3(omega: torch.Tensor, eps: float = 1e-5, eps2: float = 1e-8) -> torch.Tensor:
    """Right Jacobian J_r(omega) of the SO(3) exponential map.

    J_r = sum_k (-1)^k/(k+1)! [w]^k
        = I - (1-cos|w|)/|w|^2 [w] + (|w|-sin|w|)/|w|^3 [w]^2

    Only the [w] term differs in sign from J_l, hence the exact identities

        J_r(w) = J_l(-w) = J_l(w)^T

    which this delegates to (negating a float is exact, so the result is
    bit-identical to an explicit implementation and inherits the validated
    small-angle Taylor fallback of `left_jacobian_SO3`).

    WHICH SIDE OF exp EACH JACOBIAN BELONGS ON
    ------------------------------------------
    For D(a) = exp([a]) with a = a(t),

        d/dt D = D · [J_r(a) · da/dt]        (right / BODY  frame)
               = [J_l(a) · da/dt] · D        (left  / SPATIAL frame)

    So a MeanFlow loss whose trajectory tangent is written  Rdot = R·[w]
    (body) must use J_r here, and one written  Rdot = [w]·R  (spatial)
    must use J_l. Mixing the two is a silent bug: the two Jacobians agree
    whenever da/dt is parallel to a (since [a]a = 0), which is exactly the
    case at the optimum of a geodesic path — so the loss VALUE at the
    optimum is unaffected and only off-optimum values and gradients differ.

    Args:
        omega: (..., 3) rotation vectors.
        eps: threshold for small-angle series fallback.
        eps2: small value to avoid division by zero.
    Returns:
        (..., 3, 3) right Jacobian matrices.
    """
    return left_jacobian_SO3(-omega, eps=eps, eps2=eps2)


def left_jacobian_inv_SO3(omega: torch.Tensor, eps: float = 1e-5, eps2: float = 1e-8) -> torch.Tensor:
    """Inverse of the left Jacobian, J_l(omega)^{-1}, of the SO(3) exp map.

    Closed form (half-angle; nonsingular at theta = pi, unlike a 1/(1-cos)
    parameterisation):

        J_l^{-1}(w) = I - 1/2 [w] + c2 [w]^2,
        c2 = (1/theta^2) * (1 - (theta/2) cot(theta/2)),   theta = ||w||.

    cot is singular at 0, so c2 needs a small-angle series there:

        c2 = 1/12 + theta^2/720 + theta^4/30240 + O(theta^6).

    (From x*cot(x) = 1 - x^2/3 - x^4/45 - 2 x^6/945 - ... with x = theta/2.)

    Exact left-inverse of `left_jacobian_SO3`: J_l^{-1}(w) @ J_l(w) = I, checked
    by finite comparison in tests/test_so3_jacobian_inverse.py.  J_l is not
    symmetric, so the mirror identities are J_l^{-1}(w) = J_r^{-1}(-w) and
    J_l^{-1}(w)^T = J_l^{-1}(-w) = J_r^{-1}(w) (only [w]^2 is even in w).

    Args:
        omega: (..., 3) rotation vectors.
        eps: threshold for small-angle series fallback.
        eps2: small value to avoid division by zero in the norm.
    Returns:
        (..., 3, 3) inverse left Jacobian matrices.
    """
    if omega.shape[-1] != 3:
        raise ValueError(f"omega shape must end with (3,), got {tuple(omega.shape)}")

    Omega = hat_operator_mat(omega)
    Omega2 = Omega @ Omega

    theta2 = (omega * omega).sum(dim=-1, keepdim=True)       # (..., 1)
    small = theta2 < eps2
    theta2_safe = torch.where(small, theta2 + eps2, theta2)
    theta = torch.sqrt(torch.clamp(theta2_safe, min=0.0))    # (..., 1)
    small = theta < eps
    normal = ~small

    # c2 = (1 - (theta/2) cot(theta/2)) / theta^2
    # series (theta -> 0): 1/12 + theta^2/720 + theta^4/30240
    c2_series = 1.0 / 12.0 + theta2 / 720.0 + (theta2 * theta2) / 30240.0

    c2 = torch.empty_like(theta)
    c2[small] = c2_series[small]
    half = 0.5 * theta[normal]
    # (theta/2) cot(theta/2) = half * cos(half)/sin(half) = half / tan(half)
    c2[normal] = (1.0 - half / torch.tan(half)) / (theta[normal] ** 2)

    I = torch.eye(3, device=omega.device, dtype=omega.dtype).expand_as(Omega)
    return I - 0.5 * Omega + c2[..., None] * Omega2


def right_jacobian_inv_SO3(omega: torch.Tensor, eps: float = 1e-5, eps2: float = 1e-8) -> torch.Tensor:
    """Inverse right Jacobian J_r^{-1}(w) = J_l^{-1}(-w) = J_l^{-1}(w)^T.

    Same delegation trick as `right_jacobian_SO3`: negating a float is exact, so
    the result is bit-identical to an explicit implementation and inherits the
    validated small-angle fallback of `left_jacobian_inv_SO3`.
    """
    return left_jacobian_inv_SO3(-omega, eps=eps, eps2=eps2)


def so3_velocity_from_log(R0, R1, t=None):
    """
    R0, R1: (n,3,3)
    t: (n,), (n,1) or scalar 
    constant speed, so t is independent to the result. 
    return: (n,3,3) = log(R0^T R1)
    """
    R_rel = R0.transpose(-1, -2) @ R1
    return _so3_log(R_rel)

def so3_geodesic(R0, R1, t):
    """
    Geodesic interpolation on SO(3) with generic batch shapes.

    Args:
        R0, R1: (..., 3, 3) rotation matrices (same shape).
        t: scalar, shape (...), or shape (B,) that broadcasts to leading dims.
    Returns:
        Rt with same shape as R0/R1.
    """

    if R0.ndim == 2:
        R0 = R0.unsqueeze(0)
        R1 = R1.unsqueeze(0)
        squeeze_out = True
    else:
        squeeze_out = False

    if R0.shape != R1.shape:
        raise ValueError(f"R0 and R1 must have same shape, got {R0.shape} vs {R1.shape}")

    lead_shape = R0.shape[:-2]
    t = torch.as_tensor(t, device=R0.device, dtype=R0.dtype)
    if t.ndim == 0:
        t_full = t.expand(*lead_shape)
    elif tuple(t.shape) == tuple(lead_shape):
        t_full = t
    elif t.ndim == 1 and len(lead_shape) >= 1 and t.shape[0] == lead_shape[0]:
        view_shape = (lead_shape[0],) + (1,) * (len(lead_shape) - 1)
        t_full = t.reshape(view_shape).expand(*lead_shape)
    elif t.ndim == 1 and t.numel() == 1:
        t_full = t.reshape(()).expand(*lead_shape)
    else:
        raise ValueError(
            f"t shape {tuple(t.shape)} is not compatible with leading shape {tuple(lead_shape)}"
        )

    R_rel = R0.transpose(-1, -2) @ R1
    Omega = _so3_log(R_rel)
    Rt = R0 @ so3_exp(t_full[..., None, None] * Omega)
    return Rt[0] if squeeze_out else Rt


# Canonical basis of so(3): E1, E2, E3
_SO3_BASIS = torch.tensor(
    [
        [[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],   # x
        [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],   # y
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],   # z
    ]
)


def hat_operator(v: torch.Tensor) -> torch.Tensor:
    """
    v: (..., 3)
    return: (..., 3, 3)
    """
    if v.shape[-1] != 3:
        raise ValueError("Input vectors must have last dim = 3.")

    x, y, z = v.unbind(dim=-1)
    O = torch.zeros_like(x)

    return torch.stack(
        [
            torch.stack([O, -z,  y], dim=-1),
            torch.stack([z,  O, -x], dim=-1),
            torch.stack([-y, x,  O], dim=-1),
        ],
        dim=-2,
    )



def hat_operator_mat(v: torch.Tensor) -> torch.Tensor:
    """
    Matrix-form hat operator.
    v: (..., 3)
    return: (..., 3, 3)
    """
    # if v.shape[-1] != 3:
    #     raise ValueError("Input vectors must have last dim = 3.")

    basis = _SO3_BASIS.to(device=v.device, dtype=v.dtype)
    return torch.einsum("...i,ijk->...jk", v, basis)


def tangent_space_proj(R: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Project ambient matrix field V onto tangent space T_R SO(3).

    Args:
        R: (..., 3, 3) points on SO(3).
        V: (..., 3, 3) ambient vectors.
    Returns:
        (..., 3, 3) tangent vectors at R.
    """
    if R.shape[-2:] != (3, 3) or V.shape[-2:] != (3, 3):
        raise ValueError(
            f"R and V must have trailing shape (3, 3), got {R.shape} and {V.shape}."
        )
    if R.shape != V.shape:
        raise ValueError(f"R and V must have the same shape, got {R.shape} and {V.shape}.")

    RtV = R.transpose(-1, -2) @ V
    skew = 0.5 * (RtV - RtV.transpose(-1, -2))
    return R @ skew

def vee_operator_mat(
    H: torch.Tensor,
    *,
    check_skew: bool = False,
    tol: float = 1e-5,
    project: bool = False,
) -> torch.Tensor:
    """
    Inverse of hat operator (matrix inner-product version).
    If H = sum_i v_i E_i, then v_i = 0.5 * <H, E_i>_F.
    """
    if H.shape[-2:] != (3, 3):
        raise ValueError(f"Input matrices must have shape (..., 3, 3), got {H.shape}.")

    H_use = 0.5 * (H - H.transpose(-1, -2)) if project else H

    if check_skew:
        err = (H_use + H_use.transpose(-1, -2)).abs().amax(dim=(-2, -1))
        if torch.any(err > tol):
            max_err = float(err.max().detach().cpu())
            raise ValueError(f"Input is not skew-symmetric (max err={max_err:.3e}).")

    basis = _SO3_BASIS.to(device=H_use.device, dtype=H_use.dtype)
    return 0.5 * torch.einsum("...ij,kij->...k", H_use, basis)



#### other tools for testing and comparison, not used in main code ###

def my_hat_inv(
    h: torch.Tensor,
    *,
    check: bool = False,
    tol: float = 1e-5,
    project: bool = False,
) -> torch.Tensor:
    """
    h: (..., 3, 3)
    return: (..., 3)
    """
    if h.shape[-2:] != (3, 3):
        raise ValueError(f"Input must have shape (...,3,3), got {h.shape}")

    # Optional projection improves numerical stability when h is near-skew.
    if project:
        h_use = 0.5 * (h - h.transpose(-1, -2))
    else:
        h_use = h

    if check:
        # max skew-symmetry violation per matrix
        err = (h_use + h_use.transpose(-1, -2)).abs().amax(dim=(-2, -1))
        if torch.any(err > tol):
            raise ValueError("Input contains non-skew-symmetric matrices.")

    # vee operator
    return torch.stack(
        [h_use[..., 2, 1], h_use[..., 0, 2], h_use[..., 1, 0]],
        dim=-1,
    )
    

def rotation_to_r3_via_log_and_hat_inv(R: torch.Tensor) -> torch.Tensor:
    """
    R: (3,3) or (B,3,3) rotation matrix in SO(3)
    return: (3,) or (B,3) vector in R^3
    """
    single = (R.ndim == 2)
    if single:
        R = R.unsqueeze(0)  # -> (1,3,3)

    # SO(3) -> so(3) (matrix log, skew-symmetric)
    Omega = _so3_log(R)          # (B,3,3)

    # so(3) -> R^3 (inverse hat)
    v = hat_inv(Omega)      # (B,3)

    return v.squeeze(0) if single else v


#### test for correctness (not used in main code) ### 
def so3_riemannian_distance_logm(R: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Riemannian distance on SO(3) via matrix log.

    d(R, Q) = || log(R^T Q) ||_F / sqrt(2)

    Args:
        R, Q: shape (3, 3) or (N, 3, 3), rotation matrices in SO(3).
    Returns:
        scalar if input is (3,3), else shape (N,)
    """
    R = np.asarray(R)
    Q = np.asarray(Q)

    if R.shape[-2:] != (3, 3) or Q.shape[-2:] != (3, 3):
        raise ValueError('R and Q must end with shape (3, 3).')
    if R.shape != Q.shape:
        raise ValueError('R and Q must have the same shape.')

    single = (R.ndim == 2)
    if single:
        R = R[None, ...]
        Q = Q[None, ...]

    dists = []
    for Ri, Qi in zip(R, Q):
        M = Ri.T @ Qi
        L = logm(M)
        # SO(3) ideal case is real skew-symmetric; remove tiny imag parts from numerics
        L = np.real_if_close(L, tol=1000)
        d = np.linalg.norm(L, ord='fro') / np.sqrt(2.0)
        dists.append(float(np.real(d)))

    dists = np.asarray(dists)
    return dists[0] if single else dists


def vee_operator(
    H: torch.Tensor,
    *,
    check_skew: bool = False,
    tol: float = 1e-5,
    project: bool = False,
) -> torch.Tensor:
    """
    Inverse of hat operator (indexing version).

    Args:
        H: (..., 3, 3) matrix (ideally skew-symmetric).
        check_skew: whether to check skew-symmetry.
        tol: tolerance for skew-symmetry check.
        project: if True, project H to skew part before extraction.

    Returns:
        (..., 3) vector.
    """
    if H.shape[-2:] != (3, 3):
        raise ValueError(f"Input matrices must have shape (..., 3, 3), got {H.shape}.")

    H_use = 0.5 * (H - H.transpose(-1, -2)) if project else H

    if check_skew:
        err = (H_use + H_use.transpose(-1, -2)).abs().amax(dim=(-2, -1))
        if torch.any(err > tol):
            max_err = float(err.max().detach().cpu())
            raise ValueError(f"Input is not skew-symmetric (max err={max_err:.3e}).")

    return torch.stack(
        [H_use[..., 2, 1], H_use[..., 0, 2], H_use[..., 1, 0]],
        dim=-1,
    )


# ---------------------------------------------------------------------------
# alpha-Flow naming aliases (exp_so3 / log_so3)
#
# The vendored alpha-Flow loss/inference files import `exp_so3` / `log_so3` from
# this module. Robot's equivalents are `so3_exp` (vec OR skew -> matrix) and
# `_so3_log` (matrix -> SKEW matrix); wrap the latter with `vee_operator` so
# `log_so3` returns the (...,3) axis-angle vector the alpha-Flow code expects.
# ---------------------------------------------------------------------------
exp_so3 = so3_exp                       # (...,3) vec OR (...,3,3) skew -> (...,3,3)


def log_so3(R: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """SO(3) logarithm map: rotation matrix -> so(3) rotation vector (vee of log).

    Composes ``_so3_log`` (vectorized Shepperd's method: a small-angle Taylor
    branch for theta <~ 0.1 rad, plus quaternion-component selection that stays
    stable as theta -> pi) with ``vee_operator``. float32-safe.

    Args:
        R: (..., 3, 3) rotation matrices in SO(3).
        eps: numerical guard passed to ``_so3_log``.
    Returns:
        (..., 3) rotation vectors.
    """
    if R.shape[-2:] != (3, 3):
        raise ValueError(f"log_so3 expects (..., 3, 3) rotation matrices, got {tuple(R.shape)}")
    return vee_operator(_so3_log(R, eps=eps))
