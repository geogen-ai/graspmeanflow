"""SO(3) minibatch OT samplers using local geometry distances."""

import math
from functools import partial
from typing import Optional

import numpy as np
import ot as pot
import torch

from .so3_geometry import so3_geodesic_distance, _so3_log


def so3_log_distance(R: torch.Tensor, Q: torch.Tensor, squared=True) -> torch.Tensor:
    """
    Geodesic distance on SO(3) via the matrix logarithm.

    d(R, Q) = || log(R^T Q) ||_F / sqrt(2)
            = || Omega ||_F / sqrt(2)
    where Omega = _so3_log(R^T Q) is the skew-symmetric log,
    and the Frobenius norm of a skew matrix encodes the rotation angle:
    ||Omega||_F = sqrt(2) * theta.

    Args:
        R: (..., 3, 3) rotation matrices
        Q: (..., 3, 3) rotation matrices
    Returns:
        (...,) distances in radians  (== so3_geodesic_distance)
    """
    R_rel = R.transpose(-1, -2) @ Q          # R^T Q
    Omega = _so3_log(R_rel)                   # (..., 3, 3) skew matrix
    # ||Omega||_F^2 = 2 * theta^2  =>  theta = ||Omega||_F / sqrt(2)
    frob2 = (Omega * Omega).sum(dim=(-2, -1))
    if squared:
        return frob2 / 2.0
    else:
        return torch.sqrt(frob2 / 2.0)
    

def _to_so3_blocks(X: torch.Tensor, n_blocks: int | None = None) -> torch.Tensor:
    """Normalize SO(3) inputs to shape (B, n, 3, 3)."""
    if X.ndim == 3 and X.shape[-2:] == (3, 3):
        return X.unsqueeze(1)

    if X.ndim == 4 and X.shape[-2:] == (3, 3):
        return X

    if X.ndim == 2:
        if n_blocks is None:
            if X.shape[1] % 9 != 0:
                raise ValueError(f"Cannot infer n_blocks from shape {tuple(X.shape)}")
            n_blocks = X.shape[1] // 9
        if X.shape[1] != 9 * n_blocks:
            raise ValueError(
                f"Expected last dim {9 * n_blocks} for n_blocks={n_blocks}, got {X.shape[1]}"
            )
        return X.reshape(X.shape[0], n_blocks, 3, 3)

    raise ValueError(f"Unsupported input shape: {tuple(X.shape)}")

def so3_pairwise_distance_matrix(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    n_blocks: int | None = None,
    squared: bool = True,
) -> torch.Tensor:
    """
    Pairwise distance matrix for SO(3) or (SO(3))^n.

    Args:
        A: (N,3,3), (N,n,3,3), or (N,n*9)
        B: (M,3,3), (M,n,3,3), or (M,n*9)
        n_blocks: needed only for flattened inputs when it cannot be inferred.
        squared: if True, return sum of squared block distances.
                 if False, return sum of block distances.
    Returns:
        (N, M) matrix.
    """
    A = _to_so3_blocks(A, n_blocks=n_blocks)
    B = _to_so3_blocks(B, n_blocks=n_blocks)

    if A.shape[1] != B.shape[1]:
        raise ValueError(f"Block count mismatch: {A.shape[1]} vs {B.shape[1]}")

    # if not A.is_floating_point():
    #     A = A.float()
    # if not B.is_floating_point():
    #     B = B.float()
    common_dtype = torch.promote_types(A.dtype, B.dtype)
    A = A.to(dtype=common_dtype)
    B = B.to(device=A.device, dtype=common_dtype)

    # Broadcast into all (N, M) pairs and reuse the single-distance primitive.
    A_pair = A[:, None, ...]  # (N,1,n,3,3)
    B_pair = B[None, :, ...]  # (1,M,n,3,3)
    block_dist_sq = so3_log_distance(A_pair, B_pair, squared=True)  # (N,M,n) — always θ²

    if squared:
        return block_dist_sq.sum(dim=-1)            # Σθᵢ²
    else:
        return torch.sqrt(block_dist_sq.sum(dim=-1))  # √(Σθᵢ²)


def _to_r3_vectors(X: torch.Tensor, n_blocks: int | None = None) -> torch.Tensor:
    """Normalize translation inputs to shape (B, n*3)."""
    if X.ndim == 3 and X.shape[-1] == 3:
        return X.reshape(X.shape[0], -1)

    if X.ndim == 2:
        if n_blocks is not None and X.shape[1] != 3 * n_blocks:
            raise ValueError(
                f"Expected last dim {3 * n_blocks} for n_blocks={n_blocks}, got {X.shape[1]}"
            )
        if X.shape[1] % 3 != 0:
            raise ValueError(f"Translation last dim must be multiple of 3, got {X.shape[1]}")
        return X

    raise ValueError(f"Unsupported translation shape: {tuple(X.shape)}")


def pairwise_se3_distance_matrix(
    A: tuple[torch.Tensor, torch.Tensor],
    B: tuple[torch.Tensor, torch.Tensor],
    *,
    n_blocks: int | None = None,
    w_rot: float = 0.5,
    w_trans: float = 0.5,
    squared: bool = True,
) -> torch.Tensor:
    """Pairwise distance matrix on (R^3)^n x (SO(3))^n.

    Args:
        A: tuple (tA, RA)
           tA supports (N,n,3) or (N,n*3)
           RA supports (N,3,3), (N,n,3,3), or (N,n*9)
        B: tuple (tB, RB) with same conventions.
        n_blocks: optional block count for flattened inputs.
    Returns:
        (N, M) matrix with:
            ||tA - tB||_2^2 + d_SO3(RA, RB)^2 (summed over n blocks).
    """
    if not isinstance(A, (tuple, list)) or len(A) != 2:
        raise ValueError("A must be a pair (translations, rotations).")
    if not isinstance(B, (tuple, list)) or len(B) != 2:
        raise ValueError("B must be a pair (translations, rotations).")

    tA, RA = A
    tB, RB = B

    tA = _to_r3_vectors(tA, n_blocks=n_blocks)
    tB = _to_r3_vectors(tB, n_blocks=n_blocks)
    if tA.shape[1] != tB.shape[1]:
        raise ValueError(f"Translation dim mismatch: {tA.shape[1]} vs {tB.shape[1]}")

    common_dtype = torch.promote_types(tA.dtype, tB.dtype)
    tA = tA.to(dtype=common_dtype)
    tB = tB.to(device=tA.device, dtype=common_dtype)

    # Squared Euclidean pairwise distance over flattened (n*3)-vectors.
    trans_dist2 = torch.cdist(tA, tB, p=2) ** 2
   

    # Squared SO(3) pairwise distance (sum over n blocks if present).
    rot_dist2 = so3_pairwise_distance_matrix(RA, RB, n_blocks=n_blocks, squared=True) # must be squared since it's a component of the squared SE(3) distance 

    total_dist2=w_rot * rot_dist2+w_trans*trans_dist2
    if squared: 
        return total_dist2
    else:
        return torch.sqrt(total_dist2)





class MeanFlowSO3OTPlanSampler:
    """SO3 OTPlanSampler implements sampling coordinates according to an OT plan
    (wrt squared geodesic cost) with different implementations of the plan calculation.
    """

    def __init__(
        self,
        method: str='exact_ot',
        reg: float = 0.05,
        reg_m: float = 1.0,
        normalize_cost=False,
        max_iter: int=1000, # for sinkhorn; exact OT will ignore this since it uses a large numItermax to ensure convergence 
        **kwargs,
    ):


        if method == "exact_ot":
            self.ot_fn = partial(pot.emd, numItermax=int(1e7)) # use a large numItermax to ensure convergence for exact OT; it will stop early if it converges 
        elif method == "sinkhorn":
            self.ot_fn = partial(pot.sinkhorn, reg=reg, numItermax=max_iter)
        elif method == "unbalanced":
            self.ot_fn = partial(
                pot.unbalanced.sinkhorn_knopp_unbalanced, reg=reg, reg_m=reg_m
            )
        elif method == "partial":
            self.ot_fn = partial(pot.partial.entropic_partial_wasserstein, reg=reg)
        else:
            raise ValueError(f"Unknown method: {method}")

        self.reg = reg
        self.reg_m = reg_m
        self.normalize_cost = normalize_cost
        self.kwargs = kwargs

    def compute_plan_and_loss(self, x0, x1):
        """Compute OT plan and transport cost once."""
        a, b = pot.unif(x0.shape[0]), pot.unif(x1.shape[0])
        M = so3_pairwise_distance_matrix(x0, x1, squared=True)

        if self.normalize_cost:
            M = M / M.max().clamp_min(1e-12)

        p = self.ot_fn(a, b, M.detach().cpu().numpy(), **self.kwargs)
        if not np.all(np.isfinite(p)):
            print("ERROR: p is not finite")
            print(p)
            print("Cost mean, max", M.mean(), M.max())
            print(x0, x1)

        p_t = torch.from_numpy(p).to(device=M.device, dtype=M.dtype)
        loss = (M * p_t).sum()
        return p, loss


    

    def sample_map(self, pi, batch_size, replace=False):
        p = pi.flatten()
        p = p / p.sum()
        choices = np.random.choice(
            pi.shape[0] * pi.shape[1],
            size=batch_size,
            p=p,
            replace=replace,
        )
        return np.divmod(choices, pi.shape[1])

    def sample(self, x0, x1, return_pi=False):
        pi, _ = self.compute_plan_and_loss(x0, x1)
        i, j = self.sample_map(pi, x0.shape[0])
        x0_new, x1_new = x0[i], x1[j]
        return (x0_new, x1_new, pi) if return_pi else (x0_new, x1_new)



def so3_wasserstein(
    x0: torch.Tensor,
    x1: torch.Tensor,
    method: Optional[str] = "exact_ot",
    reg: float = 0.05,
    squared: bool = False,
) -> float:
    """Compute Wasserstein distance on SO(3) using geodesic ground cost."""
    if squared not in (True, False):
        raise ValueError(f"squared must be True or False, got {squared}")

    method = (method or "exact_ot").lower()
    if method in {"exact", "ot"}:
        method = "exact_ot"

    if method in {"exact_ot"}:
        ot_fn = pot.emd
    elif method == "sinkhorn":
        ot_fn = partial(pot.sinkhorn, reg=reg)
    else:
        raise ValueError(f"Unknown method: {method}")

    a, b = pot.unif(x0.shape[0]), pot.unif(x1.shape[0])
    M = so3_pairwise_distance_matrix(x0, x1, squared=squared)


    pi = ot_fn(a, b, M.detach().cpu().numpy(), numItermax=int(1e7))
    cost=torch.sum(torch.from_numpy(pi).to(device=M.device, dtype=M.dtype) * M)
    return cost


class MeanFlowSE3NOTPlanSampler(MeanFlowSO3OTPlanSampler):
    """
    Reuse SO3 OT sampler logic; only replace cost with SE3 pairwise distance.
    """

    def get_plan(self, z0, z1, n_blocks=None,w_rot=0.5,w_trans=0.5):
        # z0 = (x0, R0), z1 = (x1, R1)
        x0, R0 = z0
        x1, R1 = z1

        a, b = pot.unif(R0.shape[0]), pot.unif(R1.shape[0])
        M = pairwise_se3_distance_matrix((x0, R0), (x1, R1), n_blocks=n_blocks, squared=True, w_rot=w_rot, w_trans=w_trans)

        if self.normalize_cost:
            M = M / M.max().clamp_min(1e-12)

        p = self.ot_fn(a, b, M.detach().cpu().numpy())
        if not np.all(np.isfinite(p)):
            raise ValueError("SE3 OT plan has non-finite values.")
        return p

    def sample(self, z0, z1, return_pi=False, n_blocks=None,w_rot=0.5,w_trans=0.5):
        x0, R0 = z0
        x1, R1 = z1

        pi = self.get_plan(z0, z1, n_blocks=n_blocks,w_rot=w_rot,w_trans=w_trans)
        i, j = self.sample_map(pi, R0.shape[0])

        z0_new = (x0[i], R0[i])
        z1_new = (x1[j], R1[j])
        return (z0_new, z1_new, pi) if return_pi else (z0_new, z1_new)



def se3_wasserstein(
    R0: torch.Tensor,  # (B,N,3,3) or flattened
    x0: torch.Tensor,  # (B,N,3) or (B,N*3)
    R1: torch.Tensor,
    x1: torch.Tensor,
    method: Optional[str] = "exact_ot",
    reg: float = 0.05,
    squared: bool = False,
    n_blocks: int | None = None,
    numItermax=1e5,
    return_plan=False,
    w_rot=0.5,
    w_trans=0.5,
) -> float:
    if squared not in (True, False):
        raise ValueError(f"squared must be True or False, got {squared}")

    if method == "exact_ot":
        ot_fn =  partial(pot.emd, numItermax=numItermax) 
    elif method == "sinkhorn":
        ot_fn = partial(pot.sinkhorn, reg=reg, numItermax=numItermax)
    else:
        raise ValueError(f"Unknown method: {method}")

    a, b = pot.unif(x0.shape[0]), pot.unif(x1.shape[0])

    # Uses your pairwise_se3_distance_matrix as requested
    M = pairwise_se3_distance_matrix((x0, R0), (x1, R1), n_blocks=n_blocks, squared=squared, w_rot=w_rot, w_trans=w_trans)
    pi = ot_fn(a, b, M.detach().cpu().numpy(), numItermax=int(1e7))
    cost=torch.sum(torch.from_numpy(pi).to(device=M.device, dtype=M.dtype) * M)

    if return_plan:
        return pi, cost
    else:
        return cost


# ============================================================================
# Quaternion-native OT (avoids q→R round-trip in cost matrix computation).
# Useful when the rest of the pipeline operates in quaternion space.
# ============================================================================

def quat_pairwise_distance_matrix(
    qA: torch.Tensor,            # (B, n, 4) or (B, 4)
    qB: torch.Tensor,            # same
    *,
    metric: str = "geodesic",    # 'geodesic' | 'chordal' | 'chordal2'
    squared: bool = True,
) -> torch.Tensor:
    """Pairwise distance on (S³)^n between two batches of quaternion sequences.

    Sign-aware (handles ±q double cover via |<q_i, q_j>|).

    Metrics (all summed over n blocks):
      - 'geodesic':  d(q_i, q_j) = 2·arccos(|<q_i, q_j>|)         ∈ [0, π]
      - 'chordal':   d(q_i, q_j) = 2 - 2|<q_i, q_j>|              fast, ∝ 1-cos(θ)
      - 'chordal2':  d(q_i, q_j) = ‖q_i ∓ q_j‖² = 2 - 2|<q_i, q_j>|  (same as chordal)

    Returns: (B_A, B_B) distance matrix.
    """
    # Flatten n dim into a 4n-vec for batch dot product.
    if qA.ndim == 2:
        qA = qA.unsqueeze(1)
    if qB.ndim == 2:
        qB = qB.unsqueeze(1)
    assert qA.shape[1] == qB.shape[1], f"residue mismatch: {qA.shape[1]} vs {qB.shape[1]}"

    # Pairwise dot product per residue, then sign-fold.
    # shape (B_A, B_B, n)
    dots = torch.einsum("ank,bnk->abn", qA, qB)
    dots_abs = dots.abs().clamp(min=0, max=1.0)              # |<q_i, q_j>| ∈ [0, 1]

    if metric == "geodesic":
        per_res = (2.0 * torch.acos(dots_abs.clamp(max=1 - 1e-7))) ** 2 if squared \
                  else 2.0 * torch.acos(dots_abs.clamp(max=1 - 1e-7))
    elif metric in ("chordal", "chordal2"):
        per_res = 2.0 - 2.0 * dots_abs                       # ∈ [0, 2]
        if squared:
            pass    # already linear in (1-cos), monotone proxy for θ²
        else:
            per_res = per_res.sqrt()
    else:
        raise ValueError(f"Unknown metric {metric}")

    return per_res.sum(dim=-1)                                # sum over n


def quat_se3_pairwise_distance_matrix(
    A: tuple[torch.Tensor, torch.Tensor],    # (qA, tA)
    B: tuple[torch.Tensor, torch.Tensor],    # (qB, tB)
    *,
    w_rot: float = 0.5,
    w_trans: float = 0.5,
    metric: str = "geodesic",
    squared: bool = True,
) -> torch.Tensor:
    """Pairwise SE(3) cost using quaternion-native rotation distance + Euclidean trans.

    A, B = (q, x) tuples:
        q : (N, n, 4) unit quaternions
        x : (N, n, 3) translations

    Returns (N_A, N_B) cost matrix:
        w_rot · d_quat²(qA, qB) + w_trans · ‖xA - xB‖²
    """
    qA, tA = A
    qB, tB = B

    rot_d = quat_pairwise_distance_matrix(qA, qB, metric=metric, squared=squared)
    # Translation: flatten n,3 → n*3 then squared Euclidean.
    if tA.ndim > 2:
        tA_flat = tA.reshape(tA.shape[0], -1)
        tB_flat = tB.reshape(tB.shape[0], -1)
    else:
        tA_flat, tB_flat = tA, tB
    trans_d2 = torch.cdist(tA_flat, tB_flat, p=2) ** 2

    return w_rot * rot_d + w_trans * trans_d2


def quat_se3_wasserstein(
    qA: torch.Tensor,    # (B, n, 4) unit quaternions, batch A
    xA: torch.Tensor,    # (B, n, 3) translations, batch A
    qB: torch.Tensor,    # (B, n, 4) unit quaternions, batch B
    xB: torch.Tensor,    # (B, n, 3) translations, batch B
    method: str = "exact_ot",
    reg: float = 0.05,
    metric: str = "chordal",
    squared: bool = True,
    numItermax: int = int(1e7),
    return_plan: bool = False,
    w_rot: float = 0.5,
    w_trans: float = 0.5,
) -> "float | tuple":
    """SE(3) Wasserstein distance using quaternion-native rotation cost.

    Mirrors `se3_wasserstein` but operates directly on (q, x) pairs without
    going through rotmat — avoids the q → R round-trip in cost matrix
    computation. Cost: w_rot · d_quat²(qA, qB) + w_trans · ‖xA − xB‖².
    """
    if method == "exact_ot":
        ot_fn = partial(pot.emd, numItermax=numItermax)
    elif method == "sinkhorn":
        ot_fn = partial(pot.sinkhorn, reg=reg, numItermax=numItermax)
    else:
        raise ValueError(f"Unknown method: {method}")

    a, b = pot.unif(qA.shape[0]), pot.unif(qB.shape[0])
    M = quat_se3_pairwise_distance_matrix(
        (qA, xA), (qB, xB),
        w_rot=w_rot, w_trans=w_trans, metric=metric, squared=squared,
    )
    pi = ot_fn(a, b, M.detach().cpu().numpy())
    cost = torch.sum(torch.from_numpy(pi).to(device=M.device, dtype=M.dtype) * M)
    return (pi, cost) if return_plan else cost


class MeanFlowQuatSE3OTPlanSampler(MeanFlowSO3OTPlanSampler):
    """SE(3) minibatch OT operating directly in quaternion space.

    Replaces parent's get_plan to use quat-native pairwise distance,
    avoiding the q → R → cost → q round-trip.
    """

    def __init__(
        self,
        method: str = "exact_ot",
        reg: float = 0.05,
        max_iter: int = 1000,
        normalize_cost: bool = False,
        warn_threshold: int = -1,
        cost_metric: str = "chordal",       # default: chordal (no arccos, monotone proxy for θ²)
    ):
        super().__init__(method=method, reg=reg, max_iter=max_iter,
                         normalize_cost=normalize_cost, warn_threshold=warn_threshold)
        self.cost_metric = cost_metric

    def get_plan(self, z0, z1, n_blocks=None, w_rot=0.5, w_trans=0.5):
        # z0 = (q0, x0), z1 = (q1, x1)
        q0, x0 = z0
        q1, x1 = z1

        a, b = pot.unif(q0.shape[0]), pot.unif(q1.shape[0])
        M = quat_se3_pairwise_distance_matrix(
            (q0, x0), (q1, x1),
            w_rot=w_rot, w_trans=w_trans,
            metric=self.cost_metric, squared=True,
        )

        if self.normalize_cost:
            M = M / M.max().clamp_min(1e-12)

        p = self.ot_fn(a, b, M.detach().cpu().numpy())
        if not np.all(np.isfinite(p)):
            raise ValueError("Quat-SE3 OT plan has non-finite values.")
        return p

    def sample(self, z0, z1, return_pi=False, n_blocks=None, w_rot=0.5, w_trans=0.5):
        q0, x0 = z0
        q1, x1 = z1

        pi = self.get_plan(z0, z1, n_blocks=n_blocks, w_rot=w_rot, w_trans=w_trans)
        i, j = self.sample_map(pi, q0.shape[0])

        z0_new = (q0[i], x0[i])
        z1_new = (q1[j], x1[j])
        return (z0_new, z1_new, pi) if return_pi else (z0_new, z1_new)
