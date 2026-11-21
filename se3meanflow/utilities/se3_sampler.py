import torch
import torch.nn as nn

from .IGSO3 import batch_sample_my
from .so3_geometry import _so3_log, so3_exp, so3_geodesic, so3_velocity_from_log
from .se3_optimal_transport import MeanFlowSO3OTPlanSampler, MeanFlowSE3NOTPlanSampler


class SO3MeanFlowSampler:
    def __init__(
        self,
        sigma: float = 0.0,
        g: float = 0.1,
        manifold=None,
        method: str = "exact_ot",
        reg=0.05,
        max_iter=1000,
    ):
        self.sigma = sigma
        self.manifold = manifold
        self.g = g
        self.OTsampler = MeanFlowSO3OTPlanSampler(method=method, reg=reg, max_iter=max_iter) if method in {"exact_ot", "sinkhorn"} else None
    

    def compute_epsilon_t(self, t: torch.Tensor) -> torch.Tensor:
        sigma_t = self.g * torch.sqrt(t * (1.0 - t) + 1e-4)
        return torch.clamp(sigma_t, min=0.01)

    def sample_Rt(self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor):
        return so3_geodesic(x0, x1, t)

    def sample_zRt_from_Rt(self, Rt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        eps_t = self.compute_epsilon_t(t).to(device=Rt.device, dtype=Rt.dtype)
        return batch_sample_my(Rt, eps_t, 1).detach()

    def sample_location_and_velocity(
        self,
        R0: torch.Tensor,
        R1: torch.Tensor,
        t: torch.Tensor | None = None,
        case: str = "base",
        obtain_zt: bool = False,
    ):
        B = R0.shape[0]
        if t is None:
            t = torch.rand(B, device=R0.device, dtype=R0.dtype)


        if case == "base":
            R0_new, R1_new = R0, R1
        elif case=='ot':
            R0_new, R1_new = self.OTsampler.sample(R0, R1)
        Rt = self.sample_Rt(R0_new, R1_new, t)
        zRt = self.sample_zRt_from_Rt(Rt, t) if obtain_zt else Rt
        vt_lie = so3_velocity_from_log(R0_new, R1_new)
        return t, zRt, vt_lie


class SE3BlockAdapter:
    """(B,n,...) <-> (B*n,...) adapter."""

    @staticmethod
    def flatten_blocks(*tensors):
        B, n = tensors[0].shape[:2]
        out = [x.reshape(B * n, *x.shape[2:]) for x in tensors]
        return (*out, (B, n))

    @staticmethod
    def expand_times(B: int, n: int, t: torch.Tensor):
        return t[:, None].expand(B, n).reshape(B * n)

    @staticmethod
    def unflatten(shape_bn: tuple[int, int], *tensors: torch.Tensor):
        B, n = shape_bn
        return tuple(x.reshape(B, n, *x.shape[1:]) for x in tensors)


class SE3MeanFlowSampler(SO3MeanFlowSampler):
    """SE(3) sampler: translation branch + SO(3) branch, with optional SE(3)-OT pairing."""

    def __init__(
        self,
        so3_sampler: SO3MeanFlowSampler | None = None,
        method: str = "exact_ot",
        reg: float = 0.05,
        max_iter: int = 1000,
    ):
        super().__init__()

        self.so3_sampler = (
            so3_sampler if so3_sampler is not None else SO3MeanFlowSampler() # no OT pairing for SO3 
        )
        self.method = method
        self.reg = float(reg)
        self.max_iter = int(max_iter)
        if method not in ['exact_ot','base','sinkhorn']:
            raise ValueError(f"Unknown method: {method}. Use 'base', 'exact_ot', or 'sinkhorn'.")

        self.se3_ot_sampler = (MeanFlowSE3NOTPlanSampler(method=self.method, reg=reg, max_iter=max_iter)
                if self.method in {"exact_ot", "sinkhorn"} else None)


    def sample_trans_and_velocity(self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor):
        if x0.shape != x1.shape:
            raise ValueError(f"x0 and x1 must have same shape, got {x0.shape} vs {x1.shape}")
        if x0.ndim != 3 or x0.shape[-1] != 3:
            raise ValueError(f"x0/x1 must be (B,n,3), got {tuple(x0.shape)}")

        xt = (1.0 - t)[:, None, None] * x0 + t[:, None, None] * x1
        vt = x1 - x0
        return xt, vt

    def sample_rotation_and_velocity(
        self,
        R0: torch.Tensor,
        R1: torch.Tensor,
        t: torch.Tensor,
        obtain_zt: bool = False, # add randomness to the interpolated rotation
    ):
        # R0f, R1f, shape_bn = SE3BlockAdapter.flatten_blocks(R0, R1)
        # tf = SE3BlockAdapter.expand_times(shape_bn[0], shape_bn[1], t)

        # _, zR_f, Omega_f = self.so3_sampler.sample_location_and_velocity(
        #     R0f, R1f, t=tf, case="base", obtain_zt=obtain_zt
        # ) # we do not redefine the pair at here. 

#        Rt, Omegat = SE3BlockAdapter.unflatten(shape_bn, zR_f, Omega_f)
        Omegat = _so3_log(R0.transpose(-1, -2) @ R1) # recompute velocity from the interpolated rotation, for debugging
        t_bcast = t.reshape(t.shape[0], *([1] * (Omegat.ndim - 1)))  # (B,1,1,1) broadcasts with (B,n,3,3)
        Rt = R0 @ so3_exp(t_bcast * Omegat)  # recompute Rt from the velocity, for debugging
        if obtain_zt:
            zRt=self.sample_zRt_from_Rt(Rt,t)
        else:
            zRt=Rt
        return t, zRt, Omegat

    def sample_location_and_velocity_by_se3_pair(
        self,
        R0: torch.Tensor,  # (B,n,3,3)
        R1: torch.Tensor,  # (B,n,3,3)
        x0: torch.Tensor,  # (B,n,3)
        x1: torch.Tensor,  # (B,n,3)
        t: torch.Tensor,   # (B,)
        obtain_zt: bool = False, #add randomness to the interpolated rotation 
        case= 'ot',
        w_rot=0.5,
        w_trans=0.5,
    ):
        
        if case=='ot':
            z0_new, z1_new, pi = self.se3_ot_sampler.sample(
                (x0, R0), (x1, R1), return_pi=True, w_rot=w_rot, w_trans=w_trans
            )
            x0_new, R0_new = z0_new
            x1_new, R1_new = z1_new
        elif case == "base":
            x0_new, R0_new = x0, R0
            x1_new, R1_new = x1, R1
            pi = None
        else:
            raise ValueError(f"Unknown case: {case}. Use 'ot' or 'base'.")

        _, Rt, Omegat = self.sample_rotation_and_velocity(
            R0_new, R1_new, t=t, obtain_zt=obtain_zt
        ) 
        
        xt, vt = self.sample_trans_and_velocity(x0_new, x1_new, t=t)

        return t, Rt, xt, Omegat, vt, pi
