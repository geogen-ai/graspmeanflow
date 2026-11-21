import torch
from torch import Tensor
try:
    from torch import vmap
except ImportError:
    from functorch import vmap



from .so3_geometry import so3_exp


def f_igso3_small_my(omega: Tensor, sigma: Tensor,sigma_floor=1e-4) -> Tensor:
    """Approximate IGSO3 angular density helper."""
    # 1) floor sigma at sigma_floor
    sigma = sigma.clamp_min(sigma_floor)
    eps = (sigma / torch.sqrt(torch.tensor([2.0], device=omega.device, dtype=omega.dtype))) ** 2
    pi = torch.tensor([torch.pi], device=omega.device, dtype=omega.dtype)
    small_number = 1e-9
    small_num = small_number / 2
    small_dnm = (1 - torch.exp(-1.0 * pi**2 / eps) * (2 - 4 * (pi**2) / eps)) * small_number
    return (
        0.5 * torch.sqrt(pi) * (eps**-1.5) * torch.exp((eps - (omega**2 / eps)) / 4)
        / (torch.sin(omega / 2) + small_num)
        * (
            small_dnm
            + omega
            - (
                (omega - 2 * pi) * torch.exp(pi * (omega - pi) / eps)
                + (omega + 2 * pi) * torch.exp(-pi * (omega + pi) / eps)
            )
        )
    )


def angle_density_unif_my(omega: Tensor) -> Tensor:
    """Marginal density of rotation angle for uniform density on SO(3)."""
    return (1 - torch.cos(omega)) / torch.pi


def interp_my(x: Tensor, xp: Tensor, fp: Tensor) -> Tensor:
    """1D linear interpolation for monotonically increasing xp."""
    den = (xp[1:] - xp[:-1]).clamp_min(1e-12)
    m = (fp[1:] - fp[:-1]) / den        
    b = fp[:-1] - (m * xp[:-1])
    idx = torch.sum(torch.ge(x[:, None], xp[None, :]), dim=1) - 1
    idx = torch.clamp(idx, 0, len(m) - 1)
    return m[idx] * x + b[idx]


def _pdf_my(omega: Tensor, eps: Tensor) -> Tensor:
    return f_igso3_small_my(omega, eps) * angle_density_unif_my(omega)


def _sample_my(eps: Tensor, n: int) -> Tensor:
    """Sample n axis-angle vectors from IGSO3(I, eps)."""
    num_omegas = 1024
    omega_grid = torch.linspace(0, torch.pi, num_omegas + 1, device=eps.device, dtype=eps.dtype)[1:]
    
    pdf = _pdf_my(omega_grid, eps)
    pdf = torch.clamp(pdf, min=0.0)
    
    dx = omega_grid[1] - omega_grid[0]
    cdf = torch.cumsum(pdf, dim=-1) * dx
    cdf = cdf / cdf[-1].clamp_min(1e-12)


    rand_angle = torch.rand(n, device=eps.device, dtype=eps.dtype)
    omegas = interp_my(rand_angle, cdf, omega_grid)
    axes = torch.randn(n, 3, device=eps.device, dtype=eps.dtype)
    axis_angle = omegas[..., None] * axes / torch.linalg.norm(axes, dim=-1, keepdim=True).clamp_min(1e-8)
    return axis_angle


def batch_sample_my(mu: Tensor, eps: Tensor, n: int = 1) -> Tensor:
    """Sample around SO(3) centers mu with per-sample noise eps.

    Args:
        mu: (B, 3, 3)
        eps: (B,)
        n: number of samples per batch item

    Returns:
        n == 1: (B, 3, 3)
        n > 1 : (B, n, 3, 3)
    """
    aa_samples = vmap(_sample_my, in_dims=(0, None), randomness="different")(eps, n)

    if n == 1:
        aa = aa_samples[:, 0, :].to(device=mu.device, dtype=mu.dtype)
        R_out = mu @ so3_exp(aa)
        return project_to_so3_det1(R_out)

    aa = aa_samples.to(device=mu.device, dtype=mu.dtype).reshape(-1, 3)
    R_noise = so3_exp(aa).reshape(mu.shape[0], n, 3, 3)
    res= mu[:, None, :, :] @ R_noise 
    return project_to_so3_det1(res)



def project_to_so3_det1(R: Tensor) -> Tensor:
    """Project (...,3,3) matrices to SO(3) with det=+1 via SVD."""
    if R.shape[-2:] != (3, 3):
        raise ValueError(f"R must end with (3,3), got {tuple(R.shape)}")

    U, _, Vh = torch.linalg.svd(R)
    UVh = U @ Vh
    det_uv = torch.det(UVh)  # (...,)

    D = torch.eye(3, device=R.device, dtype=R.dtype).expand(*det_uv.shape, 3, 3).clone()
    D[..., 2, 2] = torch.where(det_uv < 0, -torch.ones_like(det_uv), torch.ones_like(det_uv))

    R_proj = U @ D @ Vh
    return R_proj
