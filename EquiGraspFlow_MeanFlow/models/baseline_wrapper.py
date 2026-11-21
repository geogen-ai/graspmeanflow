"""Dummy wrappers to run the baseline (one-time) EquiGraspFlow field inside the
new two-time MeanFlow interface.

    new_field(z, t, s, x_t) ~ original_field(z, t, x_t)

Two wrappers, because the trainer and the sampler need different conventions:

* TrainTimeWrapper: forward(z, t, s, x_t) -> original_field(z, t, x_t), ignoring
  s. Use this to drop the baseline net into EquiGraspFlowMeanFlow for training
  (the loss/sampler handle the time interpolation).

* SamplerEquivWrapper: adapts the baseline net so the new average-velocity Euler
  sampler reproduces the baseline SE3_Euler trajectory. The baseline integrates
  noise(t=0)->data(t=1) with a SPATIAL-frame velocity; our sampler integrates in
  our convention (noise at our-t=1) and takes a SPATIAL (left-multiplied) step
  of -dt. The mapping is therefore t_world = 1 - t_our and a sign flip only:
  returning -w_spatial gives  exp(-dt*(-w_s)) Rt == exp(+h*w_s) Rt, which equals
  the baseline's  Rt exp(h * R^T w_s)  exactly. Do NOT convert to the body frame
  here: that was correct only while the sampler took a right-multiplied step.
"""
import torch


class TrainTimeWrapper(torch.nn.Module):
    """forward(z, t, s, x_t) = base_field(z, t, x_t)  (s ignored)."""

    def __init__(self, base_field):
        super().__init__()
        self.base_field = base_field

    def forward(self, z, t, s, x_t):
        return self.base_field(z, t, x_t)


class SamplerEquivWrapper(torch.nn.Module):
    """Make the baseline field drive the new Euler sampler == baseline SE3_Euler.

    base_field(z, t_world, x_t) -> (B, 6) SPATIAL [w_s, v] (EquiGraspFlow output).
    Returns (B, 6) [-w_s, -v] for EquiGraspFlowMeanFlow.sample(), whose rotation
    update is the spatial step exp(-dt [A]) R.
    """

    def __init__(self, base_field):
        super().__init__()
        self.base_field = base_field

    def forward(self, z, t, s, x_t):
        t_world = 1.0 - t.reshape(-1)              # our-t=1 (noise) -> world t=0
        V = self.base_field(z, t_world, x_t)       # (B,6) spatial [w_s, v]
        w_s, v = V[:, :3], V[:, 3:]
        # the sampler applies exp(-dt [A]) R, so the sign flip alone reproduces
        # exp(+h [w_s]) R == R exp(h R^T w_s), the baseline SE3_Euler update
        return torch.cat([-w_s, -v], dim=-1)
