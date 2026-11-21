import torch

from models.vn_layers import VNLinearLeakyReLU, VNLinear


class AdaLNGamma(torch.nn.Module):
    """Equivariant adaLN modulation for one VN block (per-channel scale only).

    Maps the two MeanFlow time scalars (t, h=t-s) -> a per-channel scale gamma
    of length `n_channels`, applied as  out[:, c, :] *= gamma[:, c].

    Why scale-only (no shift): VN features are (B, C, 3) vectors and the network
    is SO(3)-equivariant. A per-channel SCALAR scale keeps equivariance
    (gamma_c * v_c rotates with v_c), but an additive vector SHIFT (Kaiming He /
    protein adaLN's beta term) would break it unless added along an invariant
    direction. So this is the equivariance-preserving analogue of adaLN. The time
    scalars are SO(3)-invariant, so gamma is invariant and the modulation is
    equivariant. Last layer is zero-init so gamma == 1 at init (identity adaLN),
    leaving the baseline model unchanged at the start of training.
    """

    def __init__(self, n_channels, hidden=64):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(2, hidden),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden, n_channels),
        )
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)

    def forward(self, th):       # th: (B, 2) = (t, h)
        return 1.0 + self.net(th)   # (B, n_channels); identity at init


class VNVectorFields(torch.nn.Module):
    def __init__(self, dims, use_bn, use_adaln=False):
        super().__init__()

        # Setup lifting layer. dims[0] now budgets two lifted VN channels
        # (one for each MeanFlow time scalar t, s), so the raw vector-list
        # fed into the lifting layer has dims[0] - 2 channels.
        self.lifting_layer = VNLinear(dims[0] - 2, 1)

        # Setup VN-MLP
        layers = []

        for i in range(len(dims)-2):
            layers += [VNLinearLeakyReLU(dims[i], dims[i+1], dim=4, use_bn=use_bn)]

        layers += [VNLinear(dims[-2], dims[-1])]

        self.layers = torch.nn.Sequential(*layers)

        # Optional per-block adaLN modulation conditioned on (t, h). One gamma
        # generator per intermediate VNLinearLeakyReLU block (not the final
        # VNLinear output). Off by default -> identical to the baseline.
        self.use_adaln = use_adaln
        if use_adaln:
            self.adaln = torch.nn.ModuleList(
                [AdaLNGamma(dims[i+1]) for i in range(len(dims) - 2)]
            )

    def forward(self, z, t, s, x_t):
        # Condition on (t, h) with h = t - s, following He et al.'s MeanFlow
        # (the network sees the current time t and the interval length h, not
        # the raw start s). h = t - s is a differentiable function of (t, s),
        # so the MeanFlow JVP (tangent on t, s fixed) still flows correctly
        # (dh = 1). Stack into a (B', 2, 1) scalar-list; reshape tolerates
        # (B',) or (B', 1).
        t_col = t.reshape(-1, 1)
        h = t_col - s.reshape(-1, 1)
        th = torch.cat((t_col, h), dim=1)      # (B', 2) for adaLN
        ts = th.unsqueeze(2)                   # (B', 2, 1) for the time lift

        # Vector-list: encoder features + current pose rotation/translation
        v = torch.cat((z, x_t[:, :3].transpose(1, 2)), dim=1)

        # Lift each time scalar onto a shared equivariant direction extracted
        # from v, yielding two VN channels (t-lift, h-lift).
        trans = self.lifting_layer(v)   # (B', 1, 3)
        v_ts = ts @ trans               # (B', 2, 3)

        # Concatenate
        v = torch.cat((v, v_ts), dim=1)

        # Forward VN-MLP. With adaLN, modulate each intermediate block's output
        # by a (t, h)-conditioned per-channel scale (equivariant FiLM).
        if self.use_adaln:
            out = v
            for i, block in enumerate(self.layers[:-1]):
                out = block(out)
                out = out * self.adaln[i](th).unsqueeze(-1)   # (B,C,1) broadcast
            out = self.layers[-1](out).contiguous()
        else:
            out = self.layers(v).contiguous()

        # Convert two 3-dim vectors to one 6-dim vector
        out = out.view(-1, 6)

        return out
