"""Baseline (one-time) VNVectorFields, copied from EquiGraspFlow, for loading the
pretrained checkpoint into the new pipeline.

Identical architecture/param names to EquiGraspFlow/models/vn_vector_fields.py
(lifting_layer = VNLinear(dims[0]-1, 1); dims[0]=346), so the baseline
vector_field.* weights load with strict=True. forward is time-shape robust.
"""
import torch

from models.vn_layers import VNLinearLeakyReLU, VNLinear


class OneTimeVNVectorFields(torch.nn.Module):
    def __init__(self, dims, use_bn=False):
        super().__init__()
        self.lifting_layer = VNLinear(dims[0] - 1, 1)
        layers = []
        for i in range(len(dims) - 2):
            layers += [VNLinearLeakyReLU(dims[i], dims[i + 1], dim=4, use_bn=use_bn)]
        layers += [VNLinear(dims[-2], dims[-1])]
        self.layers = torch.nn.Sequential(*layers)

    def forward(self, z, t, x_t):
        s = t.reshape(-1, 1, 1)                       # (B,1,1); tolerant of (B,)/(B,1)
        v = torch.cat((z, x_t[:, :3].transpose(1, 2)), dim=1)
        trans = self.lifting_layer(v)                 # (B,1,3)
        v_s = s @ trans                               # (B,1,3)
        v = torch.cat((v, v_s), dim=1)
        out = self.layers(v).contiguous().view(-1, 6)
        return out
