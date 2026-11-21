from types import SimpleNamespace

import torch
from omegaconf import OmegaConf

from utils.distributions import get_dist
from models.vn_dgcnn import VNDGCNNEncoder
from models.vn_vector_fields import VNVectorFields
from utils.ode_solvers import get_ode_solver
from models.equi_grasp_flow import EquiGraspFlow
from models.equi_grasp_flow_meanflow import EquiGraspFlowMeanFlow


def get_model(cfg_model):
    name = cfg_model.pop('name')
    checkpoint = cfg_model.get('checkpoint', None)

    if name == 'equigraspflow':
        model = _get_equigraspflow(cfg_model)
    elif name == 'equigraspflow_meanflow':
        model = _get_equigraspflow_meanflow(cfg_model)
    else:
        raise NotImplementedError(f"Model {name} is not implemented.")
    
    if checkpoint is not None:
        checkpoint = torch.load(checkpoint, map_location='cpu')

        if 'model_state' in checkpoint:
            model.load_state_dict(checkpoint['model_state'])

    return model


def _get_equigraspflow(cfg):
    p_uncond = cfg.pop('p_uncond')
    guidance = cfg.pop('guidance')

    init_dist = get_dist(cfg.pop('init_dist'))
    encoder = get_net(cfg.pop('encoder'))
    vector_field = get_net(cfg.pop('vector_field'))
    ode_solver = get_ode_solver(cfg.pop('ode_solver'))

    model = EquiGraspFlow(p_uncond, guidance, init_dist, encoder, vector_field, ode_solver)

    return model


def _get_equigraspflow_meanflow(cfg):
    p_uncond = cfg.pop('p_uncond')
    guidance = cfg.pop('guidance')

    init_dist = get_dist(cfg.pop('init_dist'))
    encoder = get_net(cfg.pop('encoder'))
    vector_field = get_net(cfg.pop('vector_field'))
    ode_solver = get_ode_solver(cfg.pop('ode_solver'))

    mf_args = cfg.pop('mf_args', None)
    if mf_args is not None:
        mf_args = SimpleNamespace(**OmegaConf.to_container(mf_args, resolve=True))

    model = EquiGraspFlowMeanFlow(
        p_uncond, guidance, init_dist, encoder, vector_field, ode_solver,
        mf_args=mf_args,
    )

    return model


def get_net(cfg_net):
    name = cfg_net.pop('name')

    if name == 'vn_dgcnn_enc':
        net = _get_vn_dgcnn_enc(cfg_net)
    elif name == 'vn_vf':
        net = _get_vn_vf(cfg_net)
    else:
        raise NotImplementedError(f"Network {name} is not implemented.")
    
    return net


def _get_vn_dgcnn_enc(cfg):
    net = VNDGCNNEncoder(**cfg)

    return net


def _get_vn_vf(cfg):
    net = VNVectorFields(**cfg)

    return net
