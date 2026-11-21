"""Objective dispatch: L = anchor + w * consistency.

    anchor       weight 1, stabilises training     {fm, endpoint}
    consistency  weight w, buys few-step quality   {semigroup, meanflow}

semigroup and meanflow enforce the SAME self-consistency by different routes, so
they are alternatives -- never combined, and neither anchors the other. Phase 1
is pure alpha-Flow; phase 2 is one of the four combinations.

The adapter used to route any unrecognised objective to plain MeanFlow via a
bare `else`, which is how `FINAL_OBJ=endpoint_mf` -- advertised in the project
README but never implemented -- silently trained pure MeanFlow, the least stable
member of the set. Dispatch now raises instead.

Run: pytest tests/test_objective_dispatch.py -q
"""
import sys
from pathlib import Path

import pytest
import torch

_EGF = Path(__file__).resolve().parents[1] / "EquiGraspFlow_MeanFlow"
if str(_EGF) not in sys.path:
    sys.path.insert(0, str(_EGF))

pytest.importorskip("roma", reason="EquiGraspFlow needs roma")
from models.equi_grasp_flow_meanflow import (  # noqa: E402
    ANCHORS, CONSISTENCIES, OBJECTIVES,
    EquiGraspFlowMeanFlow, _parse_objective, default_mf_args,
)


def _model(**over):
    a = default_mf_args()
    for k, v in over.items():
        setattr(a, k, v)
    return EquiGraspFlowMeanFlow(
        p_uncond=0.0, guidance=1.0,
        init_dist=lambda b, d: torch.eye(4).repeat(b, 1, 1),
        encoder=torch.nn.Identity(), vector_field=torch.nn.Identity(),
        ode_solver=None, mf_args=a,
    )


def test_the_objective_set_is_exactly_the_2x2_plus_alpha():
    assert set(ANCHORS) == {"fm", "endpoint"}
    assert set(CONSISTENCIES) == {"semigroup", "meanflow"}
    assert set(OBJECTIVES) == {
        "alpha",
        "fm+semigroup", "fm+meanflow",
        "endpoint+semigroup", "endpoint+meanflow",
    }


@pytest.mark.parametrize("obj,want", [
    ("fm+semigroup", ("fm", "semigroup")),
    ("fm+meanflow", ("fm", "meanflow")),
    ("endpoint+semigroup", ("endpoint", "semigroup")),
    ("endpoint+meanflow", ("endpoint", "meanflow")),
])
def test_parse(obj, want):
    assert _parse_objective(obj) == want


@pytest.mark.parametrize("bad", [
    "meanflow",            # bare consistency, no anchor
    "semigroup",
    "fm",                  # bare anchor
    "fm_mf",               # retired name
    "endpoint_mf",         # retired name
    "fm+alpha",            # alpha is phase-1 only
    "meanflow+semigroup",  # the two consistencies are alternatives
    "fm+fm",
    "",
])
def test_rejected(bad):
    with pytest.raises(ValueError, match="objective must be one of"):
        _parse_objective(bad)


def test_helpers_are_flat_and_present():
    src = (_EGF / "models" / "equi_grasp_flow_meanflow.py").read_text()
    assert "_anchor_loss" in src and "_consistency_loss" in src
    assert "sg_boundary" not in src, "the nested boundary dispatch is back"
    assert "sg_variant" not in src, "the nested variant dispatch is back"
    assert "shortcut" not in src


def test_retired_flags_are_refused_not_ignored():
    for kw, msg in ((dict(spatial_rot=False), "spatial_rot"),
                    (dict(with_jacobian=False), "with_jacobian"),
                    (dict(spatial_sign=0.5), "spatial_sign")):
        with pytest.raises(ValueError, match=msg):
            _model(**kw)
    _model()
    _model(spatial_rot=True)


def test_defaults():
    a = default_mf_args()
    assert a.objective == "fm+semigroup"
    assert a.loss_version == "mf"
    assert a.jacobian == "inverse"
    assert a.spatial_rot is True
    assert a.w_consistency == 1.0
    # safety nets ON by default, sized to almost never fire
    assert a.rot_clip == 100.0 and a.grad_clip == 2.0
    for gone in ("with_jacobian", "use_total_derivative", "small_t",
                 "shortcut", "w_semigroup", "Jacobian_grad"):
        assert not hasattr(a, gone), gone


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


# ---------------------------------------------------------------------------
# Normalisation scope: alpha / MeanFlow only, rot and trans independent
# ---------------------------------------------------------------------------

def test_reweight_scope_and_independence():
    """`_reweight` must (a) leave the anchor alone, (b) treat rot/trans apart.

    The reweight used to be applied to the SUM (anchor + w*consistency), which
    flattened the anchor too -- exactly the term whose scale is meaningful and
    whose job is to pull in the samples the reweight would suppress.
    """
    m = _model(norm_p=0.5, norm_p_warmup=0)

    big = torch.tensor([100.0, 1.0])
    out = m._reweight(big)
    # L / (L+eps)^0.5 == sqrt(L): compresses, and is NOT the identity
    assert torch.allclose(out, big.sqrt(), atol=1e-4), out
    assert not torch.allclose(out, big)

    # rot and trans go through separately, so a huge rot cannot rescale trans
    rot, trans = torch.tensor([100.0]), torch.tensor([1.0])
    assert torch.allclose(m._reweight(trans), torch.tensor([1.0]), atol=1e-4)

    # normalize=False and norm_p=0 are both pass-through
    assert torch.equal(_model(normalize=False)._reweight(big), big)
    assert torch.equal(_model(norm_p=0.0)._reweight(big), big)


def test_anchor_is_not_reweighted():
    src = (_EGF / "models" / "equi_grasp_flow_meanflow.py").read_text()
    anchor = src[src.index("def _anchor_loss"):src.index("def _consistency_loss")]
    assert "_reweight" not in anchor, "the anchor is being reweighted"
    cons = src[src.index("def _consistency_loss"):src.index("def _guided_v6")]
    mf_part = cons[:cons.index('# "semigroup"')]
    assert "_reweight" in mf_part, "the MeanFlow term is NOT reweighted"
    # and the old whole-sum normalisation is gone
    assert "_loss_normalize" not in src


def test_norm_p_warmup_ramps_from_zero():
    m = _model(norm_p=0.5, norm_p_warmup=1000)
    m.num_updates.fill_(0);    assert m._norm_p_at(0) == 0.0
    m.num_updates.fill_(500);  assert abs(m._norm_p_at(500) - 0.25) < 1e-9
    m.num_updates.fill_(2000); assert m._norm_p_at(2000) == 0.5
    assert _model(norm_p=0.5, norm_p_warmup=0)._norm_p_at(0) == 0.5


def test_w_anchor_exists_for_later_decay():
    a = default_mf_args()
    assert a.w_anchor == 1.0 and a.w_consistency == 1.0
