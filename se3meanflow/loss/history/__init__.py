"""Archived BODY-frame (protein) SE(3) losses.

The live losses in `se3meanflow/loss/` are all SPATIAL-frame (robotics):

    spatial_meanflow_se3_loss.py        SE3NMeanFlowLoss   (JVP, left Jacobian)
    spatial_alphaflow_se3_loss.py       SpatialSE3AlphaFlowFullTLoss
    spatial_semigroup_se3_loss_ours.py  SpatialSE3Semigroup{SmallT,}Loss

None of them imports from this package — the few shared helpers (`_bcast`,
`_vee`, `_b1`, `_rot_squared_dist`, `_fd_jvp`, `_jvp_dispatch`, `_normalize_ts`)
were inlined into the spatial modules on purpose, so this directory is dead
code as far as the loss package is concerned.

WHAT IS STILL HERE, AND WHY
---------------------------
  se3_n_loss.py             SE3NLoss. The direct predecessor of
                            SE3NMeanFlowLoss. Pairs the BODY trajectory tangent
                            (Rdot = R.Omega) with the LEFT Jacobian, which
                            belongs to the SPATIAL frame -- a real mismatch,
                            invisible at the optimum of a geodesic because
                            [a]a = 0 makes J_l a = J_r a when da/dt is parallel
                            to a. Kept unmodified so old checkpoints and
                            baselines stay reproducible.
  alphaflow_se3_loss.py     ProteinSE3AlphaFlow{,FullT}Loss.
  semigroup_se3_loss_ours.py  ProteinSE3Semigroup{SmallT,}Loss.
  se3_loss.py               The earliest version: rotation and translation in
                            SEPARATE losses, needing two JVPs. Long unused.
  se3_loss_general.py       General-purpose (non-protein) counterpart of
                            SE3NLoss. Only ever exercised by its own test.

Their remaining value is as the REFERENCE SIDE of the correctness tests: every
spatial port is validated by showing it agrees with its body counterpart under
the change of frame w_spatial = R_t . w_body. See
`tests/test_spatial_loss_frames.py` and `tests/test_spatial_meanflow_frames.py`.

STILL IMPORTED BY LIVE CODE (migrate when convenient)
-----------------------------------------------------
  EquiGraspFlow_MeanFlow/models/equi_grasp_flow_meanflow.py  -> all four
  se3meanflow/models/meanflow.py                             -> SE3NLoss

These were repointed at `history` rather than switched to the spatial losses,
to keep their numerics bit-identical. The adapter additionally carries its own
`mf_args.spatial_rot` patch, which converts the target to the spatial frame
around the unchanged body loss; switching it to the native spatial losses
should make that patch unnecessary.

NOTE ON SCALE: `se3_loss.py` and `se3_loss_general.py` use the un-scaled
`||Omega_pred - Omega_t||_F^2` rotation residual, which is 2x the Lie-algebra
form used by the live losses (since ||hat(w)||_F^2 = 2||w||^2). `se3_n_loss.py`
already carries the 0.5 and so matches. Do not compare numbers across the two
conventions without accounting for this.
"""
