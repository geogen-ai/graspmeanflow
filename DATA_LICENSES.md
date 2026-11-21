# Licenses of code, data and checkpoints

The MIT license in `LICENSE` covers the **code** written for this project.
Third-party code, the dataset and the released checkpoints are covered below.

## Code

| Path | Origin | License |
|---|---|---|
| `se3meanflow/`, `scripts/`, `tests/`, `Theoretical_validation/`, `figures/`, `simeval/` | this project | MIT (`LICENSE`) |
| `EquiGraspFlow_MeanFlow/{loaders,models,utils,configs}/` | derived from the public EquiGraspFlow release [2] | MIT; the original copyright notice is kept in `EquiGraspFlow_MeanFlow/LICENSE` |
| `simeval/ig_success.py` | lift-test protocol ported from grasp_diffusion / SE(3)-DiffusionFields | MIT (Copyright (c) 2022 Julen Urain); notice reproduced in the file header |

The baseline comparisons in the paper additionally use the public releases of
SE(3)-DiffusionFields and BRIDGER. Those repositories, and the small
compatibility shims we run them behind, are **not** redistributed here: obtain
them from their authors under their own licenses. The code paths that call them
(`METHOD=se3dif` / `METHOD=bridger` in `simeval/export_grasps.py`) therefore
only run once those packages are installed.

## Data

Experiments use the Bowl, Laptop, Mug and Pencil categories of ACRONYM [1],
with the preprocessing and train/test splits of EquiGraspFlow [2]; obtain the
full data from those sources. `EquiGraspFlow_MeanFlow/dataset/` bundles only the
following for twelve objects:

| Content | Origin | Terms |
|---|---|---|
| `grasps/<Category>/*.h5` | ACRONYM [1], unmodified | CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/); non-commercial research use with attribution |
| `splits/<Category>/idxs_*.npy`, `SUBSET_MANIFEST.json` | train/test split of this subset | MIT (`LICENSE`) |

**Meshes and point clouds are not included.** ACRONYM references ShapeNetSem
geometry, whose terms of use (https://shapenet.org/terms) do not permit
redistribution. Anyone reusing the bundled annotations must honour the
non-commercial terms of [1].

## Checkpoints

`EquiGraspFlow_MeanFlow/ckpt/gmf_sg.pth` and `gmf_jvp.pth` are model weights
trained on the ACRONYM data above. Use them for non-commercial research,
consistent with the terms of [1].

[1] C. Eppner, A. Mousavian, D. Fox. ACRONYM: A Large-Scale Grasp Dataset Based
on Simulation. ICRA, 2021. (dataset released by NVIDIA under CC BY-NC 4.0;
object models from ShapeNetSem, subject to the ShapeNet terms of use)

[2] B. Lim, J. Kim, J. Kim, Y. Lee, F. C. Park. EquiGraspFlow: SE(3)-Equivariant
6-DoF Grasp Pose Generative Flows. CoRL, 2024. (code MIT-licensed)
