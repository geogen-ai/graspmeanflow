# GraspMeanFlow: SE(3)-Equivariant MeanFlow for Few-Step 6-DoF Grasp Generation

[[arXiv]](https://arxiv.org/abs/2608.03295)

Official code for GraspMeanFlow: the environment specification, training of
both reported configurations, evaluation (EMD / simulated success / latency),
post-training, the figures, and the numerical validation of the theoretical
claims. The trained checkpoints of both configurations are included; the
dataset is not redistributed (see Section 2).

The paper reports two instantiations of the same framework, sharing the network,
the data, the schedule and the training budget, and differing only in the
consistency term used for the interval field (and in the coupling that term is
trained with):

| Configuration | Consistency term | Coupling | Script |
|---|---|---|---|
| **GMF-SG** | semigroup | independent | `scripts/train_gmf_sg.sh` |
| **GMF-JVP** | differential MeanFlow identity (JVP, inverse-Jacobian target) | per-object optimal transport | `scripts/train_gmf_jvp.sh` |

## Layout

```
se3meanflow/                     SE(3) MeanFlow library
  loss/spatial_*.py              world-frame (spatial) losses used by the paper:
                                 MeanFlow (JVP), alpha-Flow, semigroup
  loss/history/*.py              earlier body-frame versions, kept as the control
                                 arm of the frame tests in tests/
  utilities/spatial_*.py         spatial SO(3)/SE(3) geometry and interpolation
                                 sampler (left Jacobian, spatial composition)
  utilities/                     SO(3) geometry, IGSO(3), SE(3)-OT pairing
  inference/                     endpoint-style samplers (linear / exponential
                                 SO(3) rotation schedule)
  models/time_sampler.py         two-timestep (s, t) samplers
EquiGraspFlow_MeanFlow/          grasp model on the EquiGraspFlow backbone
  models/                        VN-DGCNN encoder, two-time VN vector field,
                                 MeanFlow adapter (objective dispatch, samplers)
  loaders/                       ACRONYM full point-cloud dataset loader
  tests/formal_train.py          training entry point (also ReFlow post-training)
  tests/eval_full.py             EMD evaluation (Hungarian, SO(3)-rotated)
tests/                           unit tests pinning the four frame-dependent
                                 sites, with body-frame control arms
simeval/                         simulation-based evaluation
  export_grasps.py               export generated grasps + metric meshes
  ig_success.py                  Isaac Gym lift test (per-grasp masks optional)
  latency_bench.py               inference-latency benchmark
  reqflow_{build,filter,buffer_v2}.py
                                 success-filtered ReFlow data pipeline
  export_qualitative.sh          one instance per category for every method
  xcheck_emd.py                  independent EMD cross-check
  agg_c4_headtohead.py           aggregate the reported tables
figures/                         paper figures (see figures/README.md)
Theoretical_validation/          numerical checks of every theoretical claim,
                                 each with a falsifiable control (see its README)
scripts/                         training and end-to-end example commands
```

## 1. Setup

```bash
conda env create -f EquiGraspFlow_MeanFlow/environment.yml
conda activate equigraspflow
export PYTHONPATH=$PWD:$PWD/EquiGraspFlow_MeanFlow
```

(The entry-point scripts also insert these paths themselves, so
`python tests/formal_train.py` works from `EquiGraspFlow_MeanFlow/` without the
export.) Isaac Gym is required only for the simulated-success protocol and is
installed separately; `IG_PYTHON` must point at that environment's python executable.

## 2. Dataset

Experiments use the Bowl, Laptop, Mug, and Pencil categories of the publicly
available ACRONYM dataset [1], with the preprocessing and train/test splits
introduced by EquiGraspFlow [2]. The preprocessed archive is distributed with
the authors' public release of [2]; obtain it from there and place it at:

```
EquiGraspFlow_MeanFlow/dataset/
  grasps/<Category>/*.h5     successful grasp poses per object
  meshes/<Category>/...      object meshes
  splits/<Category>/idxs_{train,test}.npy
```

[1] C. Eppner, A. Mousavian, and D. Fox. ACRONYM: A Large-Scale Grasp Dataset
Based on Simulation. ICRA, 2021.
[2] B. Lim, J. Kim, J. Kim, Y. Lee, and F. C. Park. EquiGraspFlow: SE(3)-Equivariant
6-DoF Grasp Pose Generative Flows. CoRL, 2024.

### Annotation subset (included)

`EquiGraspFlow_MeanFlow/dataset/` contains the grasp annotations of a
twelve-object subset (two train and one held-out object per category), with
splits that index this subset; `SUBSET_MANIFEST.json` lists the objects. Meshes
and point clouds are not redistributed (ShapeNetSem terms; see
`DATA_LICENSES.md`), so the loader needs the meshes from the full dataset to
run. When installing the full dataset, replace `dataset/` as a whole, including
`splits/`: the bundled split files index the subset, not the full categories.

The loader reads `dataset/` relative to the `EquiGraspFlow_MeanFlow` working
directory (`DATASET_DIR` in `loaders/acronym.py`). Point clouds are scaled by 8
and zero-centered by the loader; grasp translations are transformed identically,
so no offline pre-processing step is required.

## 2b. Included checkpoints and smoke test

`EquiGraspFlow_MeanFlow/ckpt/` ships both trained models, `gmf_sg.pth` and
`gmf_jvp.pth` (120k steps each, weights and EMA only; the optimizer state is
stripped, so they are for evaluation rather than resuming). With the dataset in
place, check that the environment, the data path and the checkpoints all work:

```bash
bash scripts/smoke_test.sh
```

It loads the test split, samples grasps from GMF-JVP at NFE 1 and 5, and
reports EMD against the annotated grasps of the held-out objects. This is a
sanity check with one rotation and one draw per object, not the protocol of
the paper's tables (Section 4).

## 3. Training

Both configurations go through `tests/formal_train.py`, configured by
environment variables (the config yml supplies only the dataloader settings; the
objective is configured on top of `default_mf_args()` in
`models/equi_grasp_flow_meanflow.py`). The two wrapper scripts hold the final
hyperparameters of the paper:

```bash
bash scripts/train_gmf_sg.sh          # TAG=gmf_sg_retrain  (~7 h, one A100 40GB)
bash scripts/train_gmf_jvp.sh         # TAG=gmf_jvp_retrain
```

Both run 120k steps on the four categories jointly with a batch of 4 objects by
up to 256 grasps, Adam (lr 1e-4, weight decay 1e-6), EMA 0.999, and
classifier-free-guidance dropout 0.2 with guidance 2.0 at sampling time. The
first `SWITCH_FRAC * N_STEPS` = 18k steps are the alpha-Flow warm-up (alpha
annealed 1 to `ALPHA_FLOOR`); the remainder trains the decomposed objective. The
warm-up is optional (`SWITCH_FRAC=0` trains it from scratch). Checkpoints and a
step log with in-training EMD land in
`EquiGraspFlow_MeanFlow/ckpt/<TAG>.{pth,jsonl}`; runs auto-resume, and
`RESET_CKPT=1` starts fresh. We verified up to 200k steps (EMD flat, NFE-20
success within 1.6 points), so 120k is the recommended budget.

The wrapper scripts fix the dataloader and stability settings
(`GRASPS_PER_OBJ`, `NUM_WORKERS`, `FINAL_NORM`, and the objective flags); edit
the script or call `tests/formal_train.py` directly to change those. The
remaining knobs can be overridden on the command line: `W_CONSISTENCY` (we tried 0.05
and 1.7), `ROT_CLIP` (20, 50, 100), `OBJECTS` (4, 16), `SWITCH_FRAC`,
`FINAL_OBJ` (`fm+semigroup`, `fm+meanflow`, `endpoint+semigroup`,
`endpoint+meanflow`, `alpha`), `JACOBIAN` (`inverse`, `forward`), `SEED`.

## 4. Evaluation

**EMD** (per category, SO(3)-rotated protocol, seeds fixed by `SEED_BASE`):

```bash
cd EquiGraspFlow_MeanFlow
for CAT in Bowl Laptop Mug Pencil; do
  CKPT_EVAL=ckpt/gmf_sg.pth CAT=$CAT NDRAW=3 NROT=3 NMAX=512 EMA_EVAL=1 \
  NFE_LIST=1,2,5,10,20 SEED_BASE=100 OUT=/tmp/emd_gmf_sg_$CAT.npz \
  python -u tests/eval_full.py
done
```

Euler integration is the default and is what the reported EMD uses for both
configurations. The metric is the Hungarian matching under the SE(3) geodesic
plus metric-translation cost, averaged over rotations, draws and objects, then
macro-averaged over categories.

**Simulated success** (Isaac Gym required): export grasps, then run the lift
test — steps 3–4 of `scripts/run_pipeline_example.sh`. The reported success uses
the exponential SO(3) sampler (`SAMPLER=ode ROT_SCHEDULE=exp EXP_RATE=10`).
`IG_ASSETS` must contain the floating Panda-hand URDF at
`$IG_ASSETS/urdf/gd_hand/` (assembled from the grasp_diffusion repo's `hand.obj`
and `full_filled_finger.obj`; the protocol is ported from
SE(3)-DiffusionFields' public `isaac_evaluation`). Sim settings, identical for
every method: lift `g=9.81` for 150 steps, threshold 0.30 m, squeeze 25 N,
friction 3, V-HACD 2e5.

**Baselines** are run from their official public checkpoints through the same
harness (`METHOD=se3dif|bridger|egf` in `export_grasps.py`, `SE3DIF=1` /
`BRIDGER=1` in `eval_full.py`), with their step counts matched to the reported
NFE (`SE3DIF_T`, `BRIDGER_T`, and an Euler solver for EquiGraspFlow, whose
released RK-MK sampler would otherwise use four field evaluations per step).

**Latency:** `LB_METHOD=ours CKPT=... OUT=... python -u simeval/latency_bench.py`
(batch-1 closed loop). **Aggregate tables:**
`python -u simeval/agg_c4_headtohead.py`.

## 5. Post-training (success-filtered ReFlow, +15k steps)

Reported in the appendix only; neither main-text configuration uses it.

1. Generate (noise, grasp) pairs from the converged checkpoint on the training
   objects with 20-step Euler sampling and simulate them:
   `simeval/reqflow_build.py` -> `ig_success.py` with `MASK_OUT` ->
   `simeval/reqflow_filter.py` (builds the buffer from the pairs that pass).
2. Continue training on the buffer, with the optimal-transport coupling disabled
   because the buffer pairs already fix the coupling:

```bash
cd EquiGraspFlow_MeanFlow
cp ckpt/gmf_sg.pth ckpt/gmf_sg_post.pth      # keep the released checkpoint intact
REFLOW_BUFFER=<buffer.pt> REFLOW_OBJ=8 N_STEPS=135000 CASE=base \
OBJ_TYPES=Bowl,Laptop,Mug,Pencil FINAL_OBJ=fm+semigroup SG_W=1.0 FINAL_NORM=0 \
USE_EMA=1 P_UNCOND=0.2 GUIDANCE=2.0 TAG=gmf_sg_post python -u tests/formal_train.py
```

(Resumes from the copied 120k checkpoint and trains to 135k; the released
checkpoints carry weights and EMA but no optimizer state, so this stage restarts
Adam. For GMF-JVP, substitute the objective flags of
`scripts/train_gmf_jvp.sh` and keep `CASE=base`.)

## 6. Inference samplers

`model.sample(pc, nums_grasps, T=NFE, sampler=...)`:

* `sampler="euler"` — average-velocity Euler (`T=1` is a single jump); used for
  the reported EMD.
* `sampler="ode", rot_schedule="exp", exp_rate=10` — exponential SO(3) schedule
  toward the predicted data endpoint; used for the reported success, defined for
  NFE >= 2.

`export_grasps.py` exposes these through `SAMPLER` / `ROT_SCHEDULE` / `EXP_RATE`.

## 7. Validating the theory

`Theoretical_validation/` checks the MeanFlow identity, the alpha-to-zero limit
and the SE(3)-equivariance of both the field and the sampled grasp sets, each
against a control that must fail. See `Theoretical_validation/README.md`. The
unit tests in `tests/` pin the frame conventions the derivations depend on:

```bash
python Theoretical_validation/verify_meanflow_identity.py
python Theoretical_validation/verify_alpha_limit.py
CKPT=EquiGraspFlow_MeanFlow/ckpt/gmf_jvp.pth \
  python Theoretical_validation/verify_equivariance.py
pytest tests/            # or: python tests/test_paper_so3_formulas.py
```

## Third-party baselines

Reproducing the baseline rows needs the public releases of
SE(3)-DiffusionFields and BRIDGER, which are not redistributed here (see
`DATA_LICENSES.md`). `simeval/export_grasps.py` calls them through
`METHOD=se3dif` / `METHOD=bridger` and expects those packages on `sys.path`;
every other entry point in this package runs without them.

## Determinism and reported runs

Training seeds are set by `SEED` (`torch.manual_seed`); evaluation seeds are set
by `SEED_BASE` and shared across methods, so every method sees the same object
rotations and prior samples. Each reported configuration is a single training
run; the objective ablation of the appendix averages three seeds. The lift test
is deterministic given the exported grasps.

## Environment used for the reported numbers

Single NVIDIA A100 (40 GB), Linux kernel 6.4, Python 3.10.20, PyTorch 2.11.0
(CUDA 12.8), Open3D 0.16.0, POT 0.9.6, roma; Isaac Gym for the lift test.

## License

Released under the MIT License (`LICENSE`), which permits free use for research
purposes. The `EquiGraspFlow_MeanFlow` backbone code derives from the
EquiGraspFlow authors' public release, also MIT-licensed; their notice is
retained verbatim in `EquiGraspFlow_MeanFlow/LICENSE`.

## Citation

If you find this code useful, please cite:

```bibtex
@article{kwon2026graspmeanflow,
  title   = {GraspMeanFlow: SE(3)-Equivariant MeanFlow for Few-Step 6-DoF Grasp Generation},
  author  = {Kwon, Jiyong and Bai, Yikun and Mollaali, Amirhossein and Lin, Guang},
  journal = {arXiv preprint arXiv:2608.03295},
  year    = {2026}
}
```
