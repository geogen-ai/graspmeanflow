#!/bin/bash
# GMF-SG: flow-matching boundary + semigroup consistency, independent pairing.
# Four categories jointly, 120k steps (~7 h on one A100 40GB, ~204 ms/step).
# Stage 1 = the first SWITCH_FRAC*N_STEPS steps (alpha-Flow warm-up, alpha
# annealed 1 -> ALPHA_FLOOR); Stage 2 = the decomposed objective. These are the
# final hyperparameters of the paper; SEED selects the training seed.
set -eu
# TAG defaults to *_retrain so a fresh run never resumes from (or
# overwrites) the released ckpt/gmf_sg.pth shipped for evaluation.
cd "$(dirname "$0")/../EquiGraspFlow_MeanFlow"
OBJ_TYPES=${OBJ_TYPES:-Bowl,Laptop,Mug,Pencil} \
N_STEPS=${N_STEPS:-120000} SWITCH_FRAC=${SWITCH_FRAC:-0.15} ALPHA_FLOOR=0.2 \
CASE=base \
FINAL_OBJ=fm+semigroup SG_W=1.0 FINAL_NORM=0 \
GRASPS_PER_OBJ=256 LR=1e-4 WD=1e-6 \
USE_EMA=1 EMA_DECAY=0.999 P_UNCOND=0.2 GUIDANCE=2.0 SEED=${SEED:-0} \
EVAL_EVERY=5000 CKPT_EVERY=2000 NFE_LIST=1,5,20 NUM_WORKERS=4 \
TAG=${TAG:-gmf_sg_retrain} \
python -u tests/formal_train.py
