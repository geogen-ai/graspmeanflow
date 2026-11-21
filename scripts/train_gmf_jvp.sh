#!/bin/bash
# GMF-JVP: flow-matching boundary + differential MeanFlow consistency (JVP, in
# the inverse-Jacobian target form) with per-object optimal-transport coupling.
# Same schedule, budget and network as train_gmf_sg.sh; the differences are:
#   FINAL_OBJ=fm+meanflow          the consistency term
#   JACOBIAN=inverse               target form (regress onto J^{-1} w - h dA/dt)
#   W_CONSISTENCY=1.7              weight, set so the two loss terms are
#                                  comparable in magnitude (their raw ratio is
#                                  about 0.6 in this setting)
#   CASE=ot OT_PER_OBJECT=1        coupling solved within each object's grasps
#   ROT_CLIP=100                   Huber radius on the rotation residual, a
#                                  safety net that almost never fires
set -eu
# TAG defaults to *_retrain so a fresh run never resumes from (or
# overwrites) the released ckpt/gmf_jvp.pth shipped for evaluation.
cd "$(dirname "$0")/../EquiGraspFlow_MeanFlow"
OBJ_TYPES=${OBJ_TYPES:-Bowl,Laptop,Mug,Pencil} \
N_STEPS=${N_STEPS:-120000} SWITCH_FRAC=${SWITCH_FRAC:-0.15} ALPHA_FLOOR=0.2 \
CASE=ot OT_PER_OBJECT=1 \
FINAL_OBJ=fm+meanflow W_ANCHOR=1.0 W_CONSISTENCY=1.7 JACOBIAN=inverse \
ROT_CLIP=100 FINAL_NORM=0 \
GRASPS_PER_OBJ=256 LR=1e-4 WD=1e-6 \
USE_EMA=1 EMA_DECAY=0.999 P_UNCOND=0.2 GUIDANCE=2.0 SEED=${SEED:-0} \
EVAL_EVERY=4000 CKPT_EVERY=2000 NFE_LIST=1,5,20 NUM_WORKERS=4 \
TAG=${TAG:-gmf_jvp_retrain} \
python -u tests/formal_train.py
