#!/bin/bash
# End-to-end example: train -> EMD -> export grasps -> Isaac success -> latency.
# Requires: SIMEVAL_DATA (evaluation working dir; default below) and, for step 4,
# IG_ASSETS (Isaac Gym assets dir containing the floating Panda-hand URDF; see README).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$ROOT:$ROOT/EquiGraspFlow_MeanFlow${PYTHONPATH:+:$PYTHONPATH}"
export SIMEVAL_DATA=${SIMEVAL_DATA:-$ROOT/simeval_data}
mkdir -p "$SIMEVAL_DATA"

# 1) Train the 4-category global model (120k steps, FM boundary + semigroup).
cd "$ROOT/EquiGraspFlow_MeanFlow"
OBJ_TYPES=Bowl,Laptop,Mug,Pencil N_STEPS=120000 SWITCH_FRAC=0.15 ALPHA_FLOOR=0.2 CASE=base SPATIAL_ROT=1 \
FINAL_OBJ=fm+semigroup SG_W=1.0 FINAL_NORM=0 USE_EMA=1 \
P_UNCOND=0.2 GUIDANCE=2.0 SEED=0 TAG=graspmeanflow_c4 \
python -u tests/formal_train.py

# 2) EMD (SO(3)-rotated protocol, seed = 100 + NFE, all-grasps Hungarian matching).
for CAT in Bowl Laptop Mug Pencil; do
  CKPT_EVAL=ckpt/graspmeanflow_c4.pth CAT=$CAT NDRAW=3 NROT=3 NMAX=512 \
  NFE_LIST=1,2,5,10,20 SEED_BASE=100 OUT=$SIMEVAL_DATA/emd_ours_SO3_$CAT.npz \
  python -u tests/eval_full.py
done

# 3) Export generated grasps + metric meshes for the Isaac success test
#    (exp-SO(3) integrator shown; drop SAMPLER/ROT_SCHEDULE for plain Euler).
cd "$ROOT/simeval"
for NFE in 2 5 10 20; do
  METHOD=ours CKPT=../EquiGraspFlow_MeanFlow/ckpt/graspmeanflow_c4.pth \
  NFE=$NFE AUG=SO3 NROT=3 N_GRASP=100 CATS=Bowl,Laptop,Mug,Pencil \
  SAMPLER=ode ROT_SCHEDULE=exp EXP_RATE=10 \
  OUTDIR=$SIMEVAL_DATA python -u export_grasps.py
done

# 4) Isaac Gym lift/gravity-hold success test (identical settings for all methods).
#    IG_PYTHON = the python of the separate Isaac Gym environment (absolute path).
: "${IG_ASSETS:?set IG_ASSETS to your Isaac Gym assets dir (see README)}"
for CAT in Bowl Laptop Mug Pencil; do for NFE in 2 5 10 20; do
  MODE=lift LIFT_G=9.81 LIFT_STEPS=150 THRESH=0.30 SQUEEZE=25 FRICTION=3 \
  SUBSTEPS=2 POS_ITERS=25 \
  GRASPS=$SIMEVAL_DATA/grasps_ours_nfe${NFE}_SO3_${CAT}.npz OUTDIR=$SIMEVAL_DATA \
  OUT=$SIMEVAL_DATA/succ_ours_nfe${NFE}_SO3_${CAT}.json \
  "${IG_PYTHON:-python}" -u ig_success.py
done; done

# 5) Latency: LB_N=1 is the single-grasp setting of the paper's table;
#    LB_N=100 gives the batched per-grasp throughput quoted alongside it.
LB_METHOD=ours LB_N=1 CKPT=../EquiGraspFlow_MeanFlow/ckpt/graspmeanflow_c4.pth \
OUT=$SIMEVAL_DATA/latency_ours.json python -u latency_bench.py

# 6) Summarise what this pipeline produced. (agg_c4_headtohead.py aggregates the
#    authors' own result filenames from the paper runs and does not read these.)
python - <<'PYSUM'
import glob, json, os
import numpy as np
d = os.environ["SIMEVAL_DATA"]
for f in sorted(glob.glob(f"{d}/emd_ours_SO3_*.npz")):
    z = np.load(f)
    print(os.path.basename(f), {k: round(float(np.mean(z[k])), 4) for k in z.files})
for f in sorted(glob.glob(f"{d}/succ_ours_nfe*_SO3_*.json")):
    r = json.load(open(f)).get("_total", {}).get("rate")
    print(os.path.basename(f), r)
if os.path.exists(f"{d}/latency_ours.json"):
    r = json.load(open(f"{d}/latency_ours.json"))["results"]
    print("latency ms:", {k: round(v["ms_batch"], 1) for k, v in r.items()})
PYSUM
