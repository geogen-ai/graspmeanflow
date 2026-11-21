#!/bin/bash
# Qualitative figure data (4 categories x 5 methods, NFE 5): export all methods
# through the SAME harness/settings into one directory so the SO(3) rotations,
# instance indexing and meshes are identical across columns, then Isaac masks.
# Two candidate instances per category (pick one per row when plotting).
set -u
PY=${PY:-python}
IG=${IG_ENV:?set IG_ENV to the Isaac Gym python environment root}
SG_CKPT=${SG_CKPT:?set SG_CKPT to the GMF-SG checkpoint}
JVP_CKPT=${JVP_CKPT:?set JVP_CKPT to the GMF-JVP checkpoint}
W=${QUAL_DIR:?set QUAL_DIR to an output directory}; mkdir -p $W
SIMARGS="MODE=lift LIFT_G=9.81 LIFT_STEPS=150 THRESH=0.30 Z_OFF=0.0 SQUEEZE=25 SUBSTEPS=2 POS_ITERS=25 FRICTION=3"

insts(){ case $1 in Laptop) echo "0,40";; Mug) echo "0,30";; Bowl) echo "22,10";; Pencil) echo "0,20";; esac; }

# method -> extra env for export_grasps.py
mextra(){ case $1 in
  se3dif)  echo "METHOD=se3dif SE3DIF_T=5 SE3DIF_TFIT=0 SE3DIF_K=1";;
  bridger) echo "METHOD=bridger BRIDGER_T=5";;
  egf)     echo "METHOD=egf";;
  gmfsg)   echo "METHOD=ours CKPT=$SG_CKPT SAMPLER=ode ROT_SCHEDULE=exp EXP_RATE=10.0";;
  gmfot)   echo "METHOD=ours CKPT=$JVP_CKPT SAMPLER=ode ROT_SCHEDULE=exp EXP_RATE=10.0";;
esac; }
# export_grasps writes grasps_<METHOD>_nfe5_SO3_<cat>.npz; rename to per-method tag
srcname(){ case $1 in gmfsg|gmfot) echo ours;; *) echo $1;; esac; }

export1(){ local gpu=$1 meth=$2 cat=$3
  local out=$W/g_${meth}_${cat}.npz
  [ -f "$out" ] && return 0
  CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=6 env $(mextra $meth) \
    NFE=5 AUG=SO3 NROT=3 N_GRASP=100 CATS=$cat INSTS=$(insts $cat) SEED_BASE=100 \
    OUTDIR=$W $PY -u $(dirname "$0")/export_grasps.py \
    > $W/exp_${meth}_${cat}.log 2>&1 || return 1
  mv -f $W/grasps_$(srcname $meth)_nfe5_SO3_${cat}.npz "$out"; }

mask1(){ local gpu=$1 meth=$2 cat=$3
  [ -f $W/mask_${meth}_${cat}.npz ] && return 0
  [ -f $W/g_${meth}_${cat}.npz ] || return 0
  LD_LIBRARY_PATH=$IG/env/lib CUDA_VISIBLE_DEVICES=$gpu env $SIMARGS \
    GRASPS=$W/g_${meth}_${cat}.npz OUTDIR=$W OUT=$W/succ_${meth}_${cat}.json \
    MASK_OUT=$W/mask_${meth}_${cat}.npz \
    $IG/env/bin/python -u $(dirname "$0")/ig_success.py \
    > $W/sim_${meth}_${cat}.log 2>&1; }

# step 0: write the rotated meshes ONCE, sequentially. Parallel exporters would
# otherwise race on the same mesh file and interleave their writes (corrupt OBJ).
for cat in Laptop Mug Bowl Pencil; do
  ls $W/mesh_SO3_${cat}_*.obj >/dev/null 2>&1 && continue
  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=6 env METHOD=gt NFE=5 AUG=SO3 NROT=3 \
    N_GRASP=100 CATS=$cat INSTS=$(insts $cat) SEED_BASE=100 OUTDIR=$W \
    $PY -u $(dirname "$0")/export_grasps.py \
    > $W/exp_meshes_${cat}.log 2>&1
done

# exports: one method per GPU, categories sequential (meshes already on disk)
for meth in se3dif bridger egf gmfsg gmfot; do
  case $meth in se3dif) g=0;; bridger) g=1;; egf) g=2;; gmfsg) g=3;; gmfot) g=0;; esac
  ( for cat in Laptop Mug Bowl Pencil; do export1 $g $meth $cat; done ) &
  [ "$meth" = gmfsg ] && wait
done
wait
# masks: 4 at a time
n=0
for meth in se3dif bridger egf gmfsg gmfot; do
  for cat in Laptop Mug Bowl Pencil; do
    mask1 $((n % 4)) $meth $cat &
    n=$((n + 1))
    [ $((n % 4)) -eq 0 ] && wait
  done
done
wait
echo QUAL4_DONE
