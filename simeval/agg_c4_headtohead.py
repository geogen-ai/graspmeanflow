"""Bookkeeping script that rebuilt the paper tables from the authors' own
result files. It expects the filenames of those runs (succF_/succRFS3_/succCS3_,
globemd120/gemd_, succC6_, emd6/emd_) and is included for transparency, not as a
re-runnable entry point: a fresh pipeline writes different names, so use the
summary at the end of scripts/run_pipeline_example.sh instead.

C4 head-to-head table (EGF benchmark cats Bowl/Laptop/Mug/Pencil, SO3, NFE 1/2/5/10/20).
Ours = C4 4-cat model (succF_/succRFS3_/succCS3_ merged lookup, globemd120 EMD, 3 seeds);
EGF = original pretrained (succCS3_egf, egfnative_SO3.log); SE3-DiF/BRIDGER = C6-grid
subset (identical eval protocol). Run with OPENBLAS_NUM_THREADS=1."""
import json, os, re
import numpy as np
SIM=os.environ.get("SIMEVAL_DATA", "./simeval_data")
CATS=["Bowl","Laptop","Mug","Pencil"]; NFES=[1,2,5,10,20]
DENSE={3,4,6,7,8,9,11,12,13,14,15,16,17,18,19}
def rj(p):
    try: return json.load(open(p))["_total"]["rate"]
    except Exception: return np.nan
def ours_s(mk,n,c):
    if n in DENSE: return rj(f"{SIM}/succCS3_{mk}_nfe{n}_SO3_{c}.json")
    if mk=="pre":  return rj(f"{SIM}/succF_fm_e{n}_{c}.json")
    if mk=="prex": return np.nan if n==1 else rj(f"{SIM}/succF_fm_x{n}_{c}.json")
    if mk=="post": return rj(f"{SIM}/succRFS3_rf_e{n}_{c}.json")
def egf_s(n,c): return rj(f"{SIM}/succCS3_egf_nfe{n}_SO3_{c}.json")
def c6_s(tp,n,c): return rj(f"{SIM}/succC6_{tp}_nfe{n}_SO3_{c}.json")
def emd_npz(tag,n,c,d="emd6/emd_",s="_SO3_"):
    p=f"{SIM}/{d}{tag}{s}{c}.npz"
    if not os.path.exists(p): return np.nan
    z=np.load(p); return z[f"nfe{n}"].mean() if f"nfe{n}" in z else np.nan
egf_emd={c:{} for c in CATS}
for line in (open(f"{SIM}/globemd/egfnative_SO3.log",errors="ignore") if os.path.exists(f"{SIM}/globemd/egfnative_SO3.log") else []):
    m=re.search(r"\[NATIVE\]\s+(\w+)\s+solver=euler_(\d+)\s+NFE=(\d+)\s+their_EMD=[\d.]+\s+our_EMD=([\d.]+)",line)
    if m and m.group(1) in egf_emd: egf_emd[m.group(1)][int(m.group(3))]=float(m.group(4))
row=lambda vals:"".join(f"{v:8.1f}" if not np.isnan(v) else "       -" for v in vals)
rowe=lambda vals:"".join(f"{v:8.3f}" if not np.isnan(v) else "       -" for v in vals)
print("EMD:")
tri=[[np.nanmean([emd_npz(t,n,c,d="globemd120/gemd_",s="_SO3_") for c in CATS]) for n in NFES] for t in ["fm","s1","s2"]]
print("  ours 3seed "+rowe(np.nanmean(np.array(tri),0)))
print("  egf        "+rowe([np.nanmean([egf_emd[c].get(n,np.nan) for c in CATS]) for n in NFES]))
print("  se3dif     "+rowe([np.nanmean([emd_npz('se3dif',n,c) for c in CATS]) for n in NFES]))
print("  bridger    "+rowe([np.nanmean([emd_npz('bridger',n,c) for c in CATS]) for n in NFES]))
print("SUCCESS:")
for mk in ["pre","prex","post"]:
    print(f"  ours-{mk:<5}"+row([np.nanmean([ours_s(mk,n,c) for c in CATS]) for n in NFES]))
print("  egf        "+row([np.nanmean([egf_s(n,c) for c in CATS]) for n in NFES]))
print("  se3dif     "+row([np.nanmean([c6_s('se3dif',n,c) for c in CATS]) for n in NFES]))
print("  bridger    "+row([np.nanmean([c6_s('bridger',n,c) for c in CATS]) for n in NFES]))
print("  gt         "+f"{np.nanmean([rj(f'{SIM}/succCS3_gt_SO3_{c}.json') for c in CATS]):8.1f}")
