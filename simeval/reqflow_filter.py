"""ReQFlow post-training, step 3: build the reflow buffer from generated pairs +
grasp-success masks. Keep only SUCCESSFUL (noise -> generated) pairs, so continued
training on this buffer biases the model toward producing successful grasps.

Buffer format matches formal_train.py's reflow_loader: list of {pc, x0_gen, x1}
(scale-8 frame): x0_gen = successful generated grasp (data endpoint), x1 = its noise.

Env: OUTDIR  CATS  MIN_KEEP=5  OUT_BUFFER=<path.pt>
"""
import os, torch
import numpy as np

OUTDIR = os.environ["OUTDIR"]
CATS = os.environ.get("CATS", "Laptop,Mug,Bowl,Pencil").split(",")
MIN_KEEP = int(os.environ.get("MIN_KEEP", "5"))
OUT_BUFFER = os.environ["OUT_BUFFER"]

buf, kept, total = [], 0, 0
for cat in CATS:
    pairs = torch.load(f"{OUTDIR}/rq_pairs_{cat}.pt")
    mask = np.load(f"{OUTDIR}/rq_mask_{cat}.npz")
    for i, pr in enumerate(pairs):
        mk = mask[f"m{i}"]                      # (M,) bool per-grasp success
        total += mk.size; kept += int(mk.sum())
        if int(mk.sum()) < MIN_KEEP:
            continue
        idx = torch.from_numpy(np.where(mk)[0]).long()
        buf.append({"pc": pr["pc"], "x0_gen": pr["gen"][idx], "x1": pr["noise"][idx]})
    print(f"[{cat}] instances kept so far={len(buf)}", flush=True)

torch.save(buf, OUT_BUFFER)
print(f"REQFLOW_FILTER_DONE buffer={OUT_BUFFER} objects={len(buf)} "
      f"kept_grasps={kept}/{total} ({100.0*kept/max(total,1):.1f}% valid)", flush=True)
