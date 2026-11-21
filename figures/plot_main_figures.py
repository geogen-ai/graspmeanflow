"""The two quantitative figures of the paper (EMD vs NFE, per-category
success at NFE 5). Values are the aggregates produced by
simeval/agg_c4_headtohead.py from the evaluation runs.

  fig_emd_nfe:   EMD vs NFE (four-category average), Euler sampler for both
                 GraspMeanFlow variants.
  fig_succ_cat5: per-category grasp success at NFE 5, exp-SO(3) sampler for
                 both GraspMeanFlow variants.

Naming: GMF-SG = FM boundary + semigroup consistency (submitted model);
GMF-JVP = differential MeanFlow consistency (JVP) + per-object OT coupling.
CVD-safe palette; ours = red (OT) / orange (SG), baselines = blue/cyan/teal.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np, os

plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#444",
                     "axes.labelcolor": "#222", "xtick.color": "#222",
                     "ytick.color": "#222", "hatch.linewidth": 0.9})
out = os.environ.get("FIG_OUT", os.path.dirname(os.path.abspath(__file__)))
os.makedirs(out, exist_ok=True)

C_OT, C_SG = "#CC3311", "#EE7733"
C_DIF, C_BRI, C_EGF = "#0077BB", "#33BBEE", "#009988"
L_OT, L_SG = "GMF-JVP (Euler)", "GMF-SG (Euler)"

# ---------------- Figure 1: EMD vs NFE (Euler) ----------------
NFES = [1, 2, 5, 10, 20]
EMD = [   # (label, values, color, is_ours)
    (L_OT,            [0.466, 0.456, 0.432, 0.425, 0.422], C_OT,  True),
    (L_SG,            [0.418, 0.399, 0.390, 0.382, 0.381], C_SG,  True),
    ("SE(3)-DiF",     [0.694, 0.628, 0.512, 0.456, 0.449], C_DIF, False),
    ("BRIDGER",       [0.717, 0.657, 0.547, 0.598, 0.650], C_BRI, False),
    ("EquiGraspFlow", [0.734, 0.420, 0.416, 0.380, 0.369], C_EGF, False),
]
fig, ax = plt.subplots(figsize=(4.4, 3.2))
H = {}
for lab, y, c, ours in EMD:
    (ln,) = ax.plot(NFES, y, color=c, lw=2.6 if ours else 1.8, marker="o",
                    ms=5.5 if ours else 4.5, label=lab, zorder=4 if ours else 3)
    H[lab] = ln
ax.set_xscale("log"); ax.set_xticks(NFES)
ax.set_xticklabels([str(n) for n in NFES]); ax.minorticks_off()
ax.set_xlabel("NFE"); ax.set_ylabel("EMD")
ax.set_ylim(0.30, 0.92)
ax.yaxis.grid(True, color="#dddddd", lw=0.7); ax.set_axisbelow(True)
blank = Patch(alpha=0)
ORDER = ["SE(3)-DiF", "BRIDGER", "EquiGraspFlow", L_SG, L_OT]
ax.legend([H[k] for k in ORDER], ORDER, loc="upper right", frameon=True,
          edgecolor="#cccccc", framealpha=0.95, fontsize=8,
          handlelength=1.6, borderaxespad=0.4, labelspacing=0.35)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{out}/fig_emd_nfe.{ext}", dpi=220, bbox_inches="tight")
plt.close(fig)

# ---------------- Figure 2: per-category success @5 (exp-SO(3)) ----------------
CATS = ["Laptop", "Mug", "Bowl", "Pencil"]
LO, LS = "GMF-JVP (exp-SO(3))", "GMF-SG (exp-SO(3))"
SUCC = [   # (label, values, sem, color)
    ("SE(3)-DiF",     [14.9, 19.9, 21.7, 23.6], [0.6, 0.6, 1.5, 0.6], C_DIF),
    ("BRIDGER",       [56.4, 90.6, 77.8, 72.6], [1.9, 0.9, 1.6, 2.6], C_BRI),
    ("EquiGraspFlow", [61.2, 85.1, 75.1, 81.3], [0.9, 1.6, 1.4, 1.8], C_EGF),
    (LS,              [82.6, 87.8, 93.6, 77.9], [1.4, 1.0, 0.7, 2.6], C_SG),
    (LO,              [85.5, 88.1, 96.8, 94.1], [1.5, 1.4, 0.5, 1.4], C_OT),
]
fig, ax = plt.subplots(figsize=(4.6, 3.0))
x = np.arange(len(CATS)); n = len(SUCC); w = 0.155
B = {}
for i, (lab, vals, sem, c) in enumerate(SUCC):
    off = (i - (n - 1) / 2) * w
    B[lab] = ax.bar(x + off, vals, width=w * 0.92, color=c, edgecolor="white",
                    linewidth=0.8, label=lab, yerr=sem,
                    error_kw=dict(ecolor="#333", lw=0.9, capsize=1.8, capthick=0.9))
ax.set_xticks(x); ax.set_xticklabels(CATS)
ax.set_ylabel("Grasp success rate (%)")
ax.set_ylim(0, 104)
ax.yaxis.grid(True, color="#dddddd", lw=0.7); ax.set_axisbelow(True)
# column-major with ncol=3: row 1 = SE(3)-DiF, EquiGraspFlow, GMF-JVP;
# row 2 = BRIDGER, GMF-SG. Reading order stays baselines -> ours.
fig.legend([B["SE(3)-DiF"], B["BRIDGER"], B["EquiGraspFlow"], B[LS], B[LO], blank],
           ["SE(3)-DiF", "BRIDGER", "EquiGraspFlow", LS, LO, ""],
           ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.005),
           frameon=True, edgecolor="#cccccc", fontsize=8,
           handlelength=1.4, columnspacing=0.9, labelspacing=0.3)
fig.tight_layout(rect=(0, 0.115, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(f"{out}/fig_succ_cat5.{ext}", dpi=220, bbox_inches="tight")
print("saved fig_emd_nfe + fig_succ_cat5 ->", out)
