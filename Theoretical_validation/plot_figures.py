"""Renders the two validation figures of the appendix from the .npz files
written by verify_meanflow_identity.py and verify_equivariance.py:

  fig_id16_check   histogram of the MeanFlow-identity residual, with the
                   Jacobian-free control (Eq. 16).
  fig_equiv_check  per-transformation equivariance error of the field and of
                   the two composed samplers.

Run the two verify scripts first, then:  python plot_figures.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, os

d = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#444",
                     "axes.labelcolor": "#222", "xtick.color": "#222",
                     "ytick.color": "#222", "mathtext.fontset": "cm"})

# ---------------- fig 1: equivariance errors ----------------
z = np.load(f"{d}/equivariance_data.npz")
rows = [
    (r"field, rotation only", z["field_rot_only"]),
    (r"field, translation only", z["field_trans_only"]),
    (r"field, $T'\in\mathrm{SE}(3)$", z["field_SE3"]),
    (r"flow map (Euler)", z["flowmap_euler"]),
    (r"flow map (exp-$\mathrm{SO}(3)$)", z["flowmap_exp"]),
]
fig, ax = plt.subplots(figsize=(4.6, 2.6))
for i, (label, e) in enumerate(rows):
    ax.scatter(e, np.full_like(e, i), s=34, color="#CC3311", alpha=0.75,
               edgecolors="none", zorder=3)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows])
ax.set_xscale("log")
ax.set_xlim(2e-15, 1e-12)
ax.set_xlabel("relative equivariance error (float64)")
ax.xaxis.grid(True, color="#dddddd", lw=0.7)
ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{d}/fig_equiv_check.{ext}", dpi=220, bbox_inches="tight")
plt.close(fig)

# ---------------- fig 2: identity residual, left vs right ----------------
e16 = np.load(f"{d}/eq16_data.npz")
L, I = e16["res_L"], e16["res_I"]
bins = np.logspace(-16, 1, 52)
fig, ax = plt.subplots(figsize=(4.6, 2.9))
ax.hist(L, bins=bins, color="#CC3311", alpha=0.85, zorder=3,
        label="left Jacobian (ours)")
ax.hist(I, bins=bins, color="#999999", alpha=0.85, zorder=2,
        label="no Jacobian ($J=I$, control)")
ax.set_xscale("log")
ax.set_xlabel(r"relative residual of "
              r"$J(\omega^{s\to t})\,\frac{d}{dt}\omega^{s\to t}=\omega_t$")
ax.set_ylabel("count")
ax.yaxis.grid(True, color="#dddddd", lw=0.7)
ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(loc="upper center", frameon=True, edgecolor="#cccccc", fontsize=9)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{d}/fig_id16_check.{ext}", dpi=220, bbox_inches="tight")
print("saved fig_equiv_check + fig_id16_check (png/pdf)")
