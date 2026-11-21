"""Qualitative figure: 4 categories (rows) x 5 methods (columns) at NFE 5.

All columns are exported through the same harness (identical SO(3) rotation,
instance indexing and mesh per row), then simulated with the official lift
test; grippers are colored by their per-grasp simulated outcome
(green = success, red = failure). Data: the directory written by simeval/export_qualitative.sh (QUAL_DIR).
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection

W = os.environ["QUAL_DIR"]      # produced by simeval/export_qualitative.sh
OUT = os.environ.get("FIG_OUT", os.path.dirname(os.path.abspath(__file__)))
os.makedirs(OUT, exist_ok=True)

N_DRAW, SEED_DRAW = 28, 0
ROWS = ["Laptop", "Mug", "Bowl", "Pencil"]
# instance shown per row (must be one of the exported candidates)
ROW_INST = {"Laptop": 0, "Mug": 30, "Bowl": 22, "Pencil": 20}
COLS = [("se3dif",  "SE(3)-DiF"),
        ("bridger", "BRIDGER"),
        ("egf",     "EquiGraspFlow"),
        ("gmfsg",   "GMF-SG"),
        ("gmfot",   "GMF-JVP")]
BOX_COLS = [3, 4]           # red frame spanning our two configurations
VIEW = {"Laptop": (18, -60), "Mug": (18, -60), "Bowl": (18, -60), "Pencil": (18, -60)}

GRIP_PTS = np.array([
    [0, 0, 0], [0, 0, 0.066], [0.041, 0, 0.066], [-0.041, 0, 0.066],
    [0.041, 0, 0.112], [-0.041, 0, 0.112]])
GRIP_PATH = [4, 2, 1, 0, 1, 3, 5]
COL_OK, COL_OK_DOT = "#2e7d32", "#0d3d10"
COL_BAD, COL_BAD_DOT = "#c62828", "#7f1d1d"


def load_obj(path):
    vs, fs = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                vs.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                fs.append([int(t.split("/")[0]) - 1 for t in line.split()[1:4]])
    return np.asarray(vs), np.asarray(fs, dtype=int)


def cell(meth, cat, inst):
    """(mesh, grasps, mask) for one panel; mask is per-grasp simulated success."""
    d = np.load(f"{W}/g_{meth}_{cat}.npz", allow_pickle=True)
    ids = list(d["inst_ids"]) if "inst_ids" in d else list(range(d["grasps"].shape[0]))
    pos = ids.index(inst)
    grasps = d["grasps"][pos]
    mesh = load_obj(os.path.join(W, json.loads(str(d["meshes"]))[pos]))
    mp = f"{W}/mask_{meth}_{cat}.npz"
    mask = np.load(mp)[f"m{pos}"] if os.path.exists(mp) else None
    return mesh, grasps, mask


def draw_panel(ax, mesh, grasps, mask, view):
    V, F = mesh
    tri = V[F]
    ax.computed_zorder = False
    ln = np.array([0.4, 0.35, 0.85]); ln /= np.linalg.norm(ln)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    shade = 0.55 + 0.45 * np.abs(n @ ln)
    cols = np.clip(shade[:, None] * np.array([0.72, 0.72, 0.74])[None], 0, 1)
    cols = np.concatenate([cols, np.full((len(cols), 1), 0.55)], axis=1)
    ax.add_collection3d(Poly3DCollection(tri, facecolors=cols, edgecolors="none"))

    c = (V.min(0) + V.max(0)) / 2
    r = np.linalg.norm(V.max(0) - V.min(0)) / 2 + 0.12
    idx = np.random.default_rng(SEED_DRAW).permutation(grasps.shape[0])[:N_DRAW]
    order = sorted(idx, key=lambda k: bool(mask[k])) if mask is not None else idx
    for k in order:                      # failures first, successes on top
        P = (grasps[k][:3, :3] @ GRIP_PTS.T).T + grasps[k][:3, 3]
        pl = P[GRIP_PATH]
        if np.abs(pl - c).max() > 0.97 * r:
            continue
        ok = bool(mask[k]) if mask is not None else True
        col, dot = (COL_OK, COL_OK_DOT) if ok else (COL_BAD, COL_BAD_DOT)
        ax.add_collection3d(Line3DCollection([pl[j:j + 2] for j in range(len(pl) - 1)],
                                             colors=col, linewidths=1.4, alpha=0.85))
        b = grasps[k][:3, 3]
        ax.scatter([b[0]], [b[1]], [b[2]], color=dot, s=9, depthshade=False)
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1), zoom=1.75)
    ax.set_axis_off()
    ax.view_init(*view)


nR, nC = len(ROWS), len(COLS)
fig = plt.figure(figsize=(2.35 * nC, 1.95 * nR))
axes = np.empty((nR, nC), dtype=object)
for i, cat in enumerate(ROWS):
    for j, (meth, label) in enumerate(COLS):
        ax = fig.add_subplot(nR, nC, i * nC + j + 1, projection="3d")
        axes[i, j] = ax
        mesh, grasps, mask = cell(meth, cat, ROW_INST[cat])
        draw_panel(ax, mesh, grasps, mask, VIEW[cat])
        if i == 0:
            ax.set_title(label, fontsize=17, y=1.0)


fig.subplots_adjust(left=0.055, right=0.995, top=0.93, bottom=0.01,
                    wspace=0.0, hspace=-0.14)
for i, cat in enumerate(ROWS):          # row labels outside the red frame
    p = axes[i, 0].get_position()
    fig.text(0.012, p.y0 + p.height / 2, cat, rotation=90, va="center",
             ha="center", fontsize=17)
pa = axes[0, BOX_COLS[0]].get_position()     # red frame around our columns
pb = axes[-1, BOX_COLS[-1]].get_position()
pad = 0.004
fig.add_artist(mpatches.Rectangle(
    (pa.x0 - pad, pb.y0 - pad), (pb.x1 - pa.x0) + 2 * pad,
    (pa.y1 - pb.y0) + 2 * pad + 0.028, fill=False, edgecolor="red",
    lw=3.0, transform=fig.transFigure, zorder=20))

for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}/fig_qual_grid.{ext}", dpi=180, bbox_inches="tight")
print("saved fig_qual_grid ->", OUT)
