# Figures

`plot_main_figures.py` renders the two quantitative figures (EMD versus NFE, and
per-category success at NFE 5) from the aggregates that
`simeval/agg_c4_headtohead.py` produces out of the evaluation runs; the values
are listed at the top of the script so the figures can be regenerated without
rerunning the evaluation.

```bash
python figures/plot_main_figures.py            # writes fig_emd_nfe.{png,pdf},
                                               #        fig_succ_cat5.{png,pdf}
```

`plot_qualitative.py` renders the 4-category by 5-method grid. It needs per-grasp
simulated outcomes, which `simeval/export_qualitative.sh` produces: that script
exports one instance per category for every method through the *same* harness, so
each row shows the identical randomly rotated object, writes the rotated meshes
once (a shared write would otherwise interleave and corrupt them), and runs the
lift test with `MASK_OUT` to obtain a per-grasp success mask.

```bash
QUAL_DIR=/path/to/qual_out \
SG_CKPT=EquiGraspFlow_MeanFlow/ckpt/gmf_sg.pth \
JVP_CKPT=EquiGraspFlow_MeanFlow/ckpt/gmf_jvp.pth \
IG_ENV=/path/to/isaacgym/env \
  bash simeval/export_qualitative.sh

QUAL_DIR=/path/to/qual_out python figures/plot_qualitative.py
```

The instance shown per category is set by `ROW_INST` in
`plot_qualitative.py`; `insts()` in the export script lists the candidates that
were exported. Baseline columns require the baseline checkpoints described in
the top-level `README.md`.
