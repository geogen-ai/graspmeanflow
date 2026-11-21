# Theoretical validation

Code that checks every theoretical claim of the paper numerically, and the
controls that make each check falsifiable. All scripts run in double precision
and print the numbers quoted in the appendix.

| Script | Claim checked | Needs |
|---|---|---|
| `verify_meanflow_identity.py` | The SE(3) MeanFlow identity `J(w^{s->t}) d/dt w^{s->t} = w_t` | nothing |
| `verify_alpha_limit.py` | The alpha-Flow objective converges to the differential MeanFlow loss as `alpha -> 0`, and equals the flow-matching loss at `alpha = 1` | dataset (optional) |
| `verify_equivariance.py` | SE(3)-equivariance of the two-time field, and of the flow map induced by both samplers | a trained checkpoint |
| `plot_figures.py` | Renders the two appendix figures from the saved `.npz` files | the two scripts above |

## Running

```bash
# 1. identity check (self-contained)
python Theoretical_validation/verify_meanflow_identity.py

# 2. alpha -> 0 limit (uses the released alpha-Flow loss; falls back to random
#    SE(3) states if the ACRONYM data is not present)
python Theoretical_validation/verify_alpha_limit.py

# 3. equivariance of the trained field and of the sampled grasp sets
CKPT=EquiGraspFlow_MeanFlow/ckpt/<checkpoint>.pth \
  python Theoretical_validation/verify_equivariance.py

# 4. figures
python Theoretical_validation/plot_figures.py
```

Any checkpoint produced by `EquiGraspFlow_MeanFlow/tests/formal_train.py` works
for step 3; see the top-level `README.md` for the training commands of the two
configurations reported in the paper.

## What the controls are for

A numerical check that only reports a small residual proves little, because a
small residual can also come from a quantity that is small for unrelated
reasons. Each script therefore also evaluates a deliberately wrong variant that
must fail:

* **Identity check.** Substituting the right Jacobian for the left one, and
  dropping the Jacobian entirely (`J = I`, i.e. the small-rotation
  linearisation). Both leave residuals of order one, thirteen orders of
  magnitude above the correct pairing, so the test distinguishes the left
  Jacobian in the spatial convention from every neighbouring formula.
* **alpha limit.** Measuring the gap to the Jacobian-free residual instead of
  to the `J^{-1}`-preconditioned one. It plateaus, showing that the limit is the
  preconditioned loss.
* **Equivariance.** Rotation-only and translation-only actions are reported
  separately, so a failure localises to the rotation branch or to the
  mean-centering. The single-precision numbers are reported alongside: the
  translation error there is dominated by k-nearest-neighbor ties in the encoder
  graph flipping under the round-off of the centering subtraction, which is a
  property of the floating-point pipeline and not of the architecture.

## Determinism

Every script seeds `torch` at import (`torch.manual_seed(0)`) and derives all
randomness from that seed, so repeated runs reproduce the printed numbers
exactly on the same hardware. `verify_meanflow_identity.py` uses automatic
differentiation rather than finite differences, so its residual is not limited
by a step size.

## Frame convention

All modules under `se3meanflow/` whose name begins with `spatial_` implement the
world-frame (spatial) convention used throughout the paper: the data velocity is
`log(R_1 R_0^T)^vee`, the interpolant is `Exp(t[w]) R_0`, transport composes as
`D(s,t) = D(m,t) D(s,m)`, the trajectory tangent is `[w] R_t`, and the Jacobian
is the left one. The four sites must agree; `tests/` contains the unit tests
that pin each of them, including control arms in the body-frame convention that
are expected to fail.
