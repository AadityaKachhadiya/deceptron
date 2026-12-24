# Validation, solver comparisons and flow reconstruction

To check the archived comparisons, run the following command from the repository root.
It uses only the Python standard library and requires no downloads.

```bash
python reproduce/verify.py
```

The script verifies the profile inputs and ten flow checkpoints, checks both Darcy
bounds case by case, and calculates speedups and prediction errors from the saved
measurements. The instructions below describe how to run the experiments that
use these inputs.

## Which results to use

| Question | Files |
| --- | --- |
| How was LM damping selected? | [Validation sweeps and test results](results/tuned_lm/) for each benchmark |
| How quickly does each solver reduce the measurement residual? | [First hitting times and summary](results/profiles/) |
| How close are the learned corrections to Gauss-Newton? | [Darcy direction comparisons](results/darcy_bounds/) |
| How does recovery change at higher resolution? | [Allen-Cahn training and basin analysis at 64²](results/allen_cahn_64/) |
| Does the recovered flow predict a later state? | [Single-snapshot 2D results](results/navier_stokes_withheld/) and [3D flow calculations](experiments/ns3d/README.md) |

The [original results](results/) record the settings used in the initial benchmark runs.
For comparisons with validation-selected LM, use the test files in
[the LM archive](results/tuned_lm/). The advection-diffusion comparison pairs the solvers
on the same test inputs. The 32² Allen-Cahn comparison includes the solve times
used to estimate when the savings cover training.

## Levenberg-Marquardt

The following commands check one Darcy case, run the validation sweep and
evaluate the published damping on the test split. Outputs go to
`runs/tuned_lm/darcy/`. The test command always uses the archived selection
so that a new validation run cannot silently change the reference comparison.

```bash
python reproduce/experiments/tuned_lm.py darcy check
python reproduce/experiments/tuned_lm.py darcy validation
python reproduce/experiments/tuned_lm.py darcy test
```

Replace `darcy` with `heat1d`, `heat2d`, `heat3d`, `advection_diffusion` or
`navier_stokes` for the other sweeps. The 32² Allen-Cahn experiment supports
`check` and `test`. Its [validation sweep](results/tuned_lm/allen_cahn/lm_validation_sweep.csv)
is available as a table. For the paired D-IPG and LM run, use
[the matched comparison](experiments/allen_cahn_matched.py). The profile
experiment uses a separate set of Allen-Cahn observations.

For advection-diffusion the validation run starts at zero. The paired test
uses the recovered observation order and starts both methods at 0.5.
For the two-snapshot Navier-Stokes problem, the original LM run recovered
18 of 80 fields. A separate instrumented replay recovered 16. Both reached
the measurement target on 79 cases. The [case comparison](results/tuned_lm/navier_stokes/replay_comparison.csv)
shows which state errors crossed the 0.12 threshold. The single-snapshot
experiment below uses a separate validation sweep.

## Performance profiles

With the [benchmark dependencies](README.md#installation) installed and a CUDA device available, run

```bash
python reproduce/experiments/replay_profiles.py
```

The script checks the frozen inputs before timing the solvers. The [benchmark folders](data/profiles/assets/)
contain the test data, solver definitions and model settings. The Allen-Cahn
and Navier-Stokes profiles share files with the [checkpoint directory](data/checkpoints/). New measurements go to `runs/profiles/`.
The first hit is the first accepted iterate with a measurement residual at most
30% of its initial value. A solver can reach this threshold and still recover
the state poorly. Use the separate reconstruction tables to compare state errors.

## Darcy direction bounds

```bash
python reproduce/experiments/darcy_bounds.py
```

The script evaluates the forward and reverse Jacobians at each of the 80 true
fields and their predicted measurements. It projects the residual onto the
range of the forward Jacobian for the in-range bound and uses the entire
residual for the second bound. Compare the output in `runs/darcy_bounds/`
with [the archived case values](results/darcy_bounds/per_case_linear_bounds.csv).
The two reverse maps use the same forward model.

## Allen-Cahn at 64²

[The training notebook](notebooks/allen_cahn_64.ipynb) covers data generation,
training, the LM damping sweep and the continuation study. Run the cells in order.
The LM sweep first maximizes validation target hits and breaks ties by state RMSE,
then by smaller damping. The continuation keeps the line search and allows eight
outer attempts without stopping at the measurement target.
The [paired test summary](results/allen_cahn_64/test_summary.csv)
reports measurement hits and successful state recoveries separately. Both
solvers reached the target on 80 cases. D-IPG recovered 75 initial fields
and LM recovered none. The [basin traces](results/allen_cahn_64/basin_traces.csv)
and [continued iterations](results/allen_cahn_64/continued.csv) record separate analyses
of the iterates. The reported speedup uses the original stopping rule.

## Single-snapshot Navier-Stokes flow

Only the first snapshot is available during inversion. To measure prediction
error, the numerical solver evolves the recovered initial field to the time
of the withheld second snapshot.

```bash
python reproduce/experiments/navier_stokes_withheld_t2.py
python reproduce/experiments/navier_stokes_baselines.py --check
python reproduce/experiments/navier_stokes_baselines.py
```

The first command evaluates D-IPG, one-shot inversion and FNO. The second
checks the inputs and a frozen reconstruction on CPU. The last command
requires CUDA. It trains four DeepONet candidates for 12 epochs, continues
each to 60 epochs and extends the LM sweep to nine damping values. The
validation split determines the model and damping used for the 80 test cases.

The [archived comparison](results/navier_stokes_withheld/all_methods_summary.csv)
lists state and prediction errors separately. New results appear in
`runs/navier_stokes_withheld/validation_extension_60epochs/`. The combined
table uses the archived per-case values for the original methods.

## Three-dimensional Navier-Stokes flow

The [3D guide](experiments/ns3d/README.md) covers training, checkpoint evaluation
and prediction at a withheld time on the 64³ and 128³ grids. The independent
flow calculation uses 15 selected windows at 128³.
