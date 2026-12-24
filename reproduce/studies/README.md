# Extended experiments

To check the archived comparisons, run the following command from the repository root.
It uses only the Python standard library and requires no downloads.

```bash
python reproduce/studies/verify.py
```

The script verifies the profile inputs and ten flow checkpoints, checks both Darcy
bounds case by case, and calculates speedups and prediction errors from the saved
measurements. The instructions below describe how to run the experiments that
use these inputs.

## Which results to use

| Question | Files |
| --- | --- |
| How was LM damping selected? | [Validation sweeps and test results](lm/archive/) for each benchmark |
| How quickly does each solver reduce the measurement residual? | [First hitting times and summary](profiles/archive/) |
| How close are the learned corrections to Gauss-Newton? | [Darcy direction comparisons](darcy/archive/) |
| How does recovery change at higher resolution? | [Allen-Cahn training and basin analysis at 64²](allen_cahn_64/) |
| Does the recovered flow predict a later state? | [Single-snapshot 2D results](ns2d/) and [3D flow calculations](ns3d/README.md) |

The [original results](../results/) record the settings used in the initial benchmark runs.
For comparisons with validation-selected LM, use the test files in
[the LM archive](lm/archive/). The advection-diffusion comparison pairs the solvers
on the same test inputs. The 32² Allen-Cahn comparison includes the solve times
used to estimate when the savings cover training.

## Performance profiles

With the [benchmark dependencies](../README.md#installation) installed and a CUDA device available, run

```bash
python reproduce/studies/profiles/replay_profiles.py
```

The script checks the frozen inputs before timing the solvers. Each benchmark
has its own model, test data, solver definitions and settings under
[assets](profiles/assets/). New measurements go to `profiles/results/`.
The first hit is the first accepted iterate with a measurement residual at most
30% of its initial value. A solver can reach this threshold and still recover
the state poorly. Use the separate reconstruction tables to compare state errors.

## Darcy direction bounds

```bash
python reproduce/studies/darcy/bounds.py
```

The script evaluates the forward and reverse Jacobians at each of the 80 true
fields and their predicted measurements. It projects the residual onto the
range of the forward Jacobian for the in-range bound and uses the entire
residual for the second bound. Compare the output in `runs/darcy_bounds/`
with [the archived case values](darcy/archive/per_case_linear_bounds.csv).
The two reverse maps use the same forward model.

## Allen-Cahn at 64²

[The training notebook](allen_cahn_64/train.ipynb) covers data generation,
training and the initial solver comparisons. The [paired test summary](allen_cahn_64/test_summary.csv)
reports measurement hits and successful state recoveries separately. Both
solvers reached the target on 80 cases. D-IPG recovered 75 initial fields
and LM recovered none. The [basin traces](allen_cahn_64/basin_traces.csv)
and [continued iterations](allen_cahn_64/continued.csv) record separate analyses
of the iterates. The reported speedup uses the original stopping rule.

## Single-snapshot Navier-Stokes flow

The [withheld-time script](../experiments/navier_stokes_withheld_t2.py)
covers the iterative, one-shot and FNO comparisons. The
[expanded table](ns2d/all_methods_summary.csv) also includes DeepONet and tuned LM.
Their validation records and summary measurements are archived here.
The initial-state column measures reconstruction. The withheld-time column
measures prediction after evolving the reconstruction to a later time.

For the 64³ and 128³ experiments, see the [3D reproduction guide](ns3d/README.md).
