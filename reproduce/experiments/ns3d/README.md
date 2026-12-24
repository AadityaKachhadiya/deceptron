# Three-dimensional Navier-Stokes inversion

Each resolution uses 46 overlapping windows from each of three held-out
trajectories. The 138 windows share frames within each trajectory.
Both experiments infer the initial field from a later noisy velocity field
over the full volume. At 64³, the replay restores the saved noisy planes
at their original locations and regenerates the noise elsewhere.

The [64³](../../results/ns3d/replay/64/comparison_with_original.csv) and
[128³](../../results/ns3d/replay/128/comparison_with_original.csv) tables pair the original measurements
with a checkpoint replay. Use the original time column for the reported speedups.
Timing depends on the hardware and software environment.

## Prepare the test frames

Start in the repository root with a CUDA-enabled installation of PyTorch.
Run the following commands in the same shell.

```bash
cd reproduce/experiments/ns3d
python -m pip install -r requirements.txt
python test_scripts.py -v
```

The [TIDE decay_saffman_v2 dataset](https://huggingface.co/datasets/ydai17/TIDE-decay_saffman_v2)
stores velocity fields on a 256³ grid. The preparation script reads the frames
in the test windows and resamples them in Fourier space. The native fields
remain at the data source. To read an existing local Zarr group, add
`--source /path/to/group` to the corresponding command.

```bash
python prepare.py --resolution 64 --protocol ../../data/ns3d/64/frozen_test_protocol.json \
  --revision 78434ca3a257ffc03f21b8a61cfd0c2f2029ef0e --output-dir runs/cache64
python prepare.py --resolution 128 --protocol ../../data/ns3d/128/frozen_test_protocol_128.json \
  --output-dir runs/cache128
```

## Train from the development trajectories

Training and evaluation are independent. To use the supplied checkpoints,
skip to the next section. Run each training command in its own process.

```bash
python train64.py --output runs/train64
python train128.py --output runs/train128
```

Each command prepares 138 training and 46 validation windows, then fits
the forward surrogate, the reverse maps with and without JCP, FNO and DeepONet.
The development split uses trajectories 7, 3 and 2 for training and trajectory 0
for validation. The programs cache 200 velocity frames at each resolution.
Allow about 4.7 GiB for the 128³ frame cache alone. Model checkpoints and
training histories are written under the chosen output directory.

Use `--prepare-only` to build the development cache without starting training,
or `--source /path/to/group` to supply the native Zarr group locally.
The evaluation commands below check the hashes of the archived weights.
A new training run produces its own weights and training histories.

## Evaluate the checkpoints

Start with one window at 64³. Omit `--cases 1` to run all windows.
Choose a fresh output directory for each run.

```bash
python evaluate.py --resolution 64 --data-root runs/cache64 --checkpoint-dir ../../data/ns3d/64 \
  --protocol ../../data/ns3d/64/frozen_test_protocol.json --observations ../../data/ns3d/64/test_observations.npz \
  --observation-protocol ../../data/ns3d/64/observation_protocol.json --cases 1 \
  --methods dipg lm --output-dir runs/check64
```

At 128³, the following command also saves the initial fields needed for
the [15 selected windows](../../results/ns3d/rollout_results/fixed_window_selection.csv).
Omit `--rollout-inputs` if you only need reconstruction metrics.

```bash
python evaluate.py --resolution 128 --data-root runs/cache128 --checkpoint-dir ../../data/ns3d/128 \
  --protocol ../../data/ns3d/128/frozen_test_protocol_128.json --methods dipg dipg-minus lm identity one-shot fno deeponet \
  --rollout-inputs --output-dir runs/full128
```

## Evolve the reconstructed fields

```bash
python rollout.py --fields runs/full128/rollout_*.npz --output-dir runs/flow128 --step-check
```

The flow solver advances each initial condition to the withheld time.
Advancing the true initial field gives a reference for the numerical error.
The step check tests sensitivity to the time discretization. Compare the
resolved fields with the corresponding columns in the [archived comparison](../../results/ns3d/rollout_results/paired_rollout_comparison.csv).
That table also reports full-grid errors separately.
