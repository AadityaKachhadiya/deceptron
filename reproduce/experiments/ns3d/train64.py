"""Train the 64³ velocity models on the frozen TIDE split."""

import json
import time
import argparse
from pathlib import Path
import numpy as np
import torch
from scipy.signal import resample

DATA = Path(__file__).resolve().parents[2] / "data/ns3d"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", help="Local TIDE Zarr group")
parser.add_argument("--output", type=Path, default=Path("runs/train64"))
parser.add_argument(
    "--prepare-only",
    action="store_true",
    help="Cache the training and validation frames, then exit",
)
args = parser.parse_args()
if not args.prepare_only and not torch.cuda.is_available():
    parser.error("Training requires CUDA.")
args.output.mkdir(parents=True, exist_ok=True)
revision = json.loads((DATA / "128/frozen_test_protocol_128.json").read_text())[
    "dataset_revision"
]
url = f"https://huggingface.co/datasets/ydai17/TIDE-decay_saffman_v2/resolve/{revision}"
import zarr

group = zarr.open_group(args.source or url, mode="r")
velocity = group["u"]
times = np.asarray(group["t"][:])
if velocity.shape != (400, 3, 256, 256, 256) or times.shape != (400,):
    raise ValueError(
        "Expected the native TIDE Saffman velocity fields and frame times."
    )
metadata = args.output / "source.json"
source = {
    "revision": revision,
    "source": str(Path(args.source).resolve()) if args.source else url,
}
if metadata.exists() and json.loads(metadata.read_text()) != source:
    raise ValueError("Choose a fresh output directory for a different data source.")
metadata.write_text(json.dumps(source, indent=2))

GRID_SIZE = 64


def coarsen_velocity(field, size=GRID_SIZE):
    """Resample the three spatial axes of a periodic velocity field."""
    result = field
    for axis in (1, 2, 3):
        result = resample(result, size, axis=axis)
    return np.ascontiguousarray(result, dtype=np.float32)


CACHE_DIR = args.output
protocol_path = CACHE_DIR / "observation_protocol.json"
protocol = json.loads((DATA / "64/observation_protocol.json").read_text())
protocol_path.write_text(json.dumps(protocol, indent=2))
candidate_windows = {
    k: {int(seed): np.array(ids, dtype=np.int64) for seed, ids in split.items()}
    for k, split in protocol["windows"].items()
}
nominal_dt = protocol["nominal_gap"]
plane_indices = np.asarray(protocol["observation"]["plane_indices"])

# Only frames used by the training windows.
train_frame_ids = sorted(
    {
        int(frame_id)
        for windows in candidate_windows["train"].values()
        for frame_id in windows.ravel()
    }
)


def cached_frame_path(frame_id):
    return CACHE_DIR / f"velocity_{frame_id:04d}.npy"


missing = [i for i in train_frame_ids if not cached_frame_path(i).exists()]
print(f"Training frames: {len(train_frame_ids)} | To download: {len(missing)}")

started = time.perf_counter()

for count, frame_id in enumerate(missing, start=1):
    frame = coarsen_velocity(velocity[frame_id], GRID_SIZE)
    assert frame.shape == (3, GRID_SIZE, GRID_SIZE, GRID_SIZE)
    assert np.isfinite(frame).all() and np.any(frame), f"Invalid frame {frame_id}"

    path = cached_frame_path(frame_id)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, frame, allow_pickle=False)
    temporary.replace(path)

    if count == 1 or count % 10 == 0 or count == len(missing):
        print(
            f"Cached {count}/{len(missing)} new frames | "
            f"{(time.perf_counter() - started) / 60:.1f} min elapsed",
            flush=True,
        )

# Estimate one sensor noise scale per velocity component using clean
# training measurements at t1. Count each observed frame once.
training_t1_ids = sorted(
    {
        int(frame_id)
        for windows in candidate_windows["train"].values()
        for frame_id in windows[:, 1]
    }
)
component_sum = np.zeros(3, dtype=np.float64)
component_sq_sum = np.zeros(3, dtype=np.float64)
n_values = 0

for frame_id in training_t1_ids:
    field = np.load(cached_frame_path(frame_id), allow_pickle=False)
    observed = np.take(field, plane_indices, axis=1).reshape(3, -1)
    observed = observed.astype(np.float64)
    component_sum += observed.sum(axis=1)
    component_sq_sum += (observed**2).sum(axis=1)
    n_values += observed.shape[1]

training_plane_std = np.sqrt(
    component_sq_sum / n_values - (component_sum / n_values) ** 2
)
assert np.isfinite(training_plane_std).all() and np.all(training_plane_std > 0)

protocol = json.loads(protocol_path.read_text())
noise_fraction = protocol["observation"]["noise_std_fraction_of_training_plane_std"]
noise_std = noise_fraction * training_plane_std

protocol["observation"]["training_plane_std"] = training_plane_std.tolist()
protocol["observation"]["noise_std_by_component"] = noise_std.tolist()
protocol_path.write_text(json.dumps(protocol, indent=2))

print("\nTraining cache complete:", len(train_frame_ids), "frames")
print("Training t1 frames used for calibration:", len(training_t1_ids))
print("Training plane std by component:", training_plane_std.tolist())
print("Noise std by component:", noise_std.tolist())
print("Saved:", protocol_path)

protocol = json.loads(protocol_path.read_text())
obs_cfg = protocol["observation"]

sensor_noise_std = np.asarray(
    obs_cfg["noise_std_by_component"], dtype=np.float32
).reshape(3, 1, 1, 1)
sensor_planes = np.asarray(obs_cfg["plane_indices"], dtype=int)
sensor_noise_seed = int(obs_cfg["noise_seed"])


def observe_planes(field, t1_frame_id):
    """Return the clean and noisy velocity planes for one observation."""
    clean = np.take(field, sensor_planes, axis=1)
    rng = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([sensor_noise_seed, int(t1_frame_id)]))
    )
    noise = rng.standard_normal(clean.shape, dtype=np.float32) * sensor_noise_std
    return clean, clean + noise


train_case_seeds = []
train_triplets = []
train_clean_planes = []
train_noisy_planes = []

for seed, windows in candidate_windows["train"].items():
    for triplet in windows:
        t1_frame_id = int(triplet[1])
        field = np.load(cached_frame_path(t1_frame_id), allow_pickle=False)
        clean, noisy = observe_planes(field, t1_frame_id)

        train_case_seeds.append(seed)
        train_triplets.append(triplet)
        train_clean_planes.append(clean)
        train_noisy_planes.append(noisy)

train_triplets = np.asarray(train_triplets, dtype=np.int64)
train_clean_planes = np.stack(train_clean_planes)
train_noisy_planes = np.stack(train_noisy_planes)

# Save both observation times relative to the initial state.
frame_times = times[train_triplets].astype(np.float64)
time_offsets = frame_times[:, 1:] - frame_times[:, :1]

assert train_noisy_planes.shape == (len(train_triplets), 3, 2, GRID_SIZE, GRID_SIZE)

first_t1 = int(train_triplets[0, 1])
first_field = np.load(cached_frame_path(first_t1), allow_pickle=False)
_, repeated = observe_planes(first_field, first_t1)
np.testing.assert_array_equal(repeated, train_noisy_planes[0])

train_observation_path = CACHE_DIR / "train_observations.npz"
np.savez_compressed(
    train_observation_path,
    trajectory_seed=np.asarray(train_case_seeds, dtype=np.int64),
    frame_ids=train_triplets,
    times=frame_times,
    time_offsets_from_t0=time_offsets,
    noisy_planes=train_noisy_planes,
)

realized_noise_rms = np.sqrt(
    np.mean((train_noisy_planes - train_clean_planes) ** 2, axis=(0, 2, 3, 4))
)

print("Saved observation shape:", train_noisy_planes.shape)
print("Realized noise RMS by component:", realized_noise_rms.tolist())
print("Regenerated first observation: identical")
print("Saved:", train_observation_path)

val_cases = [
    (int(seed), triplet)
    for seed, windows in candidate_windows["val"].items()
    for triplet in windows
]
val_triplets = np.asarray([triplet for _, triplet in val_cases], dtype=np.int64)
val_frame_ids = sorted({int(i) for i in val_triplets.ravel()})
assert not set(val_frame_ids).intersection(train_frame_ids)

missing_val = [i for i in val_frame_ids if not cached_frame_path(i).exists()]
print(f"Validation frames: {len(val_frame_ids)} | To download: {len(missing_val)}")

started = time.perf_counter()

for count, frame_id in enumerate(missing_val, start=1):
    field = coarsen_velocity(velocity[frame_id], GRID_SIZE)
    assert field.shape == (3, GRID_SIZE, GRID_SIZE, GRID_SIZE)
    assert np.isfinite(field).all() and np.any(field), f"Invalid frame {frame_id}"

    path = cached_frame_path(frame_id)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, field, allow_pickle=False)
    temporary.replace(path)

    if count == 1 or count % 10 == 0 or count == len(missing_val):
        print(
            f"Cached {count}/{len(missing_val)} new frames | "
            f"{(time.perf_counter() - started) / 60:.1f} min elapsed",
            flush=True,
        )

val_noisy_planes = []
persistence_errors = []

for _, (i0, i1, i2) in val_cases:
    x0, x1, x2 = [
        np.load(cached_frame_path(int(i)), allow_pickle=False) for i in (i0, i1, i2)
    ]
    _, noisy = observe_planes(x1, int(i1))
    val_noisy_planes.append(noisy)

    # Relative velocity RMSE over the full volume, equivalent to relative L2.
    persistence_errors.append(
        [
            np.linalg.norm(x0 - x1) / np.linalg.norm(x1),
            np.linalg.norm(x0 - x2) / np.linalg.norm(x2),
        ]
    )

val_noisy_planes = np.stack(val_noisy_planes)
val_times = times[val_triplets].astype(np.float64)
mean_persistence_error = np.asarray(persistence_errors).mean(axis=0)

validation_observation_path = CACHE_DIR / "val_observations.npz"
np.savez_compressed(
    validation_observation_path,
    trajectory_seed=np.asarray([seed for seed, _ in val_cases], dtype=np.int64),
    frame_ids=val_triplets,
    times=val_times,
    time_offsets_from_t0=val_times[:, 1:] - val_times[:, :1],
    noisy_planes=val_noisy_planes,
)

print("\nValidation observations:", val_noisy_planes.shape)
print(f"Persistence mean relative velocity RMSE at t1: {mean_persistence_error[0]:.6f}")
print(f"Persistence mean relative velocity RMSE at t2: {mean_persistence_error[1]:.6f}")
print("Saved:", validation_observation_path)

if args.prepare_only:
    raise SystemExit(0)
from torch import nn
from torch.utils.data import Dataset, DataLoader


device = torch.device("cuda")
torch.manual_seed(7)

# A single velocity scale from training data, shared by all components.
velocity_scale = float(np.sqrt(np.mean(training_plane_std**2)))


# Forward surrogate
class ForwardCases(Dataset):
    def __init__(self, case_file):
        with np.load(case_file, allow_pickle=False) as cases:
            self.ids = cases["frame_ids"]
            self.offsets = cases["time_offsets_from_t0"]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        i0, i1, i2 = self.ids[index]
        fields = [
            np.load(cached_frame_path(int(i)), allow_pickle=False) for i in (i0, i1, i2)
        ]
        x0 = torch.from_numpy(fields[0]) / velocity_scale
        target = torch.from_numpy(np.stack(fields[1:])) / velocity_scale
        offsets = torch.tensor(
            self.offsets[index] / nominal_dt - np.array([1.0, 2.0]),
            dtype=torch.float32,
        )
        return x0, offsets, target


class ForwardSurrogate(nn.Module):
    def __init__(self, width=12):
        super().__init__()
        self.lift = nn.Conv3d(5, width, 1)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv3d(width, width, 3, padding=1, padding_mode="circular"),
                    nn.GELU(),
                    nn.Conv3d(width, width, 3, padding=1, padding_mode="circular"),
                )
                for _ in range(3)
            ]
        )
        self.head = nn.Conv3d(width, 6, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x0, offsets):
        lag_channels = offsets[:, :, None, None, None].expand(-1, -1, *x0.shape[-3:])
        h = self.lift(torch.cat((x0, lag_channels), dim=1))
        for block in self.blocks:
            h = h + block(h)
        correction = self.head(h).reshape(x0.shape[0], 2, 3, *x0.shape[-3:])
        return x0[:, None] + correction


train_loader = DataLoader(
    ForwardCases(train_observation_path),
    batch_size=2,
    shuffle=True,
    pin_memory=True,
    generator=torch.Generator().manual_seed(7),
)
val_loader = DataLoader(
    ForwardCases(validation_observation_path),
    batch_size=2,
    shuffle=False,
    pin_memory=True,
)

forward_model = ForwardSurrogate().to(device)
optimizer = torch.optim.AdamW(forward_model.parameters(), lr=1e-3)
scaler = torch.amp.GradScaler("cuda")
plane_ids_gpu = torch.as_tensor(plane_indices, dtype=torch.long, device=device)
forward_checkpoint = CACHE_DIR / "forward_surrogate_64.pt"


@torch.no_grad()
def validate_forward(model):
    model.eval()
    volume_errors = []
    plane_errors = []

    for x0, offsets, target in val_loader:
        x0, offsets, target = (
            value.to(device, non_blocking=True) for value in (x0, offsets, target)
        )
        prediction = model(x0, offsets)
        difference = prediction - target

        relative_error = difference.flatten(2).norm(dim=2) / target.flatten(2).norm(
            dim=2
        ).clamp_min(1e-12)
        volume_errors.append(relative_error.cpu())

        # Absolute RMSE at t1 against the clean validation planes.
        plane_difference = difference[:, 0].index_select(2, plane_ids_gpu)
        plane_rmse = plane_difference.flatten(1).square().mean(1).sqrt()
        plane_errors.append(plane_rmse.cpu() * velocity_scale)

    rel_t1, rel_t2 = torch.cat(volume_errors).mean(0).tolist()
    return rel_t1, rel_t2, torch.cat(plane_errors).mean().item()


best = float("inf")
for epoch in range(1, 13):
    forward_model.train()
    for x0, offsets, target in train_loader:
        x0, offsets, target = (
            value.to(device, non_blocking=True) for value in (x0, offsets, target)
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            prediction = forward_model(x0, offsets)
        loss = (prediction.float() - target).square().mean()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    rel_t1, rel_t2, plane_rmse = validate_forward(forward_model)
    score = (rel_t1 + rel_t2) / 2
    if score < best:
        best = score
        torch.save(
            {
                "state_dict": forward_model.state_dict(),
                "width": 12,
                "epoch": epoch,
                "velocity_scale": velocity_scale,
                "nominal_dt": float(nominal_dt),
                "val_relative_rmse": [rel_t1, rel_t2],
                "val_clean_plane_rmse": plane_rmse,
            },
            forward_checkpoint,
        )
        best_line = (epoch, rel_t1, rel_t2, plane_rmse)

    print(
        f"Epoch {epoch:02d} | volume relative RMSE: "
        f"t1={rel_t1:.4f}, t2={rel_t2:.4f} | "
        f"clean-plane RMSE: {plane_rmse:.4f}",
        flush=True,
    )

print("\nBest epoch, t1 relative RMSE, t2 relative RMSE, clean-plane RMSE:", best_line)
print("Persistence t1 and t2:", mean_persistence_error.tolist())
print("Saved:", forward_checkpoint)

from torch.nn import functional as F

forward_state = torch.load(forward_checkpoint, map_location=device, weights_only=True)
forward_model.load_state_dict(forward_state["state_dict"])
forward_model.eval().requires_grad_(False)

torch.manual_seed(8)


# Reverse map
class ReverseSurrogate(nn.Module):
    def __init__(self, width=12):
        super().__init__()
        self.lift = nn.Conv3d(8, width, 1)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv3d(width, width, 3, padding=1, padding_mode="circular"),
                    nn.GELU(),
                    nn.Conv3d(width, width, 3, padding=1, padding_mode="circular"),
                )
                for _ in range(3)
            ]
        )
        self.head = nn.Conv3d(width, 3, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, snapshots, offsets):
        fields = snapshots.flatten(1, 2)
        lag_channels = offsets[:, :, None, None, None].expand(
            -1, -1, *fields.shape[-3:]
        )
        h = self.lift(torch.cat((fields, lag_channels), dim=1))
        for block in self.blocks:
            h = h + block(h)
        return snapshots[:, 0] + self.head(h)


def complete_observation(initial_guess, offsets, noisy_planes_normalized):
    """Insert the observed t1 planes into the predicted t1 and t2 pair."""
    completed = forward_model(initial_guess, offsets).clone()
    completed[:, 0].index_copy_(2, plane_ids_gpu, noisy_planes_normalized)
    return completed


# Verify that the cached observations are ordered exactly like the val loader.
with np.load(validation_observation_path, allow_pickle=False) as saved_val:
    np.testing.assert_array_equal(saved_val["frame_ids"], val_loader.dataset.ids)
    val_planes_normalized = (
        torch.from_numpy(saved_val["noisy_planes"]).to(device) / velocity_scale
    )

reverse_model = ReverseSurrogate().to(device)
reverse_epochs = 12
reverse_optimizer = torch.optim.Adam(
    reverse_model.parameters(), lr=1e-3, weight_decay=1e-6
)
reverse_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    reverse_optimizer, T_max=reverse_epochs
)
reverse_scaler = torch.amp.GradScaler("cuda")
reverse_checkpoint = CACHE_DIR / "reverse_pretrained_64.pt"


@torch.no_grad()
def validate_reverse(model):
    model.eval()
    full_errors, partial_errors = [], []
    cursor = 0

    for x0, offsets, snapshots in val_loader:
        x0, offsets, snapshots = (
            tensor.to(device, non_blocking=True) for tensor in (x0, offsets, snapshots)
        )
        batch_size = x0.shape[0]
        observed = val_planes_normalized[cursor : cursor + batch_size]
        cursor += batch_size

        full_recovery = model(snapshots, offsets)
        completed = complete_observation(torch.zeros_like(x0), offsets, observed)
        partial_recovery = model(completed, offsets)

        denominator = x0.flatten(1).norm(dim=1).clamp_min(1e-12)
        full_errors.append(
            ((full_recovery - x0).flatten(1).norm(dim=1) / denominator).cpu()
        )
        partial_errors.append(
            ((partial_recovery - x0).flatten(1).norm(dim=1) / denominator).cpu()
        )

    assert cursor == len(val_planes_normalized)
    return (
        torch.cat(full_errors).mean().item(),
        torch.cat(partial_errors).mean().item(),
    )


best_full = float("inf")
best_reverse = None

for epoch in range(1, reverse_epochs + 1):
    reverse_model.train()

    for x0, offsets, snapshots in train_loader:
        x0, offsets, snapshots = (
            tensor.to(device, non_blocking=True) for tensor in (x0, offsets, snapshots)
        )
        reverse_optimizer.zero_grad(set_to_none=True)
        perturbed = snapshots + 0.01 * torch.randn_like(snapshots)

        with torch.autocast(device_type="cuda", dtype=torch.float16):
            recovered = reverse_model(snapshots, offsets)
            cycled = forward_model(reverse_model(perturbed, offsets), offsets)

        reconstruction_loss = F.mse_loss(recovered.float(), x0)
        cycle_loss = F.mse_loss(cycled.float(), perturbed)
        loss = reconstruction_loss + 0.05 * cycle_loss

        reverse_scaler.scale(loss).backward()
        reverse_scaler.unscale_(reverse_optimizer)
        nn.utils.clip_grad_norm_(reverse_model.parameters(), 5.0)
        reverse_scaler.step(reverse_optimizer)
        reverse_scaler.update()

    reverse_scheduler.step()
    full_error, partial_error = validate_reverse(reverse_model)

    # Choose by complete-input validation recovery. Log the two-plane
    # result separately for the feasibility check.
    if full_error < best_full:
        best_full = full_error
        best_reverse = (epoch, full_error, partial_error)
        torch.save(
            {
                "state_dict": reverse_model.state_dict(),
                "width": 12,
                "epoch": epoch,
                "val_full_relative_rmse": full_error,
                "val_two_plane_relative_rmse": partial_error,
            },
            reverse_checkpoint,
        )

    print(
        f"Epoch {epoch:02d} | full-input state error: {full_error:.4f} | "
        f"two-plane one-shot state error: {partial_error:.4f}",
        flush=True,
    )

assert best_reverse is not None
print("\nBest epoch, full-input error, two-plane one-shot error:", best_reverse)
print("Saved:", reverse_checkpoint)

import pandas as pd

reverse_state = torch.load(reverse_checkpoint, map_location=device, weights_only=True)
reverse_model.load_state_dict(reverse_state["state_dict"])
reverse_model.eval().requires_grad_(False)

rho = 0.4
alpha0 = 1.6
armijo_c = 1e-4
max_iterations = 16
max_backtracks = 8

off_plane_ids = torch.as_tensor(
    np.flatnonzero(~np.isin(np.arange(GRID_SIZE), plane_indices)),
    dtype=torch.long,
    device=device,
)


def predict_planes(state, offsets):
    return forward_model(state, offsets)[:, 0].index_select(2, plane_ids_gpu)


def solve_two_plane_dipg(initial_guess, offsets, observed):
    x = initial_guess.detach()
    accepted_steps = 0

    for _ in range(max_iterations):
        x_req = x.detach().requires_grad_(True)
        prediction = forward_model(x_req, offsets)
        residual = prediction[:, 0].index_select(2, plane_ids_gpu) - observed
        objective = 0.5 * residual.square().mean()
        (gradient,) = torch.autograd.grad(objective, x_req)

        with torch.no_grad():
            alpha = alpha0
            for _ in range(max_backtracks + 1):
                corrected = prediction.detach().clone()
                corrected_planes = observed + (1.0 - alpha) * residual
                corrected[:, 0].index_copy_(2, plane_ids_gpu, corrected_planes)

                proposal = reverse_model(corrected, offsets)
                direction = proposal - x
                trial = x + rho * direction

                trial_residual = predict_planes(trial, offsets) - observed
                trial_objective = 0.5 * trial_residual.square().mean()
                threshold = objective + armijo_c * rho * (gradient * direction).sum()

                if trial_objective <= threshold:
                    x = trial
                    accepted_steps += 1
                    break
                alpha *= 0.5
            else:
                break

    return x.detach(), accepted_steps


def relative_error(estimate, reference):
    return ((estimate - reference).norm() / reference.norm().clamp_min(1e-12)).item()


pilot_ids = np.linspace(0, len(val_loader.dataset) - 1, 8, dtype=int)
import copy
from torch.func import jvp


def check_jcp_backward():
    candidate = copy.deepcopy(reverse_model).train().requires_grad_(True)
    forward_model.eval().requires_grad_(False)

    x0, offsets, _ = train_loader.dataset[0]
    x0 = x0.unsqueeze(0).to(device)
    offsets = offsets.unsqueeze(0).to(device)

    torch.manual_seed(10)
    probe = torch.empty_like(x0).bernoulli_(0.5).mul_(2).sub_(1)

    torch.cuda.reset_peak_memory_stats()

    with torch.no_grad():
        snapshots, forwarded_probe = jvp(
            lambda state: forward_model(state, offsets), (x0,), (probe,)
        )

    _, recovered_probe = jvp(
        lambda measurement: candidate(measurement, offsets),
        (snapshots.detach(),),
        (forwarded_probe.detach(),),
    )
    jcp = (recovered_probe - probe).square().mean()
    jcp.backward()

    gradients = [p.grad for p in candidate.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all().item() for g in gradients)
    grad_norm = torch.stack([g.norm() for g in gradients]).norm().item()
    assert grad_norm > 0, "JCP produced a zero reverse gradient."

    print(f"One-probe JCP loss: {jcp.item():.6f}")
    print(f"Reverse gradient norm: {grad_norm:.6g}")
    print(
        f"Peak allocated GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
    )


check_jcp_backward()

noise_scale = (
    torch.as_tensor(
        sensor_noise_std.reshape(1, 3, 1, 1, 1),
        dtype=torch.float32,
        device=device,
    )
    / velocity_scale
)


# Jacobian composition penalty
FINETUNE_EPOCHS = 4
JCP_WEIGHT = 0.001

initial_reverse = torch.load(reverse_checkpoint, map_location="cpu", weights_only=True)
forward_model.eval().requires_grad_(False)


def composition_loss(candidate, state, offsets, probe):
    with torch.no_grad():
        predicted, forward_action = jvp(
            lambda z: forward_model(z, offsets), (state,), (probe,)
        )

    _, reverse_action = jvp(
        lambda y: candidate(y, offsets),
        (predicted.detach(),),
        (forward_action.detach(),),
    )
    return (reverse_action - probe).square().mean()


@torch.no_grad()
def fixed_validation_rjcp(candidate):
    candidate.eval()
    generator = torch.Generator(device=device).manual_seed(202)
    values = []

    for index in map(int, pilot_ids):
        x, offsets, _ = val_loader.dataset[index]
        x = x.unsqueeze(0).to(device)
        offsets = offsets.unsqueeze(0).to(device)
        probe = torch.empty_like(x).bernoulli_(0.5, generator=generator)
        probe = 2 * probe - 1
        values.append(composition_loss(candidate, x, offsets, probe).item())

    return float(np.mean(values))


def finetune_reverse(use_jcp):
    label = "plus_jcp" if use_jcp else "minus_jcp"
    candidate = ReverseSurrogate(width=initial_reverse["width"]).to(device)
    candidate.load_state_dict(initial_reverse["state_dict"])

    loader = DataLoader(
        train_loader.dataset,
        batch_size=2,
        shuffle=True,
        pin_memory=True,
        generator=torch.Generator().manual_seed(11),
    )
    cycle_rng = torch.Generator(device=device).manual_seed(12)
    probe_rng = torch.Generator(device=device).manual_seed(13)
    optimizer = torch.optim.Adam(candidate.parameters(), lr=5e-4, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=FINETUNE_EPOCHS
    )
    scaler = torch.amp.GradScaler("cuda")

    print(
        f"\n{label} | initial validation RJCP: {fixed_validation_rjcp(candidate):.6f}",
        flush=True,
    )

    for epoch in range(1, FINETUNE_EPOCHS + 1):
        candidate.train()
        for x, offsets, snapshots in loader:
            x, offsets, snapshots = (
                tensor.to(device, non_blocking=True)
                for tensor in (x, offsets, snapshots)
            )
            optimizer.zero_grad(set_to_none=True)

            noise = torch.randn(
                snapshots.shape,
                dtype=snapshots.dtype,
                device=device,
                generator=cycle_rng,
            )
            perturbed = snapshots + 0.01 * noise

            with torch.autocast(device_type="cuda", dtype=torch.float16):
                recovered = candidate(snapshots, offsets)
                cycled = forward_model(candidate(perturbed, offsets), offsets)

            loss = F.mse_loss(recovered.float(), x)
            loss = loss + 0.05 * F.mse_loss(cycled.float(), perturbed)

            if use_jcp:
                # Evaluate the composition at a reconstructed state,
                # with the state held fixed for the probe calculation.
                with torch.no_grad():
                    probe_state = candidate(snapshots[:1], offsets[:1])
                    probe = torch.empty_like(probe_state).bernoulli_(
                        0.5, generator=probe_rng
                    )
                    probe = 2 * probe - 1
                loss = loss + JCP_WEIGHT * composition_loss(
                    candidate, probe_state, offsets[:1], probe
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(candidate.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()

        scheduler.step()
        val_full, _ = validate_reverse(candidate)
        val_rjcp = fixed_validation_rjcp(candidate)
        print(
            f"{label} | epoch {epoch:02d} | "
            f"full-input val error: {val_full:.6f} | "
            f"val RJCP: {val_rjcp:.6f}",
            flush=True,
        )

    checkpoint_path = CACHE_DIR / f"reverse_{label}_64.pt"
    torch.save(
        {
            "state_dict": candidate.state_dict(),
            "width": initial_reverse["width"],
            "epochs": FINETUNE_EPOCHS,
            "jcp_weight": JCP_WEIGHT if use_jcp else 0.0,
            "val_full_relative_rmse": val_full,
            "val_rjcp": val_rjcp,
        },
        checkpoint_path,
    )
    return checkpoint_path


minus_jcp_path = finetune_reverse(False)
plus_jcp_path = finetune_reverse(True)
print("\nSaved:", minus_jcp_path)
print("Saved:", plus_jcp_path)

from neuralop.models import FNO


# Fourier neural operator
class FullT1InverseCases(Dataset):
    def __init__(self, observation_path):
        with np.load(observation_path, allow_pickle=False) as cases:
            self.ids = cases["frame_ids"]
            self.offsets = cases["time_offsets_from_t0"]
            self.planes = cases["noisy_planes"]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        i0, i1, _ = map(int, self.ids[index])
        truth = np.load(cached_frame_path(i0), allow_pickle=False)
        clean_t1 = np.load(cached_frame_path(i1), allow_pickle=False)

        rng = np.random.Generator(
            np.random.PCG64(np.random.SeedSequence([sensor_noise_seed, i1, 1]))
        )
        noise = rng.standard_normal(clean_t1.shape, dtype=np.float32)

        observed = torch.from_numpy(clean_t1) / velocity_scale
        observed = observed + torch.from_numpy(noise) * (
            torch.from_numpy(sensor_noise_std.reshape(3, 1, 1, 1)) / velocity_scale
        )
        observed.index_copy_(
            1,
            torch.as_tensor(plane_indices, dtype=torch.long),
            torch.from_numpy(self.planes[index]) / velocity_scale,
        )

        offsets = torch.as_tensor(
            self.offsets[index] / nominal_dt - np.array([1.0, 2.0]),
            dtype=torch.float32,
        )
        lag_channels = offsets[:, None, None, None].expand(2, *observed.shape[1:])
        inputs = torch.cat((observed, lag_channels), dim=0)
        return inputs, torch.from_numpy(truth) / velocity_scale, index


full_train = FullT1InverseCases(train_observation_path)
full_val = FullT1InverseCases(validation_observation_path)
np.testing.assert_array_equal(full_val.ids, val_loader.dataset.ids)

# Check the first observation against the recipe used in the D-IPG pilot.
_, _, snapshots = val_loader.dataset[0]
clean = snapshots[0].unsqueeze(0).to(device)
rng = np.random.Generator(
    np.random.PCG64(
        np.random.SeedSequence([sensor_noise_seed, int(full_val.ids[0, 1]), 1])
    )
)
check_noise = torch.from_numpy(
    rng.standard_normal(tuple(clean.shape), dtype=np.float32)
).to(device)
expected = clean + check_noise * noise_scale
expected.index_copy_(2, plane_ids_gpu, val_planes_normalized[:1])
torch.testing.assert_close(full_val[0][0][:3].to(device), expected[0])
print("Full t1 observation matches the D-IPG recipe.")

torch.manual_seed(9)
full_fno_train = DataLoader(
    full_train,
    batch_size=2,
    shuffle=True,
    pin_memory=True,
    generator=torch.Generator().manual_seed(9),
)
full_fno_val = DataLoader(
    full_val,
    batch_size=2,
    shuffle=False,
    pin_memory=True,
)

full_fno = FNO(
    n_modes=(12, 12, 12),
    hidden_channels=16,
    in_channels=5,
    out_channels=3,
    n_layers=4,
).to(device)
full_fno_optimizer = torch.optim.AdamW(full_fno.parameters(), lr=1e-3)
full_fno_checkpoint = CACHE_DIR / "fno3d_full_t1_64.pt"


def predict_full_fno(inputs):
    return inputs[:, :3] + full_fno(inputs)


@torch.no_grad()
def score_full_fno():
    full_fno.eval()
    rows = []
    for inputs, truth, ids in full_fno_val:
        inputs, truth = inputs.to(device), truth.to(device)
        prediction = predict_full_fno(inputs)
        denominator = truth.flatten(1).norm(dim=1).clamp_min(1e-12)
        fno_error = (prediction - truth).flatten(1).norm(dim=1) / denominator
        copy_error = (inputs[:, :3] - truth).flatten(1).norm(dim=1) / denominator
        rows.extend(
            zip(ids.tolist(), fno_error.cpu().tolist(), copy_error.cpu().tolist())
        )
    return pd.DataFrame(
        rows, columns=["case", "fno_state_error", "copy_t1_state_error"]
    )


best = float("inf")
for epoch in range(1, 13):
    full_fno.train()
    for inputs, truth, _ in full_fno_train:
        inputs, truth = inputs.to(device), truth.to(device)
        full_fno_optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(predict_full_fno(inputs), truth)
        loss.backward()
        full_fno_optimizer.step()

    scores = score_full_fno()
    mean_error = scores["fno_state_error"].mean()
    if mean_error < best:
        best = mean_error
        best_epoch = epoch
        best_full_fno_scores = scores.copy()
        torch.save(full_fno.state_dict(), full_fno_checkpoint)

    print(
        f"Epoch {epoch:02d} | FNO validation state error: {mean_error:.5f}", flush=True
    )

best_full_fno_scores.to_csv(CACHE_DIR / "fno_full_t1_validation.csv", index=False)
print("\nBest FNO epoch:", best_epoch)
print("All 46 validation windows:")
print(best_full_fno_scores.drop(columns="case").mean())
print("\nSame eight pilot windows:")
print(
    best_full_fno_scores.loc[best_full_fno_scores["case"].isin(pilot_ids)]
    .drop(columns="case")
    .mean()
)
print("Saved:", full_fno_checkpoint)

import gc

FNO_SWEEP_EPOCHS = 12
fno_sweep_dir = CACHE_DIR / "fno_full_t1_sweep"
fno_sweep_dir.mkdir(exist_ok=True)

fno_trials = [
    {"trial": "wider", "width": 24, "modes": 12, "lr": 1e-3},
    {"trial": "more_modes", "width": 16, "modes": 16, "lr": 1e-3},
    {"trial": "lower_lr", "width": 16, "modes": 12, "lr": 3e-4},
]

# Keep the original pilot as an eligible configuration.
fno_sweep_rows = [
    {
        "trial": "original",
        "width": 16,
        "modes": 12,
        "lr": 1e-3,
        "best_epoch": int(best_epoch),
        "val_state_error": float(best_full_fno_scores["fno_state_error"].mean()),
        "parameters": sum(p.numel() for p in full_fno.parameters()),
        "wall_time_s": None,
        "checkpoint": str(full_fno_checkpoint),
        "status": "complete",
    }
]


@torch.no_grad()
def fno_validation_error(model):
    model.eval()
    errors = []
    for inputs, truth, _ in full_fno_val:
        inputs, truth = inputs.to(device), truth.to(device)
        prediction = inputs[:, :3] + model(inputs)
        numerator = (prediction - truth).flatten(1).norm(dim=1)
        denominator = truth.flatten(1).norm(dim=1).clamp_min(1e-12)
        errors.append((numerator / denominator).cpu())
    return torch.cat(errors).mean().item()


def run_fno_trial(trial, checkpoint_path):
    torch.manual_seed(9)
    loader = DataLoader(
        full_train,
        batch_size=2,
        shuffle=True,
        pin_memory=True,
        generator=torch.Generator().manual_seed(9),
    )

    model = FNO(
        n_modes=(trial["modes"],) * 3,
        hidden_channels=trial["width"],
        in_channels=5,
        out_channels=3,
        n_layers=4,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=trial["lr"])
    parameter_count = sum(p.numel() for p in model.parameters())

    best_error = float("inf")
    selected_epoch = None

    torch.cuda.synchronize()
    started = time.perf_counter()

    for epoch in range(1, FNO_SWEEP_EPOCHS + 1):
        model.train()
        for inputs, truth, _ in loader:
            inputs, truth = inputs.to(device), truth.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = inputs[:, :3] + model(inputs)
            loss = F.mse_loss(prediction, truth)
            loss.backward()
            optimizer.step()

        error = fno_validation_error(model)
        if not np.isfinite(error):
            raise ValueError(f"Non-finite validation error in {trial['trial']}")

        if error < best_error:
            best_error = error
            selected_epoch = epoch
            torch.save(model.state_dict(), checkpoint_path)

        print(
            f"{trial['trial']} | epoch {epoch:02d} | "
            f"validation state error {error:.5f}",
            flush=True,
        )

    torch.cuda.synchronize()
    return {
        **trial,
        "best_epoch": selected_epoch,
        "val_state_error": best_error,
        "parameters": parameter_count,
        "wall_time_s": time.perf_counter() - started,
        "checkpoint": str(checkpoint_path),
        "status": "complete",
    }


for trial in fno_trials:
    name = trial["trial"]
    trial_checkpoint = fno_sweep_dir / f"{name}.pt"
    result_path = fno_sweep_dir / f"{name}.json"

    if result_path.exists() and trial_checkpoint.exists():
        result = json.loads(result_path.read_text())
        print(f"{name}: reusing completed trial", flush=True)
    else:
        try:
            result = run_fno_trial(trial, trial_checkpoint)
        except torch.cuda.OutOfMemoryError:
            result = {**trial, "status": "GPU out of memory"}
            print(f"{name}: did not fit on this GPU", flush=True)
        finally:
            gc.collect()
            torch.cuda.empty_cache()

        result_path.write_text(json.dumps(result, indent=2))

    fno_sweep_rows.append(result)

fno_sweep = pd.DataFrame(fno_sweep_rows).sort_values("val_state_error")
fno_sweep.to_csv(fno_sweep_dir / "summary.csv", index=False)
print(fno_sweep.drop(columns="checkpoint"))

fno_selected = fno_sweep.loc[fno_sweep["status"] == "complete"].iloc[0]
print("Selected by validation:", fno_selected["trial"])
print(f"Selected mean state error: {fno_selected['val_state_error']:.6f}")
print("Checkpoint:", fno_selected["checkpoint"])

import os

# DeepONet
os.environ["DDE_BACKEND"] = "pytorch"

import deepxde as dde
from deepxde.nn.pytorch import DeepONetCartesianProd

assert dde.backend.backend_name == "pytorch"
print("DeepXDE:", dde.__version__, "| backend:", dde.backend.backend_name)

DEEPONET_EPOCHS = 12
TRAIN_QUERIES = 16_384
VAL_CHUNK = 16_384

# Coordinates use the same axis order as tensor.flatten(2).
axis = torch.arange(GRID_SIZE, dtype=torch.float32, device=device) / GRID_SIZE
xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1)
xyz = xyz.reshape(-1, 3)
frequencies = torch.tensor([1, 2, 4, 8], dtype=torch.float32, device=device)
phase = 2 * torch.pi * xyz[:, :, None] * frequencies
trunk_coordinates = torch.cat((phase.sin(), phase.cos()), dim=-1).flatten(1)


def make_deeponet(branch_width, basis_size):
    w = branch_width
    branch = nn.Sequential(
        nn.Conv3d(5, w, 3, stride=2, padding=1, padding_mode="circular"),
        nn.GELU(),
        nn.Conv3d(w, 2 * w, 3, stride=2, padding=1, padding_mode="circular"),
        nn.GELU(),
        nn.Conv3d(2 * w, 4 * w, 3, stride=2, padding=1, padding_mode="circular"),
        nn.GELU(),
        nn.Conv3d(4 * w, 4 * w, 3, stride=2, padding=1, padding_mode="circular"),
        nn.GELU(),
        nn.Flatten(),
        nn.Linear(4 * w * (GRID_SIZE // 16) ** 3, 256),
        nn.GELU(),
        nn.Linear(256, 3 * basis_size),
    )
    nn.init.zeros_(branch[-1].weight)
    nn.init.zeros_(branch[-1].bias)

    model = DeepONetCartesianProd(
        layer_sizes_branch=[5, 3 * basis_size],
        layer_sizes_trunk=[trunk_coordinates.shape[1], 128, 128, basis_size],
        activation="tanh",
        kernel_initializer="Glorot normal",
        num_outputs=3,
        multi_output_strategy="split_branch",
    )
    model.branch = branch
    return model.to(device)


@torch.no_grad()
def deep_validation_error(model):
    model.eval()

    # The trunk basis is shared by all cases on this grid.
    basis = torch.cat(
        [
            model.activation_trunk(model.trunk(coords))
            for coords in trunk_coordinates.split(VAL_CHUNK)
        ]
    )
    bias = torch.stack(list(model.b))
    errors = []

    for inputs, truth, _ in full_fno_val:
        inputs, truth = inputs.to(device), truth.to(device)
        observed = inputs[:, :3].flatten(2).transpose(1, 2)
        target = truth.flatten(2).transpose(1, 2)
        coefficients = model.branch(inputs).reshape(inputs.shape[0], 3, -1)

        squared_error = torch.zeros(inputs.shape[0], device=device)
        for start in range(0, len(basis), VAL_CHUNK):
            end = min(start + VAL_CHUNK, len(basis))
            correction = (
                torch.einsum("bcr,nr->bnc", coefficients, basis[start:end]) + bias
            )
            delta = observed[:, start:end] + correction - target[:, start:end]
            squared_error += delta.square().sum(dim=(1, 2))

        denominator = target.square().sum(dim=(1, 2)).clamp_min(1e-12)
        errors.append((squared_error / denominator).sqrt().cpu())

    return torch.cat(errors).mean().item()


def train_deeponet_trial(branch_width, basis_size, lr, checkpoint_path):
    torch.manual_seed(9)
    loader = DataLoader(
        full_train,
        batch_size=2,
        shuffle=True,
        pin_memory=True,
        generator=torch.Generator().manual_seed(9),
    )
    query_rng = torch.Generator(device=device).manual_seed(19)
    model = make_deeponet(branch_width, basis_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    parameter_count = sum(p.numel() for p in model.parameters())

    print(f"Parameters: {parameter_count:,}")
    print(f"Epoch 00 | validation state error: {deep_validation_error(model):.6f}")

    best_error = float("inf")
    best_epoch = None
    started = time.perf_counter()

    for epoch in range(1, DEEPONET_EPOCHS + 1):
        model.train()
        total_loss = total_copy_loss = 0.0

        for inputs, truth, _ in loader:
            inputs, truth = inputs.to(device), truth.to(device)
            query = torch.randperm(
                len(trunk_coordinates), device=device, generator=query_rng
            )[:TRAIN_QUERIES]

            observed = inputs[:, :3].flatten(2).transpose(1, 2)[:, query]
            target = truth.flatten(2).transpose(1, 2)[:, query]
            optimizer.zero_grad(set_to_none=True)

            correction = model((inputs, trunk_coordinates[query]))
            assert correction.shape == target.shape
            loss = F.mse_loss(observed + correction, target)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_copy_loss += F.mse_loss(observed, target).item()

        val_error = deep_validation_error(model)
        assert np.isfinite(val_error)
        if val_error < best_error:
            best_error, best_epoch = val_error, epoch
            torch.save(model.state_dict(), checkpoint_path)

        print(
            f"Epoch {epoch:02d} | train MSE / copy MSE: "
            f"{total_loss / total_copy_loss:.4f} | val state error: {val_error:.6f}",
            flush=True,
        )

    return {
        "branch_width": branch_width,
        "basis_size": basis_size,
        "lr": lr,
        "parameters": parameter_count,
        "best_epoch": best_epoch,
        "val_state_error": best_error,
        "wall_time_s": time.perf_counter() - started,
        "checkpoint": str(checkpoint_path),
    }


deeponet_dir = CACHE_DIR / "deeponet_full_t1_sweep"
deeponet_dir.mkdir(exist_ok=True)
deeponet_first = train_deeponet_trial(
    branch_width=16,
    basis_size=96,
    lr=1e-3,
    checkpoint_path=deeponet_dir / "original.pt",
)
(deeponet_dir / "original.json").write_text(json.dumps(deeponet_first, indent=2))
print("\nFirst trial:", deeponet_first)

torch.set_default_device("cpu")

deeponet_first = train_deeponet_trial(
    branch_width=16,
    basis_size=96,
    lr=1e-3,
    checkpoint_path=deeponet_dir / "original.pt",
)
(deeponet_dir / "original.json").write_text(json.dumps(deeponet_first, indent=2))
print("\nFirst trial:", deeponet_first)


torch.set_default_device("cpu")

deeponet_trials = [
    {"trial": "wider_branch", "branch_width": 24, "basis_size": 96, "lr": 1e-3},
    {"trial": "larger_basis", "branch_width": 16, "basis_size": 192, "lr": 1e-3},
    {"trial": "lower_lr", "branch_width": 16, "basis_size": 96, "lr": 3e-4},
]

deeponet_rows = [
    {
        "trial": "original",
        **json.loads((deeponet_dir / "original.json").read_text()),
        "status": "complete",
    }
]

for trial in deeponet_trials:
    name = trial["trial"]
    checkpoint_path = deeponet_dir / f"{name}.pt"
    result_path = deeponet_dir / f"{name}.json"

    saved = json.loads(result_path.read_text()) if result_path.exists() else {}
    if saved.get("status") == "complete" and checkpoint_path.exists():
        result = saved
        print(f"\n{name}: reusing completed trial", flush=True)
    else:
        print(f"\nStarting {name}: {trial}", flush=True)
        try:
            result = train_deeponet_trial(
                branch_width=trial["branch_width"],
                basis_size=trial["basis_size"],
                lr=trial["lr"],
                checkpoint_path=checkpoint_path,
            )
            result = {"trial": name, **result, "status": "complete"}
        except torch.cuda.OutOfMemoryError:
            result = {**trial, "status": "GPU out of memory"}
            print(f"{name}: did not fit on this GPU", flush=True)
        finally:
            gc.collect()
            torch.cuda.empty_cache()

        result_path.write_text(json.dumps(result, indent=2))

    deeponet_rows.append(result)

deeponet_sweep = pd.DataFrame(deeponet_rows).sort_values("val_state_error")
deeponet_sweep.to_csv(deeponet_dir / "summary.csv", index=False)
print(deeponet_sweep.drop(columns="checkpoint"))

deeponet_selected = deeponet_sweep.loc[deeponet_sweep["status"] == "complete"].iloc[0]
print("Selected by validation:", deeponet_selected["trial"])
print(f"Selected mean state error: {deeponet_selected['val_state_error']:.6f}")
print("Checkpoint:", deeponet_selected["checkpoint"])
