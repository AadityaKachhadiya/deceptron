"""Train the 128³ velocity models on the frozen TIDE split."""

import json
import argparse
from pathlib import Path
import numpy as np
import torch
from scipy.signal import resample

DATA = Path(__file__).resolve().parents[2] / "data/ns3d"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", help="Local TIDE Zarr group")
parser.add_argument("--output", type=Path, default=Path("runs/train128"))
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

from torch.utils.data import Dataset

saffman128_root = args.output
saffman128_cache = saffman128_root / "velocity"
saffman128_cache.mkdir(exist_ok=True)
with np.load(DATA / "128/development_frame_ids.npz", allow_pickle=False) as splits:
    saffman128_train_ids = splits["train"]
    saffman128_val_ids = splits["val"]
saffman128_times = times
np.save(saffman128_root / "frame_times.npy", times)
required = np.unique(
    np.concatenate([saffman128_train_ids.ravel(), saffman128_val_ids.ravel()])
)
if len(required) != 200:
    raise ValueError("Expected 200 development frames")
for frame in required:
    path = saffman128_cache / f"{frame:05d}.npy"
    if path.exists():
        field = np.load(path, mmap_mode="r", allow_pickle=False)
        if field.shape != (3, 128, 128, 128) or field.dtype != np.float32:
            raise ValueError(f"Invalid frame {path}")
        continue
    field = np.asarray(velocity[int(frame)], dtype=np.float32)
    for axis in (1, 2, 3):
        field = resample(field, 128, axis=axis)
    if not np.isfinite(field).all():
        raise ValueError(f"Invalid frame {frame}")
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        np.save(handle, np.ascontiguousarray(field, dtype=np.float32))
    tmp.replace(path)
if args.prepare_only:
    raise SystemExit(0)

# Each noise level is 5% of the training standard deviation for that velocity component.
noise_sd = np.array(
    [
        0.027503666846815867,
        0.0248291466791333,
        0.027741896499910615,
    ]
)
saffman128_scale = float(np.sqrt(np.mean((noise_sd / 0.05) ** 2)))
saffman128_noise_sd = noise_sd.astype(np.float32)
saffman128_nominal_dt = 0.071960
saffman128_noise_seed = 128707


class Saffman128Cases(Dataset):
    def __init__(self, frame_ids):
        self.frame_ids = frame_ids

    def __len__(self):
        return len(self.frame_ids)

    def __getitem__(self, index):
        ids = self.frame_ids[index]
        state, future1, future2 = [
            np.load(saffman128_cache / f"{int(frame):05d}.npy", allow_pickle=False)
            for frame in ids
        ]

        rng = np.random.default_rng(
            np.random.SeedSequence([saffman128_noise_seed, int(ids[1])])
        )
        noise = rng.standard_normal(future1.shape, dtype=np.float32)
        noise *= saffman128_noise_sd[:, None, None, None]

        times = saffman128_times[ids]
        lags = (times[1:] - times[0]) / saffman128_nominal_dt - [1.0, 2.0]
        return {
            "state": torch.from_numpy(state / saffman128_scale),
            "future": torch.from_numpy(np.stack((future1, future2)) / saffman128_scale),
            "observed_t1": torch.from_numpy((future1 + noise) / saffman128_scale),
            "lags": torch.from_numpy(lags.astype(np.float32)),
        }


saffman128_train = Saffman128Cases(saffman128_train_ids)
saffman128_val = Saffman128Cases(saffman128_val_ids)
sample = saffman128_train[0]
assert sample["future"].shape == (2, 3, 128, 128, 128)

print(f"Dataset ready: {len(saffman128_train)} train, {len(saffman128_val)} val")
print(f"Observed t1: {tuple(sample['observed_t1'].shape)}")
print(f"Velocity scale: {saffman128_scale:.6f}")

from torch import nn


# Forward surrogate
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


from time import perf_counter

import pandas as pd
from torch.utils.data import DataLoader


device = torch.device("cuda:0")
seed, width, epochs = 7, 12, 12
torch.manual_seed(seed)
shuffle_rng = torch.Generator(device="cpu").manual_seed(seed)

train_loader = DataLoader(
    saffman128_train, batch_size=1, shuffle=True, generator=shuffle_rng
)
val_loader = DataLoader(saffman128_val, batch_size=1, shuffle=False)

s128_forward = ForwardSurrogate(width=width).to(device)
optimizer = torch.optim.Adam(s128_forward.parameters(), lr=1e-3)
latest_path = saffman128_root / "forward_training_latest.pt"
s128_forward_path = saffman128_root / "forward_surrogate_128.pt"
history_path = saffman128_root / "forward_validation_history.csv"


def atomic_save(payload, path):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


@torch.no_grad()
def validate_forward():
    s128_forward.eval()
    relative = torch.zeros(2, device=device)
    persistence = torch.zeros_like(relative)
    mse = torch.zeros_like(relative)

    for batch in val_loader:
        state = batch["state"].to(device)
        future = batch["future"].to(device)
        lags = batch["lags"].to(device)
        error = (s128_forward(state, lags) - future)[0].flatten(1)
        copy_error = (state.unsqueeze(1) - future)[0].flatten(1)
        norm = future[0].flatten(1).norm(dim=1).clamp_min(1e-12)

        relative += error.norm(dim=1) / norm
        persistence += copy_error.norm(dim=1) / norm
        mse += error.square().mean(dim=1)

    count = len(saffman128_val)
    t1, t2 = (relative / count).cpu().tolist()
    p1, p2 = (persistence / count).cpu().tolist()
    rmse1, rmse2 = ((mse / count).sqrt() * saffman128_scale).cpu().tolist()
    return {
        "val_relative_t1": t1,
        "val_relative_t2": t2,
        "persistence_relative_t1": p1,
        "persistence_relative_t2": p2,
        "val_rmse_t1": rmse1,
        "val_rmse_t2": rmse2,
        "selection_score": (t1 + t2) / 2,
    }


history = []
best = None
start_epoch = 1

if latest_path.is_file():
    saved = torch.load(latest_path, map_location="cpu", weights_only=True)
    s128_forward.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    shuffle_rng.set_state(saved["shuffle_rng"])
    torch.set_rng_state(saved["cpu_rng"])
    torch.cuda.set_rng_state(saved["cuda_rng"], device=device)
    history = saved["history"]
    best = saved["best"]
    start_epoch = saved["epoch"] + 1
    print(f"Restored epoch {saved['epoch']}/{epochs}", flush=True)

print(f"GPU: {torch.cuda.get_device_name(device)}", flush=True)
for epoch in range(start_epoch, epochs + 1):
    started = perf_counter()
    s128_forward.train()
    loss_sum = torch.zeros((), device=device)

    for step, batch in enumerate(train_loader, start=1):
        state = batch["state"].to(device)
        future = batch["future"].to(device)
        lags = batch["lags"].to(device)

        optimizer.zero_grad(set_to_none=True)
        loss = (s128_forward(state, lags) - future).square().mean()
        loss.backward()
        optimizer.step()
        loss_sum += loss.detach()

        if step % 25 == 0:
            print(f"Epoch {epoch:02d} | {step}/{len(train_loader)} batches", flush=True)

    row = {
        "epoch": epoch,
        "train_mse": loss_sum.item() / len(train_loader),
        **validate_forward(),
        "epoch_time_s": perf_counter() - started,
    }
    assert np.isfinite(list(row.values())).all(), row
    history.append(row)
    weights = {
        key: value.detach().cpu() for key, value in s128_forward.state_dict().items()
    }
    if best is None or row["selection_score"] < best["metrics"]["selection_score"]:
        best = {"state_dict": weights, "width": width, "seed": seed, "metrics": row}

    atomic_save(
        {
            "epoch": epoch,
            "model": weights,
            "optimizer": optimizer.state_dict(),
            "shuffle_rng": shuffle_rng.get_state(),
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device),
            "history": history,
            "best": best,
        },
        latest_path,
    )
    atomic_save(best, s128_forward_path)
    pd.DataFrame(history).to_csv(history_path, index=False)
    print(
        f"Saved epoch {epoch:02d}/{epochs} | "
        f"t1={row['val_relative_t1']:.5f} | t2={row['val_relative_t2']:.5f} | "
        f"{row['epoch_time_s']:.1f} s",
        flush=True,
    )

# Also restore these exports if the runtime stopped just after saving the latest epoch.
atomic_save(best, s128_forward_path)
pd.DataFrame(history).to_csv(history_path, index=False)
s128_forward.load_state_dict(best["state_dict"])
s128_forward.eval().requires_grad_(False)

print(f"Best epoch: {best['metrics']['epoch']}")
print(pd.DataFrame([best["metrics"]]).round(5))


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


assert s128_forward_path.is_file(), "The best forward checkpoint is missing."

s128_forward.load_state_dict(
    torch.load(s128_forward_path, map_location="cpu", weights_only=True)["state_dict"]
)
s128_forward.eval().requires_grad_(False)

reverse_seed = 8
reverse_epochs = 12
torch.manual_seed(reverse_seed)

reverse_shuffle = torch.Generator(device="cpu").manual_seed(reverse_seed)
reverse_train_loader = DataLoader(
    saffman128_train, batch_size=1, shuffle=True, generator=reverse_shuffle
)
s128_reverse = ReverseSurrogate(width=12).to(device)
reverse_optimizer = torch.optim.AdamW(s128_reverse.parameters(), lr=1e-3)

reverse_latest_path = saffman128_root / "reverse_pretrain_latest.pt"
s128_reverse_path = saffman128_root / "reverse_pretrained_128.pt"
reverse_history = []
reverse_best = None
reverse_start = 1

if reverse_latest_path.is_file():
    saved_reverse = torch.load(
        reverse_latest_path, map_location="cpu", weights_only=True
    )
    s128_reverse.load_state_dict(saved_reverse["model"])
    reverse_optimizer.load_state_dict(saved_reverse["optimizer"])
    reverse_shuffle.set_state(saved_reverse["shuffle"])
    reverse_history = saved_reverse["history"]
    reverse_best = saved_reverse["best"]
    reverse_start = saved_reverse["epoch"] + 1
    print(f"Restored reverse pretraining through epoch {reverse_start - 1}", flush=True)

for epoch in range(reverse_start, reverse_epochs + 1):
    started = perf_counter()
    s128_reverse.train()
    train_total = 0.0

    for step, batch in enumerate(reverse_train_loader, start=1):
        state = batch["state"].to(device)
        future = batch["future"].to(device)
        lags = batch["lags"].to(device)

        reverse_optimizer.zero_grad(set_to_none=True)
        estimate = s128_reverse(future, lags)
        assert estimate.shape == state.shape
        reconstruction = (estimate - state).square().mean()
        cycle = (s128_forward(estimate, lags) - future).square().mean()
        loss = reconstruction + 0.05 * cycle
        loss.backward()
        reverse_optimizer.step()
        train_total += loss.detach().item()

        if step % 25 == 0:
            print(
                f"Reverse epoch {epoch:02d} | {step}/{len(reverse_train_loader)} batches",
                flush=True,
            )

    s128_reverse.eval()
    validation_total = 0.0
    with torch.no_grad():
        for batch in val_loader:
            state = batch["state"].to(device)
            future = batch["future"].to(device)
            lags = batch["lags"].to(device)
            estimate = s128_reverse(future, lags)
            validation_total += ((estimate - state).norm() / state.norm()).item()

    row = {
        "epoch": epoch,
        "train_loss": train_total / len(reverse_train_loader),
        "val_full_input_relative_error": validation_total / len(val_loader),
        "epoch_time_s": perf_counter() - started,
    }
    assert np.isfinite(list(row.values())).all(), row
    reverse_history.append(row)
    weights = {
        key: value.detach().cpu() for key, value in s128_reverse.state_dict().items()
    }

    if (
        reverse_best is None
        or row["val_full_input_relative_error"]
        < reverse_best["metrics"]["val_full_input_relative_error"]
    ):
        reverse_best = {"state_dict": weights, "width": 12, "metrics": row}

    atomic_save(
        {
            "epoch": epoch,
            "model": weights,
            "optimizer": reverse_optimizer.state_dict(),
            "shuffle": reverse_shuffle.get_state(),
            "history": reverse_history,
            "best": reverse_best,
        },
        reverse_latest_path,
    )
    print(
        f"Saved reverse epoch {epoch:02d}/{reverse_epochs} | "
        f"validation error {row['val_full_input_relative_error']:.5f}",
        flush=True,
    )

atomic_save(reverse_best, s128_reverse_path)
pd.DataFrame(reverse_history).to_csv(
    saffman128_root / "reverse_pretrain_validation_history.csv", index=False
)
s128_reverse.load_state_dict(reverse_best["state_dict"])
s128_reverse.eval()
print(pd.DataFrame([reverse_best["metrics"]]).round(5))

import gc
from torch.func import jvp


def check_saffman128_jcp():
    checkpoint = torch.load(s128_reverse_path, map_location="cpu", weights_only=True)
    reverse = ReverseSurrogate(width=checkpoint["width"]).to(device)
    reverse.load_state_dict(checkpoint["state_dict"])
    reverse.train()
    s128_forward.eval().requires_grad_(False)

    batch = saffman128_train[0]
    state = batch["state"].unsqueeze(0).to(device)
    future = batch["future"].unsqueeze(0).to(device)
    lags = batch["lags"].unsqueeze(0).to(device)

    probe_rng = torch.Generator(device=device).manual_seed(128708)
    probe = torch.empty_like(state).bernoulli_(0.5, generator=probe_rng).mul_(2).sub_(1)

    estimate = reverse(future, lags)
    reconstruction = (estimate - state).square().mean()
    cycle = (s128_forward(estimate, lags) - future).square().mean()

    # The forward model is frozen. Only the reverse map receives gradients.
    with torch.no_grad():
        predicted_future, forward_tangent = jvp(
            lambda x: s128_forward(x, lags), (state,), (probe,)
        )
    _, composed_tangent = jvp(
        lambda y: reverse(y, lags), (predicted_future,), (forward_tangent,)
    )

    jcp = (composed_tangent - probe).square().mean()
    jcp_weight = 1e-3
    loss = reconstruction + 0.05 * cycle + jcp_weight * jcp
    assert torch.isfinite(loss).item()
    loss.backward()

    grad_norm = torch.stack(
        [p.grad.detach().norm() for p in reverse.parameters() if p.grad is not None]
    ).norm()
    assert torch.isfinite(grad_norm).item() and grad_norm.item() > 0
    torch.cuda.synchronize(device)

    print(f"One-probe JCP loss: {jcp.item():.6f}")
    print(f"Reverse gradient norm: {grad_norm.item():.6f}")
    print(
        f"Peak allocated GPU memory: "
        f"{torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB"
    )


gc.collect()
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats(device)
check_saffman128_jcp()
torch.cuda.empty_cache()


# Jacobian composition penalty
s128_finetune_epochs = 4
s128_finetune_lr = 3e-4
s128_jcp_weight = 1e-3
s128_shuffle_seed = 128709
s128_probe_seed = 128708

shared_reverse = torch.load(s128_reverse_path, map_location="cpu", weights_only=True)
s128_forward.eval().requires_grad_(False)


@torch.no_grad()
def validate_s128_reverse(reverse):
    reverse.eval()
    total = torch.zeros(2, device=device)

    for batch in val_loader:
        state = batch["state"].to(device)
        future = batch["future"].to(device)
        observed = batch["observed_t1"].to(device)
        lags = batch["lags"].to(device)

        full_input = reverse(future, lags)
        predicted_t2 = s128_forward(torch.zeros_like(state), lags)[:, 1]
        completed = torch.stack((observed, predicted_t2), dim=1)
        one_shot = reverse(completed, lags)

        norm = state.norm().clamp_min(1e-12)
        total += torch.stack(
            [
                (full_input - state).norm() / norm,
                (one_shot - state).norm() / norm,
            ]
        )

    return (total / len(val_loader)).cpu().tolist()


s128_reverse_models = {}
s128_reverse_paths = {}
s128_final_rows = []

for variant, tag in (("-JCP", "minus_jcp"), ("+JCP", "plus_jcp")):
    use_jcp = variant == "+JCP"
    reverse = ReverseSurrogate(width=shared_reverse["width"]).to(device)
    reverse.load_state_dict(shared_reverse["state_dict"])
    optimizer = torch.optim.AdamW(reverse.parameters(), lr=s128_finetune_lr)

    shuffle_rng = torch.Generator(device="cpu").manual_seed(s128_shuffle_seed)
    probe_rng = torch.Generator(device=device).manual_seed(s128_probe_seed)
    loader = DataLoader(
        saffman128_train, batch_size=1, shuffle=True, generator=shuffle_rng
    )

    latest = saffman128_root / f"reverse_{tag}_latest.pt"
    final = saffman128_root / f"reverse_128_{tag}.pt"
    history = []
    start_epoch = 1

    if latest.is_file():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        reverse.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        shuffle_rng.set_state(saved["shuffle_rng"])
        probe_rng.set_state(saved["probe_rng"])
        history = saved["history"]
        start_epoch = saved["epoch"] + 1
        print(f"{variant} restored through epoch {start_epoch - 1}", flush=True)

    for epoch in range(start_epoch, s128_finetune_epochs + 1):
        started = perf_counter()
        reverse.train()
        base_total = torch.zeros((), device=device)
        jcp_total = torch.zeros((), device=device)

        for step, batch in enumerate(loader, start=1):
            state = batch["state"].to(device)
            future = batch["future"].to(device)
            lags = batch["lags"].to(device)

            optimizer.zero_grad(set_to_none=True)
            estimate = reverse(future, lags)
            reconstruction = (estimate - state).square().mean()
            cycle = (s128_forward(estimate, lags) - future).square().mean()
            base_loss = reconstruction + 0.05 * cycle
            loss = base_loss

            if use_jcp:
                probe = (
                    torch.empty_like(state)
                    .bernoulli_(0.5, generator=probe_rng)
                    .mul_(2)
                    .sub_(1)
                )
                with torch.no_grad():
                    predicted, tangent = jvp(
                        lambda x: s128_forward(x, lags), (state,), (probe,)
                    )
                _, composed = jvp(lambda y: reverse(y, lags), (predicted,), (tangent,))
                penalty = (composed - probe).square().mean()
                loss = base_loss + s128_jcp_weight * penalty
                jcp_total += penalty.detach()

            loss.backward()
            optimizer.step()
            base_total += base_loss.detach()

            if step % 25 == 0:
                print(
                    f"{variant} epoch {epoch} | {step}/{len(loader)} batches",
                    flush=True,
                )

        full_error, one_shot_error = validate_s128_reverse(reverse)
        row = {
            "variant": variant,
            "epoch": epoch,
            "train_base_loss": base_total.item() / len(loader),
            "val_full_input_relative_error": full_error,
            "val_one_shot_relative_error": one_shot_error,
            "epoch_time_s": perf_counter() - started,
        }
        assert np.isfinite(list(row.values())[1:]).all(), row
        row["train_jcp"] = jcp_total.item() / len(loader) if use_jcp else None
        history.append(row)

        atomic_save(
            {
                "epoch": epoch,
                "state_dict": {
                    name: tensor.detach().cpu()
                    for name, tensor in reverse.state_dict().items()
                },
                "optimizer": optimizer.state_dict(),
                "shuffle_rng": shuffle_rng.get_state(),
                "probe_rng": probe_rng.get_state(),
                "history": history,
            },
            latest,
        )
        print(
            f"Saved {variant} epoch {epoch}/{s128_finetune_epochs} | "
            f"full input {full_error:.5f} | one shot {one_shot_error:.5f}",
            flush=True,
        )

    atomic_save(
        {
            "state_dict": {
                name: tensor.detach().cpu()
                for name, tensor in reverse.state_dict().items()
            },
            "width": shared_reverse["width"],
            "metrics": history[-1],
        },
        final,
    )
    pd.DataFrame(history).to_csv(
        saffman128_root / f"reverse_{tag}_validation_history.csv", index=False
    )
    s128_reverse_models[variant] = reverse.eval().requires_grad_(False)
    s128_reverse_paths[variant] = final
    s128_final_rows.append(history[-1])

print(pd.DataFrame(s128_final_rows).round(5))


from neuralop.models import FNO

# Fourier neural operator
fno_seed = 128701
fno_max_epochs = 24
fno_config = {
    "n_modes": (12, 12, 12),
    "hidden_channels": 24,
    "in_channels": 5,
    "out_channels": 3,
    "n_layers": 4,
}
torch.manual_seed(fno_seed)
fno_shuffle = torch.Generator(device="cpu").manual_seed(fno_seed)
fno_train_loader = DataLoader(
    saffman128_train, batch_size=1, shuffle=True, generator=fno_shuffle
)

s128_fno = FNO(**fno_config).to(device)
fno_optimizer = torch.optim.Adam(s128_fno.parameters(), lr=1e-3)
fno_latest = saffman128_root / "fno_128_training_latest.pt"
s128_fno_path = saffman128_root / "fno_128.pt"
fno_history_path = saffman128_root / "fno_128_validation_history.csv"


def s128_fno_predict(model, observed, lags):
    lag_fields = lags[:, :, None, None, None].expand(-1, -1, *observed.shape[-3:])
    return observed + model(torch.cat((observed, lag_fields), dim=1))


@torch.no_grad()
def validate_s128_fno():
    s128_fno.eval()
    errors = torch.zeros(2, device=device)
    for batch in val_loader:
        truth = batch["state"].to(device)
        observed = batch["observed_t1"].to(device)
        lags = batch["lags"].to(device)
        prediction = s128_fno_predict(s128_fno, observed, lags)
        norm = truth.norm().clamp_min(1e-12)
        errors += torch.stack(
            [
                (prediction - truth).norm() / norm,
                (observed - truth).norm() / norm,
            ]
        )
    return (errors / len(val_loader)).cpu().tolist()


fno_history = []
fno_best = None
fno_start_epoch = 1

if fno_latest.is_file():
    # NeuralOperator includes architecture metadata in its state dict.
    saved = torch.load(fno_latest, map_location="cpu", weights_only=False)
    s128_fno.load_state_dict(saved["state_dict"])
    fno_optimizer.load_state_dict(saved["optimizer"])
    fno_shuffle.set_state(saved["shuffle_rng"])
    fno_history = saved["history"]
    fno_best = saved["best"]
    fno_start_epoch = saved["epoch"] + 1
    if saved["finished"]:
        fno_start_epoch = fno_max_epochs + 1
    print(f"Restored FNO through epoch {saved['epoch']}", flush=True)

for epoch in range(fno_start_epoch, fno_max_epochs + 1):
    started = perf_counter()
    s128_fno.train()
    train_total = torch.zeros((), device=device)

    for step, batch in enumerate(fno_train_loader, start=1):
        truth = batch["state"].to(device)
        observed = batch["observed_t1"].to(device)
        lags = batch["lags"].to(device)

        fno_optimizer.zero_grad(set_to_none=True)
        prediction = s128_fno_predict(s128_fno, observed, lags)
        loss = (prediction - truth).square().mean()
        loss.backward()
        fno_optimizer.step()
        train_total += loss.detach()

        if epoch == 1 and step % 25 == 0:
            print(f"FNO epoch 1 | {step}/{len(fno_train_loader)} batches", flush=True)

    state_error, copy_error = validate_s128_fno()
    row = {
        "epoch": epoch,
        "train_mse": train_total.item() / len(fno_train_loader),
        "val_state_error": state_error,
        "copy_t1_state_error": copy_error,
        "epoch_time_s": perf_counter() - started,
    }
    assert np.isfinite(list(row.values())).all(), row
    fno_history.append(row)

    # Keep NeuralOperator's state dict metadata alongside the tensors.
    weights = s128_fno.state_dict()
    for key, value in weights.items():
        if torch.is_tensor(value):
            weights[key] = value.detach().cpu().clone()

    if fno_best is None or state_error < fno_best["metrics"]["val_state_error"]:
        fno_best = {"state_dict": weights, "config": fno_config, "metrics": row}

    finished = epoch == fno_max_epochs or (
        epoch >= 12 and epoch - fno_best["metrics"]["epoch"] >= 6
    )
    atomic_save(
        {
            "epoch": epoch,
            "state_dict": weights,
            "optimizer": fno_optimizer.state_dict(),
            "shuffle_rng": fno_shuffle.get_state(),
            "history": fno_history,
            "best": fno_best,
            "finished": finished,
        },
        fno_latest,
    )
    pd.DataFrame(fno_history).to_csv(fno_history_path, index=False)
    print(
        f"FNO epoch {epoch:02d} | val {state_error:.5f} | "
        f"copy {copy_error:.5f} | {row['epoch_time_s']:.1f} s",
        flush=True,
    )

    if finished:
        break

atomic_save(fno_best, s128_fno_path)
s128_fno.load_state_dict(fno_best["state_dict"])
s128_fno.eval().requires_grad_(False)
print(pd.DataFrame([fno_best["metrics"]]).round(5))
print(pd.DataFrame(fno_history).tail(6).round(5))
print(f"Saved to {s128_fno_path}")

import os

# DeepONet
os.environ["DDE_BACKEND"] = "pytorch"

import deepxde as dde
from deepxde.nn.pytorch import DeepONetCartesianProd

assert dde.backend.backend_name == "pytorch"
torch.set_default_device("cpu")
assert torch.cuda.is_available()
device = torch.device("cuda:0")

deep_grid = 128
deep_voxels = deep_grid**3
deep_width, deep_rank = 16, 96
deep_queries = deep_chunk = 16_384
deep_max_epochs = 24
deep_lr = 1e-4
deep_frequencies = torch.tensor([1, 2, 4, 8], dtype=torch.float32, device=device)


def deep_coordinates(indices):
    xyz = (
        torch.stack(
            (
                indices // deep_grid**2,
                (indices // deep_grid) % deep_grid,
                indices % deep_grid,
            ),
            dim=1,
        ).float()
        / deep_grid
    )
    phase = 2 * torch.pi * xyz[:, :, None] * deep_frequencies
    return torch.cat((phase.sin(), phase.cos()), dim=-1).flatten(1)


def make_s128_deeponet(width=deep_width, rank=deep_rank):
    branch = nn.Sequential(
        nn.Conv3d(5, width, 3, stride=2, padding=1, padding_mode="circular"),
        nn.GELU(),
        nn.Conv3d(width, 2 * width, 3, stride=2, padding=1, padding_mode="circular"),
        nn.GELU(),
        nn.Conv3d(
            2 * width, 4 * width, 3, stride=2, padding=1, padding_mode="circular"
        ),
        nn.GELU(),
        nn.Conv3d(
            4 * width, 4 * width, 3, stride=2, padding=1, padding_mode="circular"
        ),
        nn.GELU(),
        nn.Flatten(),
        nn.Linear(4 * width * (deep_grid // 16) ** 3, 256),
        nn.GELU(),
        nn.Linear(256, 3 * rank),
    )
    nn.init.zeros_(branch[-1].weight)
    nn.init.zeros_(branch[-1].bias)

    model = DeepONetCartesianProd(
        layer_sizes_branch=[5, 3 * rank],
        layer_sizes_trunk=[24, 128, 128, rank],
        activation="tanh",
        kernel_initializer="Glorot normal",
        num_outputs=3,
        multi_output_strategy="split_branch",
    )
    model.branch = branch
    return model.to(device)


def deep_input(batch):
    observed = batch["observed_t1"].to(device)
    lags = batch["lags"].to(device)
    lag_fields = lags[:, :, None, None, None].expand(-1, -1, *observed.shape[-3:])
    inputs = torch.cat((observed, lag_fields), dim=1)
    return inputs, observed.flatten(2).transpose(1, 2)


@torch.no_grad()
def validate_s128_deeponet(model):
    model.eval()
    basis = torch.empty((deep_voxels, deep_rank), device=device)
    for start in range(0, deep_voxels, deep_chunk):
        end = min(start + deep_chunk, deep_voxels)
        query = torch.arange(start, end, device=device)
        basis[start:end] = model.activation_trunk(model.trunk(deep_coordinates(query)))

    bias = torch.stack(list(model.b))
    errors = []
    for batch in val_loader:
        inputs, observed = deep_input(batch)
        truth = batch["state"].to(device).flatten(2).transpose(1, 2)
        coefficients = model.branch(inputs).reshape(inputs.shape[0], 3, deep_rank)
        squared_error = torch.zeros(inputs.shape[0], device=device)

        for start in range(0, deep_voxels, deep_chunk):
            end = min(start + deep_chunk, deep_voxels)
            correction = (
                torch.einsum("bcr,nr->bnc", coefficients, basis[start:end]) + bias
            )
            delta = observed[:, start:end] + correction - truth[:, start:end]
            squared_error += delta.square().sum(dim=(1, 2))

        denominator = truth.square().sum(dim=(1, 2)).clamp_min(1e-12)
        errors.extend((squared_error / denominator).sqrt().cpu().tolist())

    return float(np.mean(errors))


torch.manual_seed(9)
deep_shuffle = torch.Generator(device="cpu").manual_seed(9)
deep_query_rng = torch.Generator(device=device).manual_seed(19)
deep_loader = DataLoader(
    saffman128_train, batch_size=1, shuffle=True, generator=deep_shuffle
)
s128_deeponet = make_s128_deeponet()
deep_optimizer = torch.optim.AdamW(s128_deeponet.parameters(), lr=deep_lr)

deep_latest = saffman128_root / "deeponet_128_lr1e4_training_latest.pt"
s128_deeponet_path = saffman128_root / "deeponet_128_lr1e4.pt"
deep_history_path = saffman128_root / "deeponet_128_lr1e4_validation_history.csv"

deep_history, deep_best, deep_start = [], None, 1
if deep_latest.is_file():
    saved = torch.load(deep_latest, map_location="cpu", weights_only=True)
    s128_deeponet.load_state_dict(saved["state_dict"])
    deep_optimizer.load_state_dict(saved["optimizer"])
    deep_shuffle.set_state(saved["shuffle_rng"])
    deep_query_rng.set_state(saved["query_rng"])
    deep_history, deep_best = saved["history"], saved["best"]
    deep_start = deep_max_epochs + 1 if saved["finished"] else saved["epoch"] + 1
    print(f"Restored DeepONet through epoch {saved['epoch']}", flush=True)

print(f"DeepONet parameters: {sum(p.numel() for p in s128_deeponet.parameters()):,}")

for epoch in range(deep_start, deep_max_epochs + 1):
    started = perf_counter()
    s128_deeponet.train()
    train_total = torch.zeros((), device=device)

    for batch in deep_loader:
        inputs, observed = deep_input(batch)
        truth = batch["state"].to(device).flatten(2).transpose(1, 2)
        query = torch.randperm(deep_voxels, device=device, generator=deep_query_rng)[
            :deep_queries
        ]

        deep_optimizer.zero_grad(set_to_none=True)
        correction = s128_deeponet((inputs, deep_coordinates(query)))
        loss = (observed[:, query] + correction - truth[:, query]).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(s128_deeponet.parameters(), max_norm=1.0)
        deep_optimizer.step()
        train_total += loss.detach()

    val_error = validate_s128_deeponet(s128_deeponet)
    row = {
        "epoch": epoch,
        "train_mse": train_total.item() / len(deep_loader),
        "val_state_error": val_error,
        "epoch_time_s": perf_counter() - started,
    }
    assert np.isfinite(list(row.values())).all(), row
    deep_history.append(row)

    weights = {
        key: value.detach().cpu().clone()
        for key, value in s128_deeponet.state_dict().items()
    }
    if deep_best is None or val_error < deep_best["metrics"]["val_state_error"]:
        deep_best = {
            "state_dict": weights,
            "branch_width": deep_width,
            "basis_size": deep_rank,
            "metrics": row,
        }

    finished = epoch == deep_max_epochs or (
        epoch >= 12 and epoch - deep_best["metrics"]["epoch"] >= 6
    )
    atomic_save(
        {
            "epoch": epoch,
            "state_dict": weights,
            "optimizer": deep_optimizer.state_dict(),
            "shuffle_rng": deep_shuffle.get_state(),
            "query_rng": deep_query_rng.get_state(),
            "history": deep_history,
            "best": deep_best,
            "finished": finished,
        },
        deep_latest,
    )
    pd.DataFrame(deep_history).to_csv(deep_history_path, index=False)
    print(
        f"DeepONet epoch {epoch:02d} | val {val_error:.5f} | "
        f"{row['epoch_time_s']:.1f} s",
        flush=True,
    )
    if finished:
        break

atomic_save(deep_best, s128_deeponet_path)
s128_deeponet.load_state_dict(deep_best["state_dict"])
s128_deeponet.eval().requires_grad_(False)
print(pd.DataFrame([deep_best["metrics"]]).round(5))
print(pd.DataFrame(deep_history).tail(6).round(5))
print(f"Saved to {s128_deeponet_path}")
