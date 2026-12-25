"""Train and evaluate DeepONet and tune LM for single-snapshot recovery."""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
import navier_stokes as ns
import navier_stokes_withheld_t2 as replay

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--check",
    action="store_true",
    help="Verify the inputs and run the frozen case on CPU",
)
parser.add_argument("--output", type=Path, default=Path("runs/navier_stokes_withheld"))
args = parser.parse_args()
if not args.check and not torch.cuda.is_available():
    parser.error("Training requires CUDA. Use --check for a CPU check.")
ROOT = args.output
ROOT.mkdir(parents=True, exist_ok=True)
ASSETS = Path(__file__).resolve().parents[1]
hashes = {
    "data/navier_stokes_development.npz": "7397be41d6974c51783c48ec25d7dc6207e1eb3e3eb8ad8d9dc0aa1c6c792b1d",
    "data/navier_stokes_dataset_1600_200_80_test.npz": "15e35008c337701a27a66240be7f31e2116b5ef6f90c275ef81b774665d2775c",
    "data/checkpoints/navier_stokes_model_plus_jcp.pt": "bbc8e0dbd22b5c6b4cdf303f71b15e2afe54da818b3e0e0319e0c5d73899a403",
    "results/navier_stokes_withheld_t2_per_case.csv": "1ec3fb2b2442cb9ebcf32fa8655b0107356b3f3972c852ceb3bc4e6e100de431",
}
for key, digest in hashes.items():
    if hashlib.sha256((ASSETS / key).read_bytes()).hexdigest() != digest:
        raise ValueError(f"Input checksum mismatch for {key}")
DEVICE = torch.device("cpu" if args.check else "cuda")
ns.device = DEVICE
cfg = ns.NavierStokes2DConfig()
data = {}
for filename in list(hashes)[:2]:
    with np.load(ASSETS / filename, allow_pickle=False) as archive:
        data.update({k: torch.from_numpy(archive[k]) for k in archive.files})
assert (
    len(data["x_train"]) == 1600
    and len(data["x_val"]) == 200
    and len(data["x_test"]) == 80
)
assert tuple(data["x_test"].shape[1:]) == (1, 48, 48)
plus = ns.DeceptronNSModel(
    cfg.x_channels,
    cfg.y_channels,
    cfg.hidden_channels,
    cfg.num_res_blocks,
    cfg.negative_slope,
).to(DEVICE)
plus.load_state_dict(
    torch.load(
        ASSETS / "data/checkpoints/navier_stokes_model_plus_jcp.pt",
        map_location="cpu",
        weights_only=True,
    ),
    strict=True,
)
plus.eval().requires_grad_(False)
reference = pd.read_csv(ASSETS / "results/navier_stokes_withheld_t2_per_case.csv")
FIGURE_CASE = 52
protocol = {
    "grid": [48, 48],
    "seed": 7,
    "train_val_test": [1600, 200, 80],
    "observed": "noisy normalized t1 only",
    "withheld": "true t2 at inference",
    "initial_guess": "zero",
    "clamp": [-1, 1],
    "max_outer_iterations": 16,
    "LM": {
        "damping_grid": [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0],
        "validation_cases": np.linspace(0, 199, 20, dtype=int).tolist(),
        "selection": "lowest mean validation initial-state RMSE; ties use mean observed residual, then damping",
        "early_measurement_stop": False,
        "cg_max_iter": cfg.cg_max_iter,
        "cg_tol": cfg.cg_tol,
        "update": "original solve_lm; frozen f(x)[:, :1]; original relaxation and Armijo",
    },
    "DeepONet": {
        "training_input": "both original noisy normalized t1 and t2",
        "deployment_input": "observed t1 and frozen plus.f(zero) t2, identical to FNO",
        "adaptation": "native PyTorch single-output contraction; Conv3d to Conv2d; 2 input channels; 1 output; raw t1 residual skip",
        "coordinates": "periodic sin/cos frequencies 1,2,4,8 in tensor flatten order",
        "epochs": 12,
        "batch_size": 16,
        "optimizer": "AdamW",
        "weight_decay": 0.01,
        "selection": "mean full-observation validation state RMSE; test withheld until selection",
        "trials": [
            {"width": 16, "rank": 96, "lr": 1e-3},
            {"width": 24, "rank": 96, "lr": 1e-3},
            {"width": 16, "rank": 192, "lr": 1e-3},
            {"width": 16, "rank": 96, "lr": 3e-4},
        ],
    },
    "figure_case": FIGURE_CASE,
    "field_cmap": "RdBu_r",
    "field_limits": [-1.1, 1.1],
    "error_cmap": "magma",
    "error_limits": [0, 0.7],
    "rollout": "original numerical solve_navier_stokes_snapshots, t0 to t2",
    "timing": "GPU synchronized inverse/inference time only; numerical rollout timed separately; archived methods have no matched timing",
    "asset_sha256": hashes,
}
protocol_path = ROOT / "protocol.json"
if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
    raise RuntimeError("Output folder contains a different protocol. Use a new folder.")
protocol_path.write_text(json.dumps(protocol, indent=2))


def sync():
    torch.cuda.synchronize()


def atomic_save(value, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


print("Device:", DEVICE)
print("Verified frozen assets. Dataset:", tuple(data["x_test"].shape))
print("Output:", ROOT)

# %% FROZEN REPLAY CHECK
# Verify that case 52 is the original displayed experiment before adding methods.
x_truth = data["x_test"][FIGURE_CASE : FIGURE_CASE + 1]
y_observed = data["y_noisy_test_norm"][FIGURE_CASE : FIGURE_CASE + 1, :1].to(DEVICE)
zero = torch.zeros_like(x_truth, device=DEVICE)
with torch.no_grad():
    completed = torch.cat((y_observed, plus.f(zero)[:, 1:]), dim=1)
    one = plus.g(completed).clamp(-1, 1)
dipg = replay.solve(plus, y_observed, zero, cfg)
checks = []
for method, field in [("one_shot_plus", one), ("dipg_plus", dipg)]:
    actual = float((field.cpu() - x_truth).square().mean().sqrt())
    expected = float(
        reference.loc[
            (reference.case == FIGURE_CASE) & (reference.method == method), "state_rmse"
        ].iloc[0]
    )
    checks.append(
        {
            "method": method,
            "actual_state_rmse": actual,
            "archived_state_rmse": expected,
            "difference": abs(actual - expected),
        }
    )
check_table = pd.DataFrame(checks)
check_table.to_csv(ROOT / "frozen_replay_check.csv", index=False)
print(check_table.to_string(index=False))
if check_table.difference.max() > 2e-4:
    raise RuntimeError("The frozen case exceeds the reference tolerance.")
_, truth_check = ns.solve_navier_stokes_snapshots(x_truth[0, 0].numpy(), cfg)
np.testing.assert_allclose(
    truth_check, data["y_clean_test"][FIGURE_CASE, 1].numpy(), atol=1e-6, rtol=0
)
print("Original case, frozen reconstruction and numerical rollout verified.")
del dipg, one
if args.check:
    raise SystemExit(0)


# %% LM VALIDATION
# The archived partial-observation replay uses a 16-iteration budget, with no residual stop.
# Keep original LM equations and CG; restrict its observation operator to t1.
def observed_forward(x):
    return plus.f(x)[:, :1]


def run_lm(observation, damping):
    settings = replace(
        cfg, max_iterations=16, tolerance_eps=0.0, lm_damping=float(damping)
    )
    initial = torch.zeros((1, 1, cfg.nx, cfg.ny), device=DEVICE)
    sync()
    started = time.perf_counter()
    result = ns.solve_lm(observed_forward, observation.to(DEVICE), initial, settings)
    sync()
    elapsed = time.perf_counter() - started
    result["synchronized_inverse_seconds"] = elapsed
    return result


lm_rows_path = ROOT / "lm_validation_per_case.csv"
lm_rows = pd.read_csv(lm_rows_path).to_dict("records") if lm_rows_path.exists() else []
completed_lm = {(float(r["damping"]), int(r["case"])) for r in lm_rows}
validation_ids = protocol["LM"]["validation_cases"]
for damping in protocol["LM"]["damping_grid"]:
    for case in validation_ids:
        if (float(damping), case) in completed_lm:
            continue
        result = run_lm(data["y_noisy_val_norm"][case : case + 1, :1], damping)
        error = float(
            (result["x_hat"] - data["x_val"][case : case + 1]).square().mean().sqrt()
        )
        if not np.isfinite(error):
            raise RuntimeError("Nonfinite LM validation result.")
        lm_rows.append(
            {
                "damping": damping,
                "case": case,
                "state_rmse": error,
                "observed_residual": result["final_residual"],
                "reported_iters": result["iters"],
                "inverse_seconds": result["synchronized_inverse_seconds"],
            }
        )
        pd.DataFrame(lm_rows).to_csv(lm_rows_path, index=False)
    print("LM damping complete:", damping, flush=True)
lm_validation = pd.DataFrame(lm_rows)
lm_summary = lm_validation.groupby("damping", as_index=False).agg(
    cases=("case", "size"),
    state_rmse=("state_rmse", "mean"),
    observed_residual=("observed_residual", "mean"),
    inverse_seconds=("inverse_seconds", "mean"),
)
assert (lm_summary.cases == 20).all()
lm_summary = lm_summary.sort_values(["state_rmse", "observed_residual", "damping"])
lm_summary.to_csv(ROOT / "lm_validation_summary.csv", index=False)
SELECTED_DAMPING = float(lm_summary.iloc[0].damping)
(ROOT / "selected_lm.json").write_text(
    json.dumps(
        {"damping": SELECTED_DAMPING, "selection": protocol["LM"]["selection"]},
        indent=2,
    )
)
print(lm_summary.to_string(index=False))
print("Selected damping:", SELECTED_DAMPING)


# %% DEEPONET DEFINITION
# Equivalent single-output branch/trunk contraction to the supplied 3D design.
def coordinates_2d():
    axis = torch.arange(cfg.nx, dtype=torch.float32) / cfg.nx
    xy = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1).reshape(-1, 2)
    phase = (
        2 * torch.pi * xy[:, :, None] * torch.tensor([1, 2, 4, 8], dtype=torch.float32)
    )
    return torch.cat((phase.sin(), phase.cos()), dim=-1).flatten(1)


class DeepONet2D(nn.Module):
    def __init__(self, width, rank):
        super().__init__()
        w = width
        self.branch = nn.Sequential(
            nn.Conv2d(2, w, 3, stride=2, padding=1, padding_mode="circular"),
            nn.GELU(),
            nn.Conv2d(w, 2 * w, 3, stride=2, padding=1, padding_mode="circular"),
            nn.GELU(),
            nn.Conv2d(2 * w, 4 * w, 3, stride=2, padding=1, padding_mode="circular"),
            nn.GELU(),
            nn.Conv2d(4 * w, 4 * w, 3, stride=2, padding=1, padding_mode="circular"),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(4 * w * 3 * 3, 256),
            nn.GELU(),
            nn.Linear(256, rank),
        )
        self.trunk = nn.Sequential(
            nn.Linear(16, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, rank),
        )
        self.bias = nn.Parameter(torch.zeros(()))
        self.register_buffer("coordinates", coordinates_2d())
        self.register_buffer("t1_mean", data["y_mean"][:, :1].clone())
        self.register_buffer("t1_std", data["y_std"][:, :1].clone())
        for layer in self.trunk:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.branch[-1].weight)
        nn.init.zeros_(self.branch[-1].bias)

    def forward(self, inputs):
        basis = torch.tanh(self.trunk(self.coordinates))
        correction = (self.branch(inputs) @ basis.T + self.bias).reshape(-1, 1, 48, 48)
        raw_t1 = inputs[:, :1] * self.t1_std + self.t1_mean
        return raw_t1 + correction


@torch.no_grad()
def deep_validation(model, partial=False):
    model.eval()
    values = []
    for start in range(0, 200, 16):
        inputs = data["y_noisy_val_norm"][start : start + 16].to(DEVICE)
        truth = data["x_val"][start : start + 16].to(DEVICE)
        if partial:
            with torch.no_grad():
                completion = plus.f(torch.zeros_like(truth))[:, 1:]
            inputs = torch.cat((inputs[:, :1], completion), dim=1)
        prediction = model(inputs).clamp(-1, 1)
        values.extend(
            (prediction - truth).square().flatten(1).mean(1).sqrt().cpu().tolist()
        )
    return float(np.mean(values))


# %% DEEPONET TRAINING
trial_rows = []
for index, trial in enumerate(protocol["DeepONet"]["trials"]):
    random.seed(9)
    np.random.seed(9)
    torch.manual_seed(9)
    torch.cuda.manual_seed_all(9)
    model = DeepONet2D(trial["width"], trial["rank"]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=trial["lr"], weight_decay=0.01)
    loader = DataLoader(
        TensorDataset(data["y_noisy_train_norm"], data["x_train"]),
        batch_size=16,
        shuffle=True,
        generator=torch.Generator().manual_seed(9),
    )
    trial_path = ROOT / f"deeponet_trial_{index}.pt"
    history = []
    best = float("inf")
    best_epoch = 0
    best_state = None
    start_epoch = 1
    if trial_path.exists():
        saved = torch.load(trial_path, map_location="cpu", weights_only=False)
        if saved["trial"] != trial:
            raise RuntimeError("DeepONet checkpoint trial differs.")
        model.load_state_dict(saved["current_state"])
        optimizer.load_state_dict(saved["optimizer"])
        history = saved["history"]
        best = saved["best"]
        best_epoch = saved["best_epoch"]
        best_state = saved["best_state"]
        start_epoch = saved["epoch"] + 1
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        loader.generator.set_state(saved["loader_rng"])
    for epoch in range(start_epoch, protocol["DeepONet"]["epochs"] + 1):
        model.train()
        loss_sum = 0.0
        count = 0
        sync()
        started = time.perf_counter()
        for inputs, truth in loader:
            inputs, truth = inputs.to(DEVICE), truth.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(inputs)
            loss = F.mse_loss(prediction, truth)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite DeepONet loss.")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(inputs)
            count += len(inputs)
        val = deep_validation(model)
        if val < best:
            best = val
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        sync()
        history.append(
            {
                "epoch": epoch,
                "train_mse": loss_sum / count,
                "validation_state_rmse": val,
                "epoch_seconds": time.perf_counter() - started,
            }
        )
        atomic_save(
            {
                "trial": trial,
                "epoch": epoch,
                "current_state": {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                },
                "optimizer": optimizer.state_dict(),
                "history": history,
                "best": best,
                "best_epoch": best_epoch,
                "best_state": best_state,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
                "loader_rng": loader.generator.get_state(),
            },
            trial_path,
        )
        pd.DataFrame(history).to_csv(
            ROOT / f"deeponet_trial_{index}_history.csv", index=False
        )
        print(
            f"DeepONet {index} | epoch {epoch:02d} | train MSE {loss_sum / count:.6f} | validation RMSE {val:.6f}",
            flush=True,
        )
    trial_rows.append(
        {
            "trial": index,
            **trial,
            "best_epoch": best_epoch,
            "validation_state_rmse": best,
        }
    )
    del model, optimizer
    torch.cuda.empty_cache()
deep_trials = pd.DataFrame(trial_rows).sort_values(["validation_state_rmse", "trial"])
deep_trials.to_csv(ROOT / "deeponet_validation_trials.csv", index=False)
selected = deep_trials.iloc[0]
selected_checkpoint = torch.load(
    ROOT / f"deeponet_trial_{int(selected.trial)}.pt",
    map_location="cpu",
    weights_only=False,
)
deeponet = DeepONet2D(int(selected.width), int(selected["rank"])).to(DEVICE)
deeponet.load_state_dict(selected_checkpoint["best_state"])
deeponet.eval().requires_grad_(False)
atomic_save(
    {
        "state_dict": selected_checkpoint["best_state"],
        "selected": selected.to_dict(),
        "protocol": protocol["DeepONet"],
    },
    ROOT / "deeponet_selected.pt",
)
print(deep_trials.to_string(index=False))
print(
    "Selected-model missing-t2 validation RMSE:",
    deep_validation(deeponet, partial=True),
)
print("Selection complete; no test predictions used for tuning.")


initial_dir = ROOT
EXT_ROOT = initial_dir / "validation_extension_60epochs"
EXT_ROOT.mkdir(parents=True, exist_ok=True)

TOTAL_EPOCHS = 60
trials = protocol["DeepONet"]["trials"]

extension_settings = {
    "total_deeponet_epochs": TOTAL_EPOCHS,
    "additional_lm_damping": [1e-6, 1e-7],
    "training_and_selection": "Original rules unchanged",
    "lm_outer_iteration_budget": 16,
    "source_run": str(initial_dir),
}

settings_path = EXT_ROOT / "extension_settings.json"
if settings_path.exists():
    if json.loads(settings_path.read_text()) != extension_settings:
        raise RuntimeError("Extension folder contains different settings.")
else:
    settings_path.write_text(json.dumps(extension_settings, indent=2))

# ------------------------------------------------------------
# 1. Continue all four DeepONet trials to 60 total epochs.
# ------------------------------------------------------------
trial_rows = []

for index, trial in enumerate(trials):
    extension_checkpoint = EXT_ROOT / f"deeponet_trial_{index}.pt"
    original_checkpoint = initial_dir / f"deeponet_trial_{index}.pt"
    resume_path = (
        extension_checkpoint if extension_checkpoint.exists() else original_checkpoint
    )

    saved = torch.load(resume_path, map_location="cpu", weights_only=False)
    if saved["trial"] != trial:
        raise RuntimeError(f"Trial configuration differs: {resume_path}")

    random.seed(9)
    np.random.seed(9)
    torch.manual_seed(9)
    torch.cuda.manual_seed_all(9)

    model = DeepONet2D(trial["width"], trial["rank"]).to(DEVICE)
    model.load_state_dict(saved["current_state"])

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=trial["lr"],
        weight_decay=0.01,
    )
    optimizer.load_state_dict(saved["optimizer"])

    loader = DataLoader(
        TensorDataset(
            data["y_noisy_train_norm"],
            data["x_train"],
        ),
        batch_size=16,
        shuffle=True,
        generator=torch.Generator().manual_seed(9),
    )

    history = list(saved["history"])
    best = float(saved["best"])
    best_epoch = int(saved["best_epoch"])
    best_state = saved["best_state"]
    start_epoch = int(saved["epoch"]) + 1

    # Resume the original stochastic sequence.
    torch.set_rng_state(saved["torch_rng"])
    torch.cuda.set_rng_state_all(saved["cuda_rng"])
    loader.generator.set_state(saved["loader_rng"])

    for epoch in range(start_epoch, TOTAL_EPOCHS + 1):
        model.train()
        loss_sum = 0.0
        count = 0

        sync()
        started = time.perf_counter()

        for inputs, truth in loader:
            inputs = inputs.to(DEVICE)
            truth = truth.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)
            prediction = model(inputs)
            loss = F.mse_loss(prediction, truth)

            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite DeepONet training loss.")

            loss.backward()
            optimizer.step()

            loss_sum += float(loss.detach()) * len(inputs)
            count += len(inputs)

        # Same full-observation validation rule as before.
        val = deep_validation(model)
        if not np.isfinite(val):
            raise RuntimeError("Nonfinite DeepONet validation error.")

        if val < best:
            best = val
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        sync()
        history.append(
            {
                "epoch": epoch,
                "train_mse": loss_sum / count,
                "validation_state_rmse": val,
                "epoch_seconds": time.perf_counter() - started,
            }
        )

        atomic_save(
            {
                "trial": trial,
                "epoch": epoch,
                "current_state": {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                },
                "optimizer": optimizer.state_dict(),
                "history": history,
                "best": best,
                "best_epoch": best_epoch,
                "best_state": best_state,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
                "loader_rng": loader.generator.get_state(),
            },
            extension_checkpoint,
        )

        pd.DataFrame(history).to_csv(
            EXT_ROOT / f"deeponet_trial_{index}_history.csv",
            index=False,
        )

        if epoch % 5 == 0 or epoch == start_epoch:
            print(
                f"DeepONet {index} | epoch {epoch:02d} | "
                f"validation RMSE {val:.6f} | best {best:.6f}",
                flush=True,
            )

    trial_rows.append(
        {
            "trial": index,
            **trial,
            "best_epoch": best_epoch,
            "validation_state_rmse": best,
        }
    )

    del model, optimizer, loader, saved
    torch.cuda.empty_cache()

deep_trials_extended = pd.DataFrame(trial_rows).sort_values(
    ["validation_state_rmse", "trial"]
)
deep_trials_extended.to_csv(EXT_ROOT / "deeponet_validation_trials.csv", index=False)

selected = deep_trials_extended.iloc[0]
selected_checkpoint = torch.load(
    EXT_ROOT / f"deeponet_trial_{int(selected['trial'])}.pt",
    map_location="cpu",
    weights_only=False,
)

deeponet = DeepONet2D(int(selected["width"]), int(selected["rank"])).to(DEVICE)
deeponet.load_state_dict(selected_checkpoint["best_state"])
deeponet.eval().requires_grad_(False)

atomic_save(
    {
        "state_dict": selected_checkpoint["best_state"],
        "selected": selected.to_dict(),
        "total_epochs": TOTAL_EPOCHS,
        "selection": protocol["DeepONet"]["selection"],
    },
    EXT_ROOT / "deeponet_selected.pt",
)

print("\nEXTENDED DEEPONET VALIDATION")
print(deep_trials_extended.to_string(index=False))

# ------------------------------------------------------------
# 2. Extend LM damping search on the same 20 validation cases.
# ------------------------------------------------------------
lm_extra_path = EXT_ROOT / "lm_additional_validation_per_case.csv"
lm_extra_rows = (
    pd.read_csv(lm_extra_path).to_dict("records") if lm_extra_path.exists() else []
)
completed = {(float(row["damping"]), int(row["case"])) for row in lm_extra_rows}

for damping in [1e-6, 1e-7]:
    for case in protocol["LM"]["validation_cases"]:
        if (float(damping), int(case)) in completed:
            continue

        result = run_lm(
            data["y_noisy_val_norm"][case : case + 1, :1],
            damping,
        )
        error = float(
            (result["x_hat"] - data["x_val"][case : case + 1]).square().mean().sqrt()
        )
        if not np.isfinite(error):
            raise RuntimeError("Nonfinite LM validation error.")

        lm_extra_rows.append(
            {
                "damping": damping,
                "case": case,
                "state_rmse": error,
                "observed_residual": result["final_residual"],
                "reported_iters": result["iters"],
                "inverse_seconds": result["synchronized_inverse_seconds"],
            }
        )
        pd.DataFrame(lm_extra_rows).to_csv(lm_extra_path, index=False)

    print("Additional LM damping complete:", damping, flush=True)

lm_validation_extended = pd.concat(
    [
        pd.read_csv(initial_dir / "lm_validation_per_case.csv"),
        pd.DataFrame(lm_extra_rows),
    ],
    ignore_index=True,
)

if lm_validation_extended.duplicated(["damping", "case"]).any():
    raise RuntimeError("Duplicate LM validation entries.")

lm_summary_extended = (
    lm_validation_extended.groupby("damping", as_index=False)
    .agg(
        cases=("case", "size"),
        state_rmse=("state_rmse", "mean"),
        observed_residual=("observed_residual", "mean"),
        inverse_seconds=("inverse_seconds", "mean"),
    )
    .sort_values(["state_rmse", "observed_residual", "damping"])
)
assert (lm_summary_extended["cases"] == 20).all()

lm_validation_extended.to_csv(EXT_ROOT / "lm_validation_per_case.csv", index=False)
lm_summary_extended.to_csv(EXT_ROOT / "lm_validation_summary.csv", index=False)

SELECTED_DAMPING = float(lm_summary_extended.iloc[0]["damping"])
(EXT_ROOT / "selected_lm.json").write_text(
    json.dumps(
        {
            "damping": SELECTED_DAMPING,
            "selection": protocol["LM"]["selection"],
        },
        indent=2,
    )
)

print("\nEXTENDED LM VALIDATION")
print(lm_summary_extended.to_string(index=False))
print("\nSelected damping:", SELECTED_DAMPING)

# Freeze selections before any new test evaluation.
selection_record = {
    "deeponet": selected.to_dict(),
    "lm_damping": SELECTED_DAMPING,
    "extension": extension_settings,
}
(EXT_ROOT / "frozen_validation_selection.json").write_text(
    json.dumps(selection_record, indent=2)
)
(EXT_ROOT / "protocol.json").write_text(
    json.dumps(
        {
            "original_protocol": protocol,
            "extension": extension_settings,
            "selected": selection_record,
        },
        indent=2,
    )
)


ROOT = EXT_ROOT
# %% TEST AND EXPORT

fields_dir = ROOT / "fields"
fields_dir.mkdir(exist_ok=True)

results_path = ROOT / "added_methods_per_case.csv"
rows = pd.read_csv(results_path).to_dict("records") if results_path.exists() else []
completed_tests = {(str(r["method"]), int(r["case"])) for r in rows}
# Warm up without using test data.
with torch.no_grad():
    deeponet(data["y_noisy_val_norm"][:1].to(DEVICE))
_ = run_lm(data["y_noisy_val_norm"][:1, :1], SELECTED_DAMPING)
for case in range(80):
    observed = data["y_noisy_test_norm"][case : case + 1, :1].to(DEVICE)
    truth = data["x_test"][case : case + 1]
    withheld = data["y_clean_test"][case, 1].numpy()
    for name in ["Tuned LM", "DeepONet"]:
        if (name, case) in completed_tests:
            continue
        if name == "Tuned LM":
            result = run_lm(observed, SELECTED_DAMPING)
            recovered = result["x_hat"][0, 0].numpy()
            inverse_seconds = result["synchronized_inverse_seconds"]
            residual = float(result["final_residual"])
            iterations = int(result["iters"])
        else:
            sync()
            started = time.perf_counter()
            with torch.no_grad():
                zero = torch.zeros_like(truth, device=DEVICE)
                completed = torch.cat((observed, plus.f(zero)[:, 1:]), dim=1)
                prediction = deeponet(completed).clamp(-1, 1)
            sync()
            inverse_seconds = time.perf_counter() - started
            recovered = prediction[0, 0].cpu().numpy()
            with torch.no_grad():
                residual = float(
                    (observed_forward(prediction) - observed).square().mean().sqrt()
                )
            iterations = 1
        started = time.perf_counter()
        _, rollout = ns.solve_navier_stokes_snapshots(recovered, cfg)
        rollout_seconds = time.perf_counter() - started
        state_rmse = float(np.sqrt(np.mean((recovered - truth[0, 0].numpy()) ** 2)))
        t2_rmse = float(np.sqrt(np.mean((rollout - withheld) ** 2)))
        if not np.isfinite([state_rmse, t2_rmse]).all():
            raise RuntimeError("Nonfinite evaluation.")
        stem = "tuned_lm" if name == "Tuned LM" else "deeponet"
        np.savez_compressed(
            fields_dir / f"{stem}_{case:02d}.npz",
            recovered_t0=recovered,
            predicted_t2=rollout,
            truth_t0=truth[0, 0].numpy(),
            truth_t2=withheld,
        )
        rows.append(
            {
                "case": case,
                "method": name,
                "state_rmse": state_rmse,
                "withheld_t2_rmse": t2_rmse,
                "inverse_seconds": inverse_seconds,
                "rollout_seconds": rollout_seconds,
                "observed_residual": residual,
                "reported_iters": iterations,
            }
        )
        pd.DataFrame(rows).to_csv(results_path, index=False)
    if (case + 1) % 10 == 0:
        print("Test cases saved:", case + 1, "/ 80", flush=True)
added = pd.DataFrame(rows)
original = reference.copy()
original["method"] = original["method"].replace(
    {
        "fno": "FNO",
        "one_shot_plus": "One-shot (+JCP)",
        "dipg_plus": "D-IPG (+JCP)",
        "dipg_minus": "D-IPG (-JCP)",
    }
)
combined = pd.concat([original, added], ignore_index=True)
combined.to_csv(ROOT / "all_methods_per_case.csv", index=False)
summary = combined.groupby("method", as_index=False).agg(
    cases=("case", "size"),
    mean_state_rmse=("state_rmse", "mean"),
    sd_state_rmse_across_cases=("state_rmse", "std"),
    mean_withheld_t2_rmse=("withheld_t2_rmse", "mean"),
    sd_withheld_t2_rmse_across_cases=("withheld_t2_rmse", "std"),
)
summary.to_csv(ROOT / "all_methods_summary.csv", index=False)
added.groupby("method", as_index=False).agg(
    mean_inverse_seconds=("inverse_seconds", "mean"),
    mean_rollout_seconds=("rollout_seconds", "mean"),
).to_csv(ROOT / "added_method_times.csv", index=False)
combined.loc[combined.case == FIGURE_CASE].to_csv(
    ROOT / "figure_case52_numbers.csv", index=False
)
print(summary.to_string(index=False))
