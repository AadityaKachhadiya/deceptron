"""Replay the frozen 64³ or 128³ full-volume inverse benchmark."""

import argparse, json, hashlib
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import torch
from models import ForwardSurrogate, ReverseSurrogate
from data import Cases, SCALE
from solvers import bind
import baselines

NAMES = {
    "dipg": "D-IPG (+JCP)",
    "dipg-minus": "D-IPG (-JCP)",
    "lm": "Tuned LM",
    "identity": "Copy t1",
    "one-shot": "One-shot (+JCP)",
    "fno": "FNO",
    "deeponet": "DeepONet",
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resolution", type=int, choices=[64, 128], required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--observations", type=Path, help="64³ saved test_observations.npz")
    p.add_argument(
        "--observation-protocol", type=Path, help="64³ original plane/noise JSON"
    )
    p.add_argument(
        "--methods",
        nargs="+",
        choices=list(NAMES),
        default=["dipg", "lm", "identity", "one-shot", "fno", "deeponet"],
    )
    p.add_argument(
        "--cases", type=int, help="Number of frozen test windows; omit for all 138"
    )
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--output-dir", type=Path, default=Path("runs/ns3d"))
    p.add_argument("--save-fields", action="store_true")
    p.add_argument("--chunk-size", type=int, default=16384)
    p.add_argument(
        "--rollout-inputs",
        action="store_true",
        help="Save the 15 paired fields for the independent 128³ flow calculation",
    )
    args = p.parse_args()
    if args.rollout_inputs and (args.resolution != 128 or args.cases is not None):
        p.error("Use --rollout-inputs with resolution 128 and omit --cases.")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is unavailable")
    if args.cases is not None and args.cases < 1:
        p.error("--cases must be positive")
    if args.chunk_size < 1:
        p.error("--chunk-size must be positive")
    device = torch.device(args.device)
    torch.manual_seed(7)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    protocol = json.loads(args.protocol.read_text())
    n = args.resolution
    if n == 128:
        settings = dict(
            measurement_rmse_target=protocol["measurement_target"],
            lm_damping_unnormalized=protocol["lm_damping"],
            max_outer_steps=16,
            max_backtracks=8,
            dipg_alpha0=1.6,
            dipg_relaxation=0.4,
            armijo_c=1e-4,
        )
        records = {
            k: {"filename": k, "sha256": v}
            for k, v in protocol["checkpoint_sha256"].items()
        }
        names = dict(
            forward="forward_surrogate_128.pt",
            reverse_plus_jcp="reverse_128_plus_jcp.pt",
            reverse_minus_jcp="reverse_128_minus_jcp.pt",
            fno="fno_128.pt",
            deeponet="deeponet_128_lr1e4.pt",
        )
    else:
        if protocol["grid_size"] != 64:
            p.error("Protocol resolution differs")
        settings = protocol["iterative_solvers"]
        records = protocol["checkpoints"]
        names = {k: k for k in records}
    dataset = Cases(
        args.data_root, n, protocol, args.observations, args.observation_protocol
    )
    count = len(dataset) if args.cases is None else min(args.cases, len(dataset))
    hashes = {}

    def load(name, metadata=False):
        entry = records[names[name]]
        filename = entry["filename"]
        path = args.checkpoint_dir / filename
        if not path.is_file():
            matches = list(args.checkpoint_dir.rglob(filename))
            if len(matches) != 1:
                raise FileNotFoundError("Expected one checkpoint: " + filename)
            path = matches[0]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != entry["sha256"]:
            raise ValueError("Checkpoint hash differs: " + filename)
        hashes[filename] = digest
        return torch.load(path, map_location="cpu", weights_only=not metadata)

    def weights(saved):
        return saved.get("state_dict", saved)

    def restore(cls, saved):
        sd = weights(saved)
        width = int(saved.get("width", sd["lift.weight"].shape[0]))
        m = cls(width=width)
        m.load_state_dict(sd)
        return m.to(device).eval().requires_grad_(False)

    forward = restore(ForwardSurrogate, load("forward"))
    reverse = {}
    if set(args.methods) & {"dipg", "one-shot"}:
        reverse["+JCP"] = restore(ReverseSurrogate, load("reverse_plus_jcp"))
    if "dipg-minus" in args.methods:
        reverse["-JCP"] = restore(ReverseSurrogate, load("reverse_minus_jcp"))
    fno = None
    deep = None
    if "fno" in args.methods:
        saved = load("fno", metadata=True)
        config = (
            saved.get("config")
            if n == 128
            else dict(
                n_modes=(protocol["fno"]["modes_per_axis"],) * 3,
                hidden_channels=protocol["fno"]["width"],
                in_channels=5,
                out_channels=3,
                n_layers=4,
            )
        )
        if not config:
            raise ValueError("128³ FNO checkpoint has no architecture configuration")
        fno = baselines.fno(config, device)
        fno.load_state_dict(weights(saved))
        fno.eval().requires_grad_(False)
    if "deeponet" in args.methods:
        saved = load("deeponet")
        width, rank = (
            (16, 96)
            if n == 128
            else (
                protocol["deeponet"]["branch_width"],
                protocol["deeponet"]["basis_size"],
            )
        )
        dm = baselines.deeponet(n, width, rank, device)
        dm.load_state_dict(weights(saved))
        dm.eval().requires_grad_(False)
        deep = baselines.DeepPrediction(dm, n, rank, device, args.chunk_size)
    dipg, lm = bind(forward, n, SCALE, settings)
    target = float(settings["measurement_rmse_target"])
    damping = float(settings["lm_damping_unnormalized"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if (args.output_dir / "per_window.csv").exists():
        raise FileExistsError(
            "Choose a new --output-dir; existing results are not overwritten"
        )

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def prediction(method, initial, lags, obs):
        if method in ["dipg", "dipg-minus"]:
            model = reverse["+JCP" if method == "dipg" else "-JCP"]
            result = (
                dipg(initial, lags, obs, model)
                if n == 128
                else dipg(initial, lags, obs, model, target)
            )
            return result[0], result[1]
        if method == "lm":
            with torch.no_grad():
                result = (
                    lm(initial, lags, obs, damping)
                    if n == 128
                    else lm(initial, lags, obs, damping, target)
                )
            return result[0], result[1]
        with torch.no_grad():
            if method == "identity":
                return obs, 0
            if method == "one-shot":
                pair = forward(initial, lags).clone()
                pair[:, 0] = obs
                return reverse["+JCP"](pair, lags), 0
            if method == "fno":
                return obs + fno(baselines.inputs(obs, lags)), 0
            return deep(obs, lags), 0

    # Explicit warm-up on the first selected test input is untimed and does not select any parameter.
    _, lags, obs = tuple(v.to(device) for v in dataset[0])
    initial = torch.zeros_like(obs)
    if deep:
        deep.check(obs, lags)
    for method in args.methods:
        prediction(method, initial, lags, obs)
    sync()
    rows = []
    method_keys = {
        "dipg": "dipg_plus_jcp",
        "dipg-minus": "dipg_minus_jcp",
        "lm": "tuned_lm",
        "identity": "noisy_t1",
        "fno": "fno",
        "deeponet": "deeponet",
    }
    for sid in range(count):
        save_pair = args.rollout_inputs and sid % 46 in (0, 11, 22, 34, 45)
        if save_pair:
            ids = dataset.ids[sid]
            fields = dict(
                times=dataset.times[ids],
                truth_t0=dataset.frame(ids[0]),
                clean_t2=dataset.frame(ids[2]),
            )
        truth, lags, obs = tuple(v.to(device) for v in dataset[sid])
        initial = torch.zeros_like(obs)
        shift = sid % len(args.methods)
        order = args.methods[shift:] + args.methods[:shift]
        for method in order:
            sync()
            start = perf_counter()
            estimate, steps = prediction(method, initial, lags, obs)
            sync()
            elapsed = perf_counter() - start
            with torch.no_grad():
                error = float((estimate - truth).norm() / truth.norm().clamp_min(1e-12))
                measurement = (
                    float((forward(estimate, lags)[:, 0] - obs).square().mean().sqrt())
                    * SCALE
                )
            if not np.isfinite([error, measurement]).all():
                raise FloatingPointError("Nonfinite evaluation")
            rows.append(
                dict(
                    window=sid,
                    seed=int(dataset.seeds[sid]),
                    method=NAMES[method],
                    state_error=error,
                    measurement_rmse=measurement,
                    target_hit=measurement <= target,
                    accepted_steps=steps,
                    time_s=elapsed,
                )
            )
            if save_pair and method in method_keys:
                fields[method_keys[method]] = estimate[0].detach().cpu().numpy() * SCALE
            if args.save_fields:
                np.savez_compressed(
                    args.output_dir / f"window_{sid:03d}_{method}.npz",
                    field=estimate.detach().cpu().numpy() * SCALE,
                    frame_ids=dataset.ids[sid],
                )
            if save_pair and method == order[-1]:
                np.savez(args.output_dir / f"rollout_{sid:03d}.npz", **fields)
            pd.DataFrame(rows).to_csv(args.output_dir / "per_window.csv", index=False)
        print(f"{sid + 1}/{count} windows", flush=True)
    frame = pd.DataFrame(rows)
    frame.groupby("method").agg(
        windows=("window", "count"),
        mean_state_error=("state_error", "mean"),
        target_hits=("target_hit", "sum"),
        mean_time_s=("time_s", "mean"),
    ).to_csv(args.output_dir / "summary.csv")
    (args.output_dir / "run.json").write_text(
        json.dumps(
            dict(
                resolution=n,
                methods=args.methods,
                cases=count,
                device=str(device),
                torch=str(torch.__version__),
                protocol_sha256=hashlib.sha256(args.protocol.read_bytes()).hexdigest(),
                checkpoint_sha256=hashes,
                warmup="first selected test input; untimed; no parameter selection",
                timing="new replay timing; not the archived paper timing",
                scale=SCALE,
                nominal_dt=0.071960,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
