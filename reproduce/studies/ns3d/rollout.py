"""Pseudo-spectral withheld-time rollout of saved velocity reconstructions."""

import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from types import FunctionType


def project(u_hat):
    return u_hat - wave * ((wave * u_hat).sum(dim=0) / safe_k_squared)


def projected_fft(field):
    u = torch.as_tensor(field, device=rollout_device, dtype=torch.float32)
    assert u.shape == (3, n, n, n), u.shape
    return project(torch.fft.rfftn(u, dim=dims, norm="forward")) * dealias


def rhs(u_hat):
    u = torch.fft.irfftn(u_hat, s=(n, n, n), dim=dims, norm="forward")
    omega_hat = 1j * torch.linalg.cross(complex_wave, u_hat, dim=0)
    omega = torch.fft.irfftn(omega_hat, s=(n, n, n), dim=dims, norm="forward")
    nonlinear_hat = torch.fft.rfftn(
        torch.linalg.cross(u, omega, dim=0), dim=dims, norm="forward"
    )
    return project(nonlinear_hat) * dealias - nu * k_squared * u_hat


def advance(u_hat, duration, max_dt):
    steps = max(1, math.ceil(duration / max_dt))
    dt = duration / steps
    for _ in range(steps):
        stage1 = u_hat + dt * rhs(u_hat)
        stage2 = 0.75 * u_hat + 0.25 * (stage1 + dt * rhs(stage1))
        u_hat = (u_hat + 2 * (stage2 + dt * rhs(stage2))) / 3
    return u_hat


def spectral_power(u_hat):
    return u_hat.abs().square().sum(dim=0) * rfft_weight


def relative_errors(estimate, truth):
    error_power = spectral_power(estimate - truth)
    truth_power = spectral_power(truth)
    velocity = (error_power.sum() / truth_power.sum()).sqrt().item()
    vorticity = (
        ((k_squared * error_power).sum() / (k_squared * truth_power).sum())
        .sqrt()
        .item()
    )
    return velocity, vorticity


def energy_spectrum(u_hat):
    shell_energy = torch.bincount(
        shell_index.flatten(),
        weights=(0.5 * spectral_power(u_hat)).flatten(),
    )
    # Compare only complete spherical shells within the dealiased grid.
    return shell_energy[: n // 3 + 1].cpu().numpy()


def operators(resolution, viscosity, device):
    n = resolution
    nu = viscosity
    rollout_device = device
    dims = (-3, -2, -1)
    kz, ky, kx = torch.meshgrid(
        torch.fft.fftfreq(n, d=1 / n, device=rollout_device),
        torch.fft.fftfreq(n, d=1 / n, device=rollout_device),
        torch.fft.rfftfreq(n, d=1 / n, device=rollout_device),
        indexing="ij",
    )
    wave = torch.stack((kx, ky, kz))
    k_squared = wave.square().sum(dim=0)
    safe_k_squared = k_squared.clamp_min(1)
    dealias = (wave.abs() <= n // 3).all(dim=0)
    complex_wave = wave.to(torch.complex64)

    # Real FFT stores only one half of the last Fourier axis.
    rfft_weight = torch.full((n // 2 + 1,), 2.0, device=rollout_device)
    rfft_weight[0] = rfft_weight[-1] = 1.0
    shell_index = (k_squared.sqrt() + 0.5).floor().long()
    namespace = dict(globals(), **locals())
    names = [
        "project",
        "projected_fft",
        "rhs",
        "advance",
        "spectral_power",
        "relative_errors",
        "energy_spectrum",
    ]
    for name in names:
        f = globals()[name]
        namespace[name] = FunctionType(f.__code__, namespace, name, f.__defaults__)
    return namespace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fields", type=Path, nargs="+", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--viscosity", type=float, default=0.0022)
    p.add_argument("--max-dt", type=float, default=0.0025)
    p.add_argument("--step-check", action="store_true")
    a = p.parse_args()
    if a.max_dt <= 0 or a.viscosity < 0:
        p.error("Invalid time step or viscosity")
    device = torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is unavailable")
    a.output_dir.mkdir(parents=True, exist_ok=True)
    if (a.output_dir / "rollout_metrics.csv").exists():
        raise FileExistsError("Choose a new output directory")
    rows = []
    checks = []
    methods = {
        "truth_t0": "DNS t0",
        "dipg_plus_jcp": "D-IPG (+JCP)",
        "dipg_minus_jcp": "D-IPG (-JCP)",
        "tuned_lm": "Tuned LM",
        "fno": "FNO",
        "deeponet": "DeepONet",
        "noisy_t1": "Copy noisy t1",
        "gauss_newton": "GN",
    }
    with torch.no_grad():
        for path in a.fields:
            with np.load(path, allow_pickle=False) as f:
                truth = f["truth_t0"]
                n = truth.shape[-1]
                op = operators(n, a.viscosity, device)
                duration = float(f["times"][2] - f["times"][0])
                if duration <= 0:
                    raise ValueError("Invalid physical times")
                ref = op["projected_fft"](f["clean_t2"])
                if a.step_check:
                    start = op["projected_fft"](truth)
                    fine = op["advance"](start, duration, a.max_dt)
                    coarse = op["advance"](start, duration, 2 * a.max_dt)
                    v, w = op["relative_errors"](coarse, fine)
                    checks.append(
                        dict(
                            case=path.name,
                            velocity_step_difference=v,
                            vorticity_step_difference=w,
                        )
                    )
                for key, label in methods.items():
                    if key not in f:
                        continue
                    final = op["advance"](
                        op["projected_fft"](f[key]), duration, a.max_dt
                    )
                    if not torch.isfinite(final).all():
                        raise FloatingPointError("Nonfinite rollout")
                    v, w = op["relative_errors"](final, ref)
                    rows.append(
                        dict(
                            case=path.name,
                            method=label,
                            resolution=n,
                            velocity_error_t2=v,
                            vorticity_error_t2=w,
                        )
                    )
            pd.DataFrame(rows).to_csv(a.output_dir / "rollout_metrics.csv", index=False)
            print(path.name, "complete", flush=True)
    if checks:
        pd.DataFrame(checks).to_csv(a.output_dir / "time_step_checks.csv", index=False)
    (a.output_dir / "settings.json").write_text(
        json.dumps(
            dict(
                viscosity=a.viscosity,
                max_dt=a.max_dt,
                box_length=2 * math.pi,
                spatial_order="z,y,x",
                component_order="u_x,u_y,u_z",
                dealiasing="componentwise n//3 cutoff; recorded notebook convention",
                reference="projected, dealiased clean t2",
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
