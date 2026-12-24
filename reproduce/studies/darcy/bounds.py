"""Explicit Darcy forward/reverse Jacobian audit of the local GN-deviation bounds.

No training or inverse optimization. Uses all 80 archived true test fields.
"""

from pathlib import Path
from dataclasses import dataclass, asdict
import contextlib, io, json, hashlib, time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
import sys

BASE = Path(__file__).resolve().parent
solver_dir = BASE.parent / "profiles" / "assets" / "darcy"
sys.path.insert(0, str(solver_dir))
from solver import DarcyMultiSourceConfig, DeceptronDarcyModel
import solver

solver.cfg = cfg = DarcyMultiSourceConfig(
    **json.loads((solver_dir / "configuration.json").read_text())
)
OUT = Path("runs/darcy_bounds")
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)
torch.manual_seed(7)
source = BASE.parents[1] / "data" / "darcy2d_dataset_seed7_test.npz"
with np.load(source, allow_pickle=False) as fields:
    data = {
        key: torch.from_numpy(fields[key]) for key in ("x_test", "y_noisy_test_norm")
    }
models = {}
for variant in ["plus", "minus"]:
    model = (
        DeceptronDarcyModel(
            cfg.x_channels,
            cfg.y_channels,
            cfg.hidden_channels,
            cfg.num_res_blocks,
            cfg.negative_slope,
        )
        .double()
        .eval()
    )
    model.load_state_dict(
        torch.load(
            solver_dir / "model.pt"
            if variant == "plus"
            else BASE / "darcy_multisource_model_minus_jcp.pt",
            map_location="cpu",
            weights_only=True,
        ),
        strict=True,
    )
    model.requires_grad_(False)
    models[variant] = model
for key, value in models["plus"].forward_map.state_dict().items():
    assert torch.equal(value, models["minus"].forward_map.state_dict()[key]), (
        "Forward maps differ."
    )
assert tuple(data["x_test"].shape) == (80, 1, 16, 16)


def f(vector):
    return models["plus"].f(vector.reshape(1, 1, 16, 16)).reshape(-1)


def reverse(model, vector):
    return model.g(vector.reshape(1, 4, 16, 16)).reshape(-1)


def norm2(matrix):
    return float(np.linalg.svd(matrix, compute_uv=False)[0])


def norm(vector):
    return float(np.linalg.norm(vector))


def division(a, b):
    return float(a / b) if b > 0 else float("nan")


rows = []
nonlinear_rows = []
checks = []
spectra = {}
directions = {}
started = time.perf_counter()
for case in range(80):
    x = data["x_test"][case].double().reshape(-1)
    y = data["y_noisy_test_norm"][case].double().reshape(-1).numpy()
    with torch.no_grad():
        fx = f(x)
    J = torch.func.jacrev(f, chunk_size=32)(x).detach().numpy()
    U, s, Vt = np.linalg.svd(J, full_matrices=False)
    V = Vt.T
    assert s[-1] > max(J.shape) * np.finfo(np.float64).eps * s[0]
    Jplus = (V / s[None, :]) @ U.T
    r = fx.numpy() - y
    parallel = U @ (U.T @ r)
    perpendicular = r - parallel
    gn = -Jplus @ parallel
    spectra[f"case{case:02d}_J"] = s
    assert norm(Jplus @ perpendicular) <= 1e-10 * max(1, norm(Jplus @ r))
    for variant, model in models.items():

        def g(vector):
            return reverse(model, vector)

        G = torch.func.jacrev(g, chunk_size=32)(fx).detach().numpy()
        E = G @ J - np.eye(256)
        E_singular = np.linalg.svd(E, compute_uv=False)
        G_singular = np.linalg.svd(G, compute_uv=False)
        defect = float(E_singular[0])
        Gnorm = float(G_singular[0])
        inv_sigma = float(1 / s[-1])
        parallel_norm = norm(parallel)
        perp_norm = norm(perpendicular)
        coefficient = defect * inv_sigma
        rhs = coefficient * parallel_norm
        dipg = -G @ parallel
        gap = norm(dipg - gn)
        identity_gap = norm(-E @ (Jplus @ parallel))
        # Restricted operator gap on Range(J), a residual-independent check.
        restricted_gap = norm2(G @ U - V / s[None, :])
        full_dipg = -G @ r
        full_gn = -Jplus @ r
        full_gap = norm(full_dipg - full_gn)
        perpendicular_actual = norm(G @ perpendicular)
        perpendicular_bound = Gnorm * perp_norm
        full_bound = rhs + perpendicular_bound
        spectral_bound = norm(E @ (Jplus @ parallel))
        assert gap <= rhs + 1e-10 * max(1, rhs)
        assert restricted_gap <= coefficient + 1e-10 * max(1, coefficient)
        assert abs(gap - identity_gap) <= 1e-10 * max(1, gap)
        assert full_gap <= full_bound + 1e-10 * max(1, full_bound)
        assert norm(
            (full_dipg - full_gn) - ((dipg - gn) - G @ perpendicular)
        ) < 1e-10 * max(1, full_gap)
        row = {
            "case": case,
            "variant": variant,
            "alpha": 1.0,
            "sigma_max": float(s[0]),
            "sigma_min": float(s[-1]),
            "condition_number_2": float(s[0] / s[-1]),
            "composition_defect_spectral": defect,
            "inverse_sigma_min": inv_sigma,
            "bound_coefficient_defect_over_sigma_min": coefficient,
            "actual_measurement_residual_norm": norm(r),
            "parallel_residual_norm": parallel_norm,
            "perpendicular_residual_norm": perp_norm,
            "perpendicular_fraction": division(perp_norm, norm(r)),
            "linear_dipg_step_norm": norm(dipg),
            "linear_gn_step_norm": norm(gn),
            "linear_parallel_deviation": gap,
            "theorem_parallel_rhs": rhs,
            "parallel_gap_to_bound_ratio": division(gap, rhs),
            "relative_parallel_deviation_vs_gn": division(gap, norm(gn)),
            "restricted_operator_gap": restricted_gap,
            "restricted_operator_bound": coefficient,
            "restricted_operator_gap_to_bound_ratio": division(
                restricted_gap, coefficient
            ),
            "reverse_jacobian_spectral_norm": Gnorm,
            "full_residual_linear_deviation": full_gap,
            "full_residual_rhs": full_bound,
            "full_gap_to_bound_ratio": division(full_gap, full_bound),
            "perpendicular_actual_reverse_action": perpendicular_actual,
            "perpendicular_bound_term": perpendicular_bound,
            "exact_factorization_absolute_error": abs(gap - identity_gap),
            "parallel_bound_pass": gap <= rhs + 1e-10 * max(1, rhs),
            "full_bound_pass": full_gap <= full_bound + 1e-10 * max(1, full_bound),
        }
        rows.append(row)
        spectra[f"case{case:02d}_{variant}_E"] = E_singular
        spectra[f"case{case:02d}_{variant}_G"] = G_singular
        directions[f"case{case:02d}_{variant}_linear_dipg_parallel"] = dipg
        directions[f"case{case:02d}_{variant}_linear_gn_parallel"] = gn
        if case == 0:
            np.savez_compressed(
                OUT / f"case00_explicit_matrices_{variant}.npz",
                J=J,
                G=G,
                Jplus=Jplus,
                E=E,
                r=r,
                r_parallel=parallel,
                r_perp=perpendicular,
            )
            rng = np.random.default_rng(7)
            for index in range(3):
                vector = rng.normal(size=1024)
                vector /= norm(vector)
                v = torch.tensor(vector, dtype=torch.float64)
                for h in [1e-4, 1e-5, 1e-6]:
                    with torch.no_grad():
                        fd = ((g(fx + h * v) - g(fx - h * v)) / (2 * h)).numpy()
                    checks.append(
                        {
                            "variant": variant,
                            "direction": index,
                            "h": h,
                            "relative_error": division(
                                norm(fd - G @ vector), norm(G @ vector)
                            ),
                        }
                    )
        # Finite-alpha diagnostic is separate from the theorem's linear steps.
        # A raw proposal includes anchor bias g(f(x))-x; a centered proposal does not.
        with torch.no_grad():
            anchor = g(fx).numpy()
        bias = anchor - x.numpy()
        for alpha in [1.0, 0.1, 0.01, 0.001]:
            with torch.no_grad():
                corrected = g(
                    fx - alpha * torch.tensor(parallel, dtype=torch.float64)
                ).numpy()
            centered = corrected - anchor
            remainder = centered - alpha * dipg
            finite_gap = norm(centered - alpha * gn)
            raw_gap = norm((corrected - x.numpy()) - alpha * gn)
            nonlinear_rows.append(
                {
                    "case": case,
                    "variant": variant,
                    "alpha": alpha,
                    "centered_finite_alpha_deviation": finite_gap,
                    "linear_deviation_at_alpha": alpha * gap,
                    "linear_bound_at_alpha": alpha * rhs,
                    "taylor_remainder_norm": norm(remainder),
                    "remainder_over_alpha": norm(remainder) / alpha,
                    "reverse_anchor_bias_norm": norm(bias),
                    "raw_proposal_deviation": raw_gap,
                    "raw_proposal_triangle_bound": alpha * rhs
                    + norm(remainder)
                    + norm(bias),
                    "finite_centered_gap_to_linear_gap_ratio": division(
                        finite_gap, alpha * gap
                    ),
                }
            )
    pd.DataFrame(rows).to_csv(OUT / "per_case_linear_bounds.csv", index=False)
    pd.DataFrame(nonlinear_rows).to_csv(
        OUT / "finite_alpha_diagnostics.csv", index=False
    )
    if (case + 1) % 10 == 0:
        print(f"Forward + both reverse Jacobians: {case + 1}/80", flush=True)

frame = pd.DataFrame(rows)
nonlinear = pd.DataFrame(nonlinear_rows)
checks = pd.DataFrame(checks)
checks.to_csv(OUT / "reverse_jacobian_directional_checks.csv", index=False)
if checks.groupby(["variant", "direction"]).relative_error.min().max() > 1e-4:
    raise RuntimeError("Reverse directional derivative check failed.")
np.savez_compressed(OUT / "spectra.npz", **spectra)
np.savez_compressed(OUT / "linear_direction_vectors.npz", **directions)
metrics = [
    "composition_defect_spectral",
    "inverse_sigma_min",
    "bound_coefficient_defect_over_sigma_min",
    "parallel_residual_norm",
    "linear_parallel_deviation",
    "theorem_parallel_rhs",
    "parallel_gap_to_bound_ratio",
    "relative_parallel_deviation_vs_gn",
    "restricted_operator_gap",
    "restricted_operator_gap_to_bound_ratio",
    "perpendicular_fraction",
    "full_residual_linear_deviation",
    "full_residual_rhs",
    "full_gap_to_bound_ratio",
]
summary = []
for variant, group in frame.groupby("variant"):
    for metric in metrics:
        summary.append(
            {
                "variant": variant,
                "metric": metric,
                "cases": len(group),
                "mean": group[metric].mean(),
                "median": group[metric].median(),
                "min": group[metric].min(),
                "max": group[metric].max(),
            }
        )
summary = pd.DataFrame(summary)
summary.to_csv(OUT / "bound_summary.csv", index=False)
finite_summary = nonlinear.groupby(["variant", "alpha"], as_index=False).agg(
    mean_taylor_remainder=("taylor_remainder_norm", "mean"),
    mean_remainder_over_alpha=("remainder_over_alpha", "mean"),
    median_finite_to_linear_gap_ratio=(
        "finite_centered_gap_to_linear_gap_ratio",
        "median",
    ),
    mean_anchor_bias=("reverse_anchor_bias_norm", "mean"),
)
finite_summary.to_csv(OUT / "finite_alpha_summary.csv", index=False)
paired = {}
for metric in [
    "composition_defect_spectral",
    "linear_parallel_deviation",
    "relative_parallel_deviation_vs_gn",
    "theorem_parallel_rhs",
    "restricted_operator_gap",
    "full_residual_linear_deviation",
]:
    pivot = frame.pivot(index="case", columns="variant", values=metric)
    paired[metric] = {
        "plus_lower_cases": int((pivot.plus < pivot.minus).sum()),
        "minus_lower_cases": int((pivot.minus < pivot.plus).sum()),
        "mean_plus": float(pivot.plus.mean()),
        "mean_minus": float(pivot.minus.mean()),
    }
(OUT / "paired_variant_comparison.json").write_text(json.dumps(paired, indent=2))
meta = {
    "cases": 80,
    "evaluation_point": "each true test permeability field x; G evaluated at frozen f(x)",
    "J_shape": [1024, 256],
    "G_shape": [256, 1024],
    "units": "original channel-normalized pressure output and raw permeability",
    "alpha_for_linear_table": 1.0,
    "models": ["plus JCP", "minus JCP"],
    "same_forward_weights_verified": True,
    "residual": "f(x)-actual noisy normalized test measurements",
    "in_range_test": "r_parallel=U U^T r using thin SVD of J; this is a projection, not the full measured residual",
    "linear_theorem_test": "||(G-Jplus) r_parallel|| <= ||GJ-I|| / sigma_min * ||r_parallel||",
    "general_residual_test": "||(G-Jplus) r|| <= ||GJ-I|| / sigma_min * ||r_parallel|| + ||G|| * ||r_perp||",
    "all_norms": "Euclidean vector norms and induced matrix 2-norms; not Frobenius norms",
    "derivatives": "full explicit torch.func.jacrev, float64; archived float32 weights promoted to float64",
    "GN": "exact SVD pseudoinverse linear GN, not damped LM or approximate CG GN",
    "finite_alpha": "centered and raw unrelaxed/unprojected proposals recorded separately; linear theorem is not asserted for finite nonlinear solver steps",
    "elapsed_seconds": time.perf_counter() - started,
    "bound_passes": frame.groupby("variant")[["parallel_bound_pass", "full_bound_pass"]]
    .sum()
    .to_dict(),
}
(OUT / "protocol.json").write_text(json.dumps(meta, indent=2))
print("\nSUMMARY\n" + summary.to_string(index=False))
print("\nPAIRED\n" + json.dumps(paired, indent=2))
print("\nFINITE ALPHA\n" + finite_summary.to_string(index=False))
print("\nSeconds:", meta["elapsed_seconds"])
