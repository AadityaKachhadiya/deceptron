"""Run fixed-damping LM on the archived validation and test splits."""

import argparse
import ast
import importlib.util
import inspect
import json
import sys
from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "data/profiles/assets"


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Unexpected benchmark source around {old!r}")
    return source.replace(old, new, 1)


def timed_solver(function, benchmark, device, *, reuse_gradient=True):
    source = inspect.getsource(function)
    namespace = dict(vars(benchmark))
    if reuse_gradient:
        discarded = "_, grad_t" if function.__name__ == "solve_dipg" else "_, _"
        source = replace_once(
            source,
            f"{discarded}, residual_t = phi_grad(",
            "phi_t, grad_t, residual_t = phi_grad(",
        )
        armijo = ast.parse(inspect.getsource(benchmark.armijo_accept))
        definition = armijo.body[0]
        definition.args.kwonlyargs.append(ast.arg(arg="cached"))
        definition.args.kw_defaults.append(None)
        assignments = [
            node
            for node in definition.body
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "phi_grad"
        ]
        assert len(assignments) == 1
        assignments[0].value = ast.Name(id="cached", ctx=ast.Load())
        exec(
            compile(ast.fix_missing_locations(armijo), "<cached Armijo>", "exec"),
            namespace,
        )

    if device.type == "cuda":
        source = replace_once(
            source,
            "    t0 = time.perf_counter()",
            "    torch.cuda.synchronize()\n    t0 = time.perf_counter()",
        )
        source = replace_once(
            source,
            "    elapsed = time.perf_counter() - t0",
            "    torch.cuda.synchronize()\n    elapsed = time.perf_counter() - t0",
        )
    solver = ast.parse(source)
    if reuse_gradient:
        calls = [
            node
            for node in ast.walk(solver)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "armijo_accept"
        ]
        assert len(calls) == 1
        calls[0].keywords.append(
            ast.keyword(
                arg="cached", value=ast.parse("(phi_t, grad_t, None)", mode="eval").body
            )
        )
    exec(
        compile(ast.fix_missing_locations(solver), "<benchmark solver>", "exec"),
        namespace,
    )
    return namespace[function.__name__]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "benchmark",
        choices=sorted(p.name for p in ASSETS.glob("*") if (p / "spec.json").is_file()),
    )
    parser.add_argument("stage", choices=("validation", "test", "check"))
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--output", type=Path, default=Path("runs/tuned_lm"))
    args = parser.parse_args()
    key = args.benchmark
    folder = ASSETS / key
    out = args.output / key
    spec = json.loads((folder / "spec.json").read_text())
    device = torch.device(args.device)
    torch.manual_seed(7)
    if device.type == "cpu":
        torch.set_num_threads(2)
    source = importlib.util.spec_from_file_location(
        "benchmark_" + key, folder / "solver.py"
    )
    module = importlib.util.module_from_spec(source)
    sys.modules[source.name] = module
    source.loader.exec_module(module)
    module.device = device
    cfg = getattr(module, spec["config"])(
        **json.loads((folder / "configuration.json").read_text())
    )
    module.cfg = cfg
    model = getattr(module, spec["model"])(*(getattr(cfg, k) for k in spec["fields"]))
    model.load_state_dict(
        torch.load(
            folder / spec.get("checkpoint", "model.pt"),
            map_location="cpu",
            weights_only=True,
        )
    )
    model = model.to(device).eval().requires_grad_(False)
    lm = timed_solver(getattr(module, spec["lm"]), module, device)
    validation = args.stage == "validation"
    split = "val" if validation else "test"
    path = folder / "data.npz"
    initial = spec["initial"]
    if key == "allen_cahn":
        if validation:
            parser.error(
                "The original Allen-Cahn validation sweep is archived. Use test for the selected damping."
            )
        path = ROOT / "data/allen_cahn2d_dataset_seed7_test.npz"
    if validation and key == "advection_diffusion":
        path = ROOT / "data/advection_diffusion_lm_validation.npz"
        initial = 0.0
    with np.load(path, allow_pickle=False) as inputs:
        x = torch.from_numpy(inputs[spec["x_" + split]])
        y = torch.from_numpy(inputs[spec["y_" + split]])
    reference = ROOT / "results/tuned_lm" / key
    if validation:
        sweep = pd.read_csv(reference / "lm_validation.csv")
        ids = sorted(sweep.case.unique())
        grid = sorted(sweep.damping.unique())
    else:
        ids = range(1 if args.stage == "check" else len(x))
        grid = [spec["damping"]]

    def solve(i, damping):
        truth, obs = x[i : i + 1].to(device), y[i : i + 1].to(device)
        if spec["flatten"]:
            truth, obs = truth[0], obs[0]
        result = lm(
            model.f,
            obs,
            torch.full_like(truth, initial),
            replace(cfg, lm_damping=float(damping)),
        )
        error = float((result["x_hat"].cpu() - truth.cpu()).square().mean().sqrt())
        residual = float(result["final_residual"])
        if not np.isfinite([error, residual]).all():
            raise ValueError("Nonfinite solver output")
        return dict(
            case=i,
            method="Tuned LM",
            damping=damping,
            state_rmse=error,
            measurement_rmse=residual,
            target_hit=residual <= cfg.tolerance_eps,
            reconstruction_success=error <= cfg.success_rmse_threshold
            if hasattr(cfg, "success_rmse_threshold")
            else None,
            iterations_logged=result["iters"],
            solve_time_s=result["time_sec"],
        )

    if args.stage == "check":
        print(key, solve(0, grid[0]))
        return
    out.mkdir(parents=True, exist_ok=True)
    solve(ids[0], grid[0])
    rows = []
    for damping in grid:
        for i in ids:
            rows.append(solve(i, damping))
        pd.DataFrame(rows).to_csv(
            out / ("lm_validation.csv" if validation else "test_per_case.csv"),
            index=False,
        )
    summary = pd.DataFrame(rows).groupby("damping").state_rmse.mean()
    print(summary)
    if validation:
        print("Selected damping", summary.idxmin())
        if summary.idxmin() != spec["damping"]:
            raise RuntimeError(
                "Selection differs from the archived value. The test command always uses the archived damping."
            )


if __name__ == "__main__":
    main()
