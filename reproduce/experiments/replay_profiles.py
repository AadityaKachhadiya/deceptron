"""Matched frozen profile re-evaluation. No training/tuning. Measured accepted-state timestamps."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import ast, hashlib, inspect, importlib.util, json, random, sys, time, traceback, zipfile, uuid
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1] / "data/profiles"
OUT = Path("runs/profiles")
OUT.mkdir(parents=True, exist_ok=True)
TASKS = [
    "heat3d",
    "advection_diffusion",
    "allen_cahn",
    "heat1d",
    "heat2d",
    "darcy",
    "navier_stokes",
]
assert torch.cuda.is_available(), "Timing profiles require CUDA."
DEVICE = torch.device("cuda")
SESSION = str(uuid.uuid4())
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True)
CTX = {}


def sync():
    torch.cuda.synchronize()


def seed():
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    torch.cuda.manual_seed_all(7)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def begin(t0):
    CTX["start"] = t0


def record(x, t0, loss=None):
    sync()
    stamp = time.perf_counter() - t0
    CTX["states"].append((stamp, x.detach().clone(), loss))


class AcceptedLBFGS(torch.optim.LBFGS):
    def _add_grad(self, step_size, update):
        caller = inspect.currentframe().f_back
        super()._add_grad(step_size, update)
        if caller.f_code.co_name == "step":
            assert "loss" in caller.f_locals, "Unsupported optimizer step layout."
            low, high = CTX["bounds"]
            record(
                self._params[0].detach().clamp(low, high),
                CTX["start"],
                float(caller.f_locals["loss"]),
            )


def import_module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


def cached_armijo(m):
    tree = ast.parse(inspect.getsource(m.armijo_accept))
    f = tree.body[0]
    f.args.kwonlyargs.append(ast.arg(arg="_cached"))
    f.args.kw_defaults.append(ast.Constant(None))
    count = 0
    for n in f.body:
        if (
            isinstance(n, ast.Assign)
            and isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Name)
            and n.value.func.id == "phi_grad"
        ):
            n.value = ast.IfExp(
                test=ast.parse("_cached is not None", mode="eval").body,
                body=ast.Name(id="_cached", ctx=ast.Load()),
                orelse=n.value,
            )
            count += 1
    assert count == 1
    ns = dict(vars(m))
    exec(compile(ast.fix_missing_locations(tree), "<cached armijo>", "exec"), ns)
    return ns["armijo_accept"]


def prepare(m, fn, armijo, traced):
    tree = ast.parse(inspect.getsource(fn))
    f = tree.body[0]
    is_lb = f.name == "solve_lbfgs"
    if not is_lb:
        loops = [n for n in f.body if isinstance(n, ast.For)]
        assert len(loops) == 1
        assignments = [
            n
            for n in loops[0].body
            if isinstance(n, ast.Assign)
            and isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Name)
            and n.value.func.id == "phi_grad"
        ]
        assert len(assignments) == 1
        assignments[0].targets = [
            ast.parse("phi_t, grad_t, residual_t", mode="eval").body
        ]
        for n in ast.walk(assignments[0].targets[0]):
            if hasattr(n, "ctx"):
                n.ctx = ast.Store()
        calls = [
            n
            for n in ast.walk(f)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "armijo_accept"
        ]
        assert len(calls) == 1
        calls[0].keywords.append(
            ast.keyword(
                arg="_cached",
                value=ast.parse("(phi_t,grad_t,residual_t)", mode="eval").body,
            )
        )

    class Instrument(ast.NodeTransformer):
        def visit_Assign(self, node):
            self.generic_visit(node)
            if any(
                isinstance(t, ast.Name) and t.id == "final_rjcp" for t in node.targets
            ):
                node.value = ast.parse('float("nan")', mode="eval").body
            if any(isinstance(t, ast.Name) and t.id == "t0" for t in node.targets):
                return [
                    ast.parse("_sync()").body[0],
                    node,
                    ast.parse("_begin(t0)").body[0],
                ]
            if any(isinstance(t, ast.Name) and t.id == "elapsed" for t in node.targets):
                return [ast.parse("_sync()").body[0], node]
            if (
                traced
                and not is_lb
                and any(isinstance(t, ast.Name) and t.id == "x" for t in node.targets)
                and (
                    (
                        isinstance(node.value, ast.Call)
                        and isinstance(node.value.func, ast.Attribute)
                        and node.value.func.attr == "detach"
                    )
                    or (isinstance(node.value, ast.Name) and node.value.id == "x_new")
                )
            ):
                return [node, ast.parse("_record(x,t0)").body[0]]
            return node

        def visit_Call(self, node):
            self.generic_visit(node)
            if (
                traced
                and is_lb
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "LBFGS"
            ):
                node.func = ast.Name(id="_AcceptedLBFGS", ctx=ast.Load())
            return node

    Instrument().visit(tree)
    ns = dict(vars(m))
    ns.update(
        armijo_accept=armijo,
        _sync=sync,
        _begin=begin,
        _record=record,
        _AcceptedLBFGS=AcceptedLBFGS,
    )
    exec(
        compile(
            ast.fix_missing_locations(tree),
            str(ROOT / "instrumented_solver.py"),
            "exec",
        ),
        ns,
    )
    return ns[f.name]


# Heat L-BFGS addition retains the previously completed-budget settings (lr .25, history50).
def heat_lbfgs(forward_model, y_target, x0, config):
    low, high = CTX["bounds"]
    x = torch.nn.Parameter(x0.clone().to(DEVICE).contiguous())
    opt = CTX["lb_class"](
        [x],
        lr=0.25,
        max_iter=config.max_iterations,
        max_eval=config.max_iterations * 5 // 4,
        history_size=50,
        tolerance_grad=1e-7,
        tolerance_change=1e-9,
        line_search_fn="strong_wolfe",
    )
    sync()
    t0 = time.perf_counter()
    begin(t0)

    def closure():
        opt.zero_grad(set_to_none=True)
        # Explicit interior derivative at equality, as in the corrected completed heat runs.
        state = torch.where(
            x < low,
            torch.full_like(x, low),
            torch.where(x > high, torch.full_like(x, high), x),
        )
        loss = 0.5 * torch.mean(
            (forward_model(state.unsqueeze(0)).reshape(-1) - y_target.reshape(-1)) ** 2
        )
        loss.backward()
        return loss

    opt.step(closure)
    sync()
    elapsed = time.perf_counter() - t0
    final = x.detach().clamp(low, high)
    return dict(
        x_hat=final.cpu(), iters=int(opt.state[x].get("n_iter", 0)), time_sec=elapsed
    )


def state_hash(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def archive():
    complete = [t for t in TASKS if (OUT / t / "first_hits.csv").exists()]
    (OUT / "RUN_STATUS.json").write_text(
        json.dumps(
            {
                "complete_tasks": complete,
                "expected_tasks": TASKS,
                "all_tasks_complete": len(complete) == len(TASKS),
                "no_training_or_tuning": True,
            },
            indent=2,
        )
    )
    target = OUT.parent / "matched_profile_replay_results.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for p in OUT.rglob("*"):
            if p.is_file():
                z.write(p, str(p.relative_to(OUT)))
    return target


def run_task(task):
    folder = ROOT / "assets" / task
    dest = OUT / task
    dest.mkdir(exist_ok=True)
    spec = json.loads((folder / "spec.json").read_text())
    m = import_module(folder / "solver.py", "profile_" + task)
    m.device = DEVICE
    cfg = getattr(m, spec["config"])(
        **json.loads((folder / "configuration.json").read_text())
    )
    m.cfg = cfg
    model = getattr(m, spec["model"])(*(getattr(cfg, k) for k in spec["fields"]))
    model.load_state_dict(
        torch.load(
            folder / spec.get("checkpoint", "model.pt"),
            map_location="cpu",
            weights_only=True,
        )
    )
    model = model.cuda().eval().requires_grad_(False)
    before = state_hash(model)
    with np.load(folder / "data.npz", allow_pickle=False) as a:
        data = {k: a[k] for k in a.files}
    armijo = cached_armijo(m)
    plain = {}
    traced = {}
    names = {
        "D-IPG": "solve_dipg",
        "GN": "solve_gauss_newton",
        "LM": spec["lm"],
        "GD": "solve_gradient_descent",
        "L-BFGS": "solve_lbfgs",
    }
    for method in spec["methods"]:
        if method == "L-BFGS" and spec["lbfgs_added_heat"]:
            plain[method] = traced[method] = heat_lbfgs
        else:
            plain[method] = prepare(m, getattr(m, names[method]), armijo, False)
            traced[method] = prepare(m, getattr(m, names[method]), armijo, True)

    def inputs(split, sid):
        x = torch.from_numpy(data[spec["x_" + split]][sid : sid + 1]).cuda()
        y = torch.from_numpy(data[spec["y_" + split]][sid : sid + 1]).cuda()
        if spec["flatten"]:
            x = x.reshape(-1)
            y = y.reshape(-1)
        return x, y, torch.full_like(x, spec["initial"])

    def prediction(x):
        return model.f(x.unsqueeze(0)) if spec["flatten"] else model.f(x)

    def invoke(method, fn, y, start, target, tracked):
        CTX.clear()
        CTX.update(
            states=[],
            bounds=spec["bounds"],
            lb_class=AcceptedLBFGS if tracked else torch.optim.LBFGS,
        )
        c = replace(cfg, tolerance_eps=target)
        if method == "LM":
            c = replace(c, lm_damping=spec["damping"])
        seed()
        arg = model if method == "D-IPG" else model.f
        result = fn(arg, y, start, c)
        return result, list(CTX["states"])

    metadata = dict(
        task=task,
        methods=spec["methods"],
        initial=spec["initial"],
        relative_threshold=0.30,
        lm_locked_damping=spec["damping"],
        model_sha256=sha(folder / spec.get("checkpoint", "model.pt")),
        data_sha256=sha(folder / "data.npz"),
        gpu=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        solver_sha256=sha(folder / "solver.py"),
        configuration=vars(cfg),
        timing="actual synchronized accepted-state timestamps; trace storage included consistently; truth scoring afterward",
        lbfgs="native completed-budget stopping; first accepted threshold crossing credited; original settings, not the new measurement-target implementation",
        NS_note="This timing profile uses the archived 40-epoch reverse checkpoint."
        if task == "navier_stokes"
        else "",
        Darcy_note="matrix-consistent initial1, differs from old zero-initialized appendix export"
        if task == "darcy"
        else "",
    )
    pp = dest / "protocol.json"
    if pp.exists():
        assert json.loads(pp.read_text()) == metadata, (
            "Protocol/environment changed; do not combine timings."
        )
    pp.write_text(json.dumps(metadata, indent=2))
    # One validation case checks hooks and endpoints before running this task's tests.
    truth, y, start = inputs("val", 0)
    with torch.no_grad():
        r0 = float(
            torch.sqrt(torch.mean((prediction(start).reshape(-1) - y.reshape(-1)) ** 2))
        )
    pre = []
    for method in spec["methods"]:
        a, _ = invoke(method, plain[method], y, start, 0.30 * r0, False)
        b, snap = invoke(method, traced[method], y, start, 0.30 * r0, True)
        torch.testing.assert_close(a["x_hat"], b["x_hat"], rtol=1e-5, atol=1e-6)
        if snap:
            torch.testing.assert_close(
                snap[-1][1].detach().cpu().reshape(-1),
                b["x_hat"].reshape(-1),
                rtol=1e-5,
                atol=1e-6,
            )
        for _, state, loss in snap:
            if loss is not None:
                with torch.no_grad():
                    actual = float(
                        torch.sqrt(
                            torch.mean(
                                (prediction(state).reshape(-1) - y.reshape(-1)) ** 2
                            )
                        )
                    )
                assert abs(actual - np.sqrt(max(0, 2 * loss))) <= max(
                    2e-6, actual * 2e-5
                ), "Cached accepted L-BFGS loss disagrees with state."
        pre.append(
            dict(
                method=method,
                endpoint_max_difference=float(abs(a["x_hat"] - b["x_hat"]).max()),
                recorded_accepted_steps=len(snap),
            )
        )
    pd.DataFrame(pre).to_csv(dest / "validation_hook_checks.csv", index=False)
    print(task, "all validation hook checks passed", flush=True)
    count = len(data[spec["x_test"]])
    n_methods = len(spec["methods"])
    for sid in range(count):
        truth, y, start = inputs("test", sid)
        with torch.no_grad():
            r0 = float(
                torch.sqrt(
                    torch.mean((prediction(start).reshape(-1) - y.reshape(-1)) ** 2)
                )
            )
        assert r0 > 0 and np.isfinite(r0)
        order = spec["methods"][sid % n_methods :] + spec["methods"][: sid % n_methods]
        for method in order:
            name = method.replace("-", "").replace(" ", "_")
            fp = dest / f"case_{sid:03d}_{name}.csv"
            if fp.exists():
                continue
            result, snap = invoke(method, traced[method], y, start, 0.30 * r0, True)
            values = []
            for step, (stamp, state, loss) in enumerate([(0.0, start, None)] + snap):
                with torch.no_grad():
                    res = float(
                        torch.sqrt(
                            torch.mean(
                                (prediction(state).reshape(-1) - y.reshape(-1)) ** 2
                            )
                        )
                    )
                    err = float(
                        torch.sqrt(
                            torch.mean((state.reshape(-1) - truth.reshape(-1)) ** 2)
                        )
                    )
                assert np.isfinite([stamp, res, err]).all()
                values.append(
                    dict(
                        task=task,
                        method=method,
                        seed=7,
                        sample_id=sid,
                        accepted_step=step,
                        iteration=step + 1,
                        time_sec=stamp,
                        residual=res,
                        relative_residual=res / r0,
                        rmse_x=err,
                        session_id=SESSION,
                    )
                )
            if not torch.allclose(
                result["x_hat"].reshape(-1),
                (snap[-1][1] if snap else start).detach().cpu().reshape(-1),
                rtol=1e-5,
                atol=1e-6,
            ):
                raise AssertionError("Final state missing from accepted trace.")
            assert np.all(np.diff([v["time_sec"] for v in values]) >= 0)
            tmp = fp.with_suffix(".tmp")
            pd.DataFrame(values).to_csv(tmp, index=False)
            tmp.replace(fp)
        if (sid + 1) % 10 == 0 or sid + 1 == count:
            print(task, f"{sid + 1}/{count} cases complete", flush=True)
    paths = sorted(dest.glob("case_*.csv"))
    assert len(paths) == count * n_methods
    combined = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    combined.to_csv(dest / "profile_traces.csv", index=False)
    firsthits = []
    for (method, sid), g in combined.groupby(["method", "sample_id"]):
        hit = g[g.relative_residual <= 0.30].sort_values("accepted_step")
        firsthits.append(
            dict(
                task=task,
                method=method,
                sample_id=sid,
                hit=not hit.empty,
                time_sec=float(hit.time_sec.iloc[0]) if not hit.empty else np.inf,
                accepted_steps=int(hit.accepted_step.iloc[0])
                if not hit.empty
                else np.inf,
            )
        )
    pd.DataFrame(firsthits).to_csv(dest / "first_hits.csv", index=False)
    assert state_hash(model) == before, "Weights changed."
    print(task, "complete; all failures to reach threshold retained.", flush=True)


failures = {}
environment = dict(
    gpu=torch.cuda.get_device_name(0),
    torch=str(torch.__version__),
    session_id=SESSION,
    deterministic=True,
)
(OUT / f"environment_{SESSION}.json").write_text(json.dumps(environment, indent=2))
try:
    for f, h in json.loads((ROOT / "asset_hashes.json").read_text()).items():
        assert sha(ROOT / f) == h, f
    for task in TASKS:
        try:
            run_task(task)
        except Exception as e:
            failures[task] = str(e)
            traceback.print_exc()
        (OUT / "failures.json").write_text(json.dumps(failures, indent=2))
        archive()
finally:
    (OUT / "failures.json").write_text(json.dumps(failures, indent=2))
    path = archive()
    print("Saved", path, flush=True)
if failures:
    raise SystemExit("See runs/profiles/failures.json for incomplete runs.")
