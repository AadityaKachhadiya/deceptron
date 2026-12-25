"""Check the archived inputs and calculate selected comparisons without a GPU."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / "results" / name).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify_files(folder, hashes):
    for name, expected in hashes.items():
        path = ROOT / "data" / folder / name
        check(
            hashlib.sha256(path.read_bytes()).hexdigest() == expected,
            f"Checksum mismatch in {path}",
        )
    print(f"{folder} — verified {len(hashes)} files")


def main():
    verify_files(
        "profiles", json.loads((ROOT / "data/profiles/asset_hashes.json").read_text())
    )
    summary = read("profiles/summary.csv")
    check(len({r["task"] for r in summary}) == 7, "Expected seven profile tasks")
    rows = read("darcy_bounds/per_case_linear_bounds.csv")
    gaps = {}
    for r in rows:
        gap = float(r["linear_parallel_deviation"])
        check(gap <= float(r["theorem_parallel_rhs"]), "In-range bound exceeded")
        check(
            float(r["full_residual_linear_deviation"]) <= float(r["full_residual_rhs"]),
            "Full bound exceeded",
        )
        gaps[r["variant"], int(r["case"])] = gap
    check(len(gaps) == len(rows) == 160, "Expected 80 paired Darcy cases")
    wins = sum(gaps["plus", i] < gaps["minus", i] for i in range(80))
    print(
        f"Darcy — both bounds hold for both variants, smaller in-range gap with JCP in {wins}/80 pairs"
    )
    a = {r["method"]: r for r in read("allen_cahn_64/test_summary.csv")}
    d, lm = a["D-IPG (+JCP)"], a["Tuned LM"]
    check(
        d["target_hits"] == lm["target_hits"] == "80",
        "Incomplete Allen-Cahn target coverage",
    )
    ratio = float(lm["mean_solver_time_s"]) / float(d["mean_solver_time_s"])
    print(
        f"Allen-Cahn 64² — {ratio:.2f}× speedup over LM, {d['recovery_successes']} vs {lm['recovery_successes']} recoveries out of 80"
    )
    continuation = read("allen_cahn_64/continued.csv")
    paired = read("allen_cahn_64/test_results.csv")
    missed = {
        r["case"]
        for r in paired
        if r["method"] == "D-IPG (+JCP)" and r["recovery_success"] == "False"
    }
    recovered = {
        r["case"]
        for r in continuation
        if r["method"] == "D-IPG (+JCP)"
        and r["accepted_step"] == "6"
        and float(r["state_rmse"]) <= 0.10
    }
    check(
        len(missed) == 5 and missed <= recovered,
        "Allen-Cahn continuation differs from the reference",
    )
    full = read("tuned_lm/navier_stokes/replay_comparison.csv")
    check(
        len(full) == len({r["case"] for r in full}) == 80,
        "Incomplete two-snapshot comparison",
    )
    for run, count in (("archived", 18), ("replay", 16)):
        check(
            sum(float(r[run + "_rmse"]) <= 0.12 for r in full) == count,
            "Unexpected LM recovery count",
        )
    print(
        "Two-snapshot Navier-Stokes — LM recovered 18/80 fields in the original run and 16/80 in the instrumented replay"
    )
    errors = {
        r["method"]: float(r["mean_withheld_t2_rmse"])
        for r in read("navier_stokes_withheld/all_methods_summary.csv")
    }
    reduction = 1 - errors["D-IPG (+JCP)"] / errors["FNO"]
    print(f"2D Navier-Stokes — {reduction:.2%} lower mean withheld-time RMSE than FNO")
    for n in (64, 128):
        filename = (
            "frozen_test_protocol.json" if n == 64 else "frozen_test_protocol_128.json"
        )
        protocol = json.loads((ROOT / f"data/ns3d/{n}" / filename).read_text())
        hashes = (
            {v["filename"]: v["sha256"] for v in protocol["checkpoints"].values()}
            if n == 64
            else protocol["checkpoint_sha256"]
        )
        verify_files(f"ns3d/{n}", hashes)
        data = read(f"ns3d/replay/{n}/comparison_with_original.csv")
        times = {}
        for method in ("D-IPG (+JCP)", "Tuned LM"):
            group = [r for r in data if r["method"] == method]
            check(
                len(group) == len({r["window"] for r in group}) == 138,
                f"Missing or duplicate windows for {method}",
            )
            times[method] = mean(float(r["time_s_original"]) for r in group)
        print(
            f"3D Navier-Stokes {n}³ — {times['Tuned LM'] / times['D-IPG (+JCP)']:.2f}× speedup over LM"
        )


if __name__ == "__main__":
    main()
