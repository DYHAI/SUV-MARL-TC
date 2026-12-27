#!/usr/bin/env python3
"""Build a combined Tanh / ELU / SiLU / ReLU comparison after all runs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from common import ROOT, RUNS


OUT = RUNS / "combined_results"
SURFACE_METRICS = [
    "final_tracking_error_km",
    "mean_tracking_error_km",
    "final_wind_speed_ms",
    "path_km",
    "mean_speed_ms",
    "max_speed_ms",
]
UW_METRICS = [
    "mean_current_speed_ms",
    "geometric_coverage_km2",
    "current_weighted_coverage",
    "path_km",
]


def sources() -> dict[str, tuple[Path, Path]]:
    return {
        "Tanh": (
            ROOT / "results" / "primary" / "surface_main_summary.csv",
            ROOT / "results" / "primary" / "underwater_ippo_summary.csv",
        ),
        "ELU": (
            RUNS
            / "surface_elu"
            / "results"
            / "summary"
            / "surface_main_summary.csv",
            RUNS
            / "underwater_elu"
            / "results"
            / "summary"
            / "underwater_ippo_summary.csv",
        ),
        "SiLU": (
            RUNS
            / "surface_silu"
            / "results"
            / "summary"
            / "surface_main_summary.csv",
            RUNS
            / "underwater_silu"
            / "results"
            / "summary"
            / "underwater_ippo_summary.csv",
        ),
        "ReLU": (
            RUNS
            / "surface_relu"
            / "results"
            / "summary"
            / "surface_main_summary.csv",
            RUNS
            / "underwater_relu"
            / "results"
            / "summary"
            / "underwater_ippo_summary.csv",
        ),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    src = sources()
    surface_rows = []
    surface_fleet_rows = []
    uw_rows = []
    by_condition_rows = []

    surface_by_fleet: dict[tuple[float, int], list[dict[str, object]]] = {}
    uw_by_condition: dict[tuple[float, float], dict[str, object]] = {}
    available = {}

    for activation, (surface_path, uw_path) in src.items():
        if not surface_path.is_file() or not uw_path.is_file():
            available[activation] = {
                "surface": surface_path.is_file(),
                "underwater": uw_path.is_file(),
            }
            continue
        available[activation] = {"surface": True, "underwater": True}
        sdf = pd.read_csv(surface_path)
        udf = pd.read_csv(uw_path)
        srow = {"activation": activation, "n_conditions": len(sdf)}
        for metric in SURFACE_METRICS:
            srow[f"{metric}_mean"] = float(sdf[f"{metric}_mean"].mean())
        surface_rows.append(srow)
        for (speed, n_auv), group in sdf.groupby(["vmax_ms", "n_auv"]):
            row = {
                "activation": activation,
                "vmax_ms": float(speed),
                "n_auv": int(n_auv),
            }
            for metric in SURFACE_METRICS:
                row[f"{metric}_mean"] = float(group[f"{metric}_mean"].mean())
            surface_fleet_rows.append(row)

        urow = {"activation": activation, "n_conditions": len(udf)}
        for metric in UW_METRICS:
            urow[f"{metric}_mean"] = float(udf[f"{metric}_mean"].mean())
        uw_rows.append(urow)
        for _, rec in udf.iterrows():
            key = (float(rec["depth_m"]), float(rec["vmax_ms"]))
            entry = uw_by_condition.setdefault(
                key, {"depth_m": key[0], "vmax_ms": key[1]}
            )
            for metric in UW_METRICS:
                entry[f"{metric}_{activation}"] = float(rec[f"{metric}_mean"])

    surface_overall = pd.DataFrame(surface_rows)
    surface_fleet = pd.DataFrame(surface_fleet_rows)
    uw_overall = pd.DataFrame(uw_rows)
    uw_conditions = pd.DataFrame(uw_by_condition.values()).sort_values(
        ["depth_m", "vmax_ms"]
    )
    surface_overall.to_csv(OUT / "surface_overall.csv", index=False)
    surface_fleet.to_csv(OUT / "surface_by_fleet_speed.csv", index=False)
    uw_overall.to_csv(OUT / "underwater_overall.csv", index=False)
    uw_conditions.to_csv(OUT / "underwater_by_condition.csv", index=False)

    lines = [
        "# Activation comparison: Tanh / ELU / SiLU / ReLU",
        "",
        "## Surface (mean over 40 conditions)",
        "",
        "| Activation | Final error (km) | Mean error (km) | Final wind (m/s) | Path (km) |",
        "|---|---:|---:|---:|---:|",
    ]
    if not surface_overall.empty:
        for _, row in surface_overall.iterrows():
            lines.append(
                f"| {row['activation']} | "
                f"{row['final_tracking_error_km_mean']:.2f} | "
                f"{row['mean_tracking_error_km_mean']:.2f} | "
                f"{row['final_wind_speed_ms_mean']:.3f} | "
                f"{row['path_km_mean']:.1f} |"
            )
    lines += [
        "",
        "## Underwater IPPO (mean over 14 depth-speed conditions)",
        "",
        "| Activation | Mean current (m/s) | Geometric coverage (km²) | Current-weighted coverage | Path (km) |",
        "|---|---:|---:|---:|---:|",
    ]
    if not uw_overall.empty:
        for _, row in uw_overall.iterrows():
            lines.append(
                f"| {row['activation']} | "
                f"{row['mean_current_speed_ms_mean']:.4f} | "
                f"{row['geometric_coverage_km2_mean']:.1f} | "
                f"{row['current_weighted_coverage_mean']:.1f} | "
                f"{row['path_km_mean']:.2f} |"
            )
    lines += [""]
    (OUT / "combined_report.md").write_text("\n".join(lines), encoding="utf-8")
    payload = {
        "status": "complete" if len(surface_overall) == 4 and len(uw_overall) == 4 else "partial",
        "available": available,
        "outputs": {
            "surface_overall": str(OUT / "surface_overall.csv"),
            "surface_by_fleet_speed": str(OUT / "surface_by_fleet_speed.csv"),
            "underwater_overall": str(OUT / "underwater_overall.csv"),
            "underwater_by_condition": str(OUT / "underwater_by_condition.csv"),
            "markdown": str(OUT / "combined_report.md"),
        },
    }
    (OUT / "combined_report.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
