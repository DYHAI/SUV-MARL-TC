#!/usr/bin/env python3
"""Aggregate the 140 ELU underwater IPPO models like the official Tanh matrix."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd


EXPERIMENT = Path(__file__).resolve().parent
ROOT = EXPERIMENT.parents[1]
EVAL_DIR = Path(
    os.environ.get(
        "UWFLOW_EVAL_DIR",
        str(
            ROOT
            / "runs"
            / "activation_experiments"
            / "underwater_elu"
            / "results"
            / "evaluation"
        ),
    )
)
OUT_DIR = Path(
    os.environ.get(
        "UWFLOW_SUMMARY_DIR",
        str(
            ROOT
            / "runs"
            / "activation_experiments"
            / "underwater_elu"
            / "results"
            / "summary"
        ),
    )
)

METRICS = {
    "mean_current_ms": "mean_current_speed_ms",
    "coverage_area_km2": "geometric_coverage_km2",
    "path_km": "path_km",
    "current_weighted_coverage": "current_weighted_coverage",
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = sorted(
        EVAL_DIR.glob("eval_info_info_d*_start200_20h_v*.csv")
    )
    if len(paths) != 14:
        raise AssertionError(
            f"expected 14 underwater evaluation files, found {len(paths)}"
        )

    frames = []
    for path in paths:
        match = re.search(
            r"_d(\d+(?:\.\d+)?)_start200_20h_v(\d+(?:\.\d+)?)",
            path.name,
        )
        if not match:
            raise ValueError(f"cannot parse depth/speed from {path.name}")
        frame = pd.read_csv(path)
        active = frame[frame["policy"].astype(str).str.startswith("uw_")].copy()
        if active.empty:
            raise AssertionError(f"no uw_ policies found in {path.name}")
        active["depth_m"] = float(match.group(1))
        active["vmax_ms"] = float(match.group(2))
        seeds = active["policy"].astype(str).str.extract(r"_s(\d+)$")[0]
        if seeds.isna().any():
            raise ValueError(f"cannot parse training seed in {path.name}")
        active["training_seed"] = seeds.astype(int)
        active["mean_current_ms"] = active["mean_V"]
        active["coverage_area_km2"] = active["cov_area_km2"]
        if "current_weighted_coverage" not in active.columns:
            active["current_weighted_coverage"] = (
                active["mean_current_ms"] * active["coverage_area_km2"]
            )
        active["source_file"] = path.name
        frames.append(active)

    episodes = pd.concat(frames, ignore_index=True)
    if set(episodes["training_seed"].unique()) != set(range(10)):
        raise AssertionError("expected training seeds 0..9 per condition")

    counts = (
        episodes.groupby(["depth_m", "vmax_ms", "training_seed"])
        .size()
        .reset_index(name="episodes")
    )
    if len(counts) != 140:
        raise AssertionError(
            f"expected 140 depth-speed-seed cells, found {len(counts)}"
        )
    if not (counts["episodes"] == 400).all():
        bad = counts[counts["episodes"] != 400]
        raise AssertionError(
            f"expected 400 episodes per depth-speed-seed, found:\n{bad.head()}"
        )

    seed_medians = (
        episodes.groupby(["depth_m", "vmax_ms", "training_seed"])[list(METRICS)]
        .median()
        .reset_index()
        .rename(columns=METRICS)
    )
    seed_medians = seed_medians.sort_values(
        ["depth_m", "vmax_ms", "training_seed"]
    ).reset_index(drop=True)
    seed_medians.to_csv(
        OUT_DIR / "underwater_ippo_seed_medians.csv", index=False
    )

    rows = []
    for keys, group in seed_medians.groupby(["depth_m", "vmax_ms"]):
        depth, vmax = keys
        row: dict[str, object] = {
            "depth_m": float(depth),
            "vmax_ms": float(vmax),
            "n_training_seeds": int(group["training_seed"].nunique()),
        }
        for metric in METRICS.values():
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = (
                float(values.std(ddof=1)) if len(values) > 1 else np.nan
            )
        rows.append(row)
    summary = pd.DataFrame(rows).sort_values(["depth_m", "vmax_ms"]).reset_index(
        drop=True
    )
    summary.to_csv(OUT_DIR / "underwater_ippo_summary.csv", index=False)

    report = {
        "status": "pass",
        "evaluation_files": 14,
        "depth_speed_conditions": 14,
        "training_seeds_per_condition": 10,
        "models": 140,
        "episodes_per_model": 400,
        "episode_rows": len(episodes),
        "metrics": list(METRICS),
        "outputs": {
            "seed_medians": str(
                OUT_DIR / "underwater_ippo_seed_medians.csv"
            ),
            "summary": str(OUT_DIR / "underwater_ippo_summary.csv"),
        },
    }
    (OUT_DIR / "aggregation_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
