#!/usr/bin/env python3
"""Aggregate surface activation evaluations using the official median protocol."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = Path(
    os.environ.get(
        "PRIMARY_SURFACE_MAIN_DIR",
        str(
            ROOT
            / "runs"
            / "activation_experiments"
            / "surface_elu"
            / "results"
            / "evaluation"
            / "segments"
        ),
    )
)
OUT_DIR = Path(
    os.environ.get(
        "PRIMARY_MEDIAN_OUT",
        str(
            ROOT
            / "runs"
            / "activation_experiments"
            / "surface_elu"
            / "results"
            / "summary"
        ),
    )
)

METRICS = {
    "final_centre_dist": "final_tracking_error_km",
    "centre_dist": "mean_tracking_error_km",
    "path": "path_km",
    "vmean": "mean_speed_ms",
    "max_prop_speed_ms": "max_speed_ms",
    "final_wind_speed_ms": "final_wind_speed_ms",
}


def parse_name(path: Path) -> dict[str, object]:
    stem = path.stem
    seed = re.search(r"_s(\d+)_", stem)
    radius = re.search(r"_d(\d+)_seg$", stem)
    fleet = re.search(r"(?:^|_)n(\d+)_", stem)
    speed = re.search(r"_v([0-9.]+)_", stem)
    if not (seed and radius and fleet and speed):
        raise ValueError(f"cannot parse condition from {path.name}")
    return {
        "n_auv": int(fleet.group(1)),
        "vmax_ms": float(speed.group(1)),
        "radius_km": int(radius.group(1)),
        "training_seed": int(seed.group(1)),
    }


def main() -> None:
    paths = sorted(EVAL_DIR.glob("*_seg.csv"))
    if len(paths) != 400:
        raise AssertionError(f"expected 400 surface segment files, found {len(paths)}")
    frames = []
    rows_per_file = {}
    for path in paths:
        frame = pd.read_csv(path)
        if len(frame) != 262:
            raise AssertionError(
                f"expected 262 segments in {path.name}, found {len(frame)}"
            )
        rows_per_file[path.name] = len(frame)
        for key, value in parse_name(path).items():
            frame[key] = value
        frames.append(frame)
    episodes = pd.concat(frames, ignore_index=True)
    if len(episodes) != 400 * 262:
        raise AssertionError("unexpected total episode count")
    if len(rows_per_file) != 400:
        raise AssertionError("duplicate evaluation condition filenames")

    condition_cols = ["n_auv", "vmax_ms", "radius_km", "training_seed"]
    seed_medians = (
        episodes.groupby(condition_cols)[list(METRICS)]
        .median()
        .reset_index()
        .rename(columns=METRICS)
    )
    if len(seed_medians) != 400:
        raise AssertionError("expected 400 seed-level median rows")
    seed_medians = seed_medians.sort_values(condition_cols).reset_index(drop=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seed_medians.to_csv(OUT_DIR / "surface_main_seed_medians.csv", index=False)

    summary_rows = []
    for keys, group in seed_medians.groupby(["n_auv", "vmax_ms", "radius_km"]):
        row = dict(zip(["n_auv", "vmax_ms", "radius_km"], keys))
        row["n_training_seeds"] = int(group["training_seed"].nunique())
        for metric in METRICS.values():
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = (
                float(values.std(ddof=1)) if len(values) > 1 else np.nan
            )
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows).sort_values(
        ["n_auv", "vmax_ms", "radius_km"]
    )
    summary.to_csv(OUT_DIR / "surface_main_summary.csv", index=False)

    report = {
        "status": "pass",
        "surface_segment_files": len(paths),
        "segments_per_condition": 262,
        "seed_rows": len(seed_medians),
        "conditions": len(summary),
        "outputs": {
            "seed_medians": str(OUT_DIR / "surface_main_seed_medians.csv"),
            "summary": str(OUT_DIR / "surface_main_summary.csv"),
        },
    }
    (OUT_DIR / "surface_aggregation_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
