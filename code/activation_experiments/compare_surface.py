#!/usr/bin/env python3
"""Compare a surface activation summary with the official Tanh baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from common import ROOT


KEYS = ["n_auv", "vmax_ms", "radius_km"]
METRICS = {
    "final_tracking_error_km": {"label": "Final tracking error (km)", "better": "lower"},
    "mean_tracking_error_km": {"label": "Mean tracking error (km)", "better": "lower"},
    "final_wind_speed_ms": {"label": "Final wind speed (m/s)", "better": "higher"},
    "path_km": {"label": "Path length (km)", "better": "neutral"},
    "mean_speed_ms": {"label": "Mean speed (m/s)", "better": "neutral"},
    "max_speed_ms": {"label": "Maximum speed (m/s)", "better": "neutral"},
}
BASELINE_DIR = ROOT / "results" / "primary"


def better_mask(values: pd.Series, direction: str) -> pd.Series:
    if direction == "lower":
        return values < 0
    if direction == "higher":
        return values > 0
    return pd.Series(False, index=values.index)


def validate(tanh_summary, tanh_seeds, cand_summary, cand_seeds):
    for name, frame in (("Tanh", tanh_summary), ("Candidate", cand_summary)):
        if len(frame) != 40:
            raise AssertionError(f"{name} must have 40 conditions, got {len(frame)}")
        if not (frame["n_training_seeds"] == 10).all():
            raise AssertionError(f"{name} does not have 10 seeds")
    left = tanh_summary[KEYS].sort_values(KEYS).reset_index(drop=True)
    right = cand_summary[KEYS].sort_values(KEYS).reset_index(drop=True)
    if not left.equals(right):
        raise AssertionError("surface condition grids differ")
    for name, seed_df, summary_df in (
        ("Tanh", tanh_seeds, tanh_summary),
        ("Candidate", cand_seeds, cand_summary),
    ):
        if len(seed_df) != 400:
            raise AssertionError(f"{name} seed medians must have 400 rows")
        if set(seed_df["training_seed"].unique()) != set(range(10)):
            raise AssertionError(f"{name} seed set is not 0..9")
        recomputed = seed_df.groupby(KEYS)[list(METRICS)].mean().reset_index()
        published = summary_df[KEYS + [f"{m}_mean" for m in METRICS]]
        merged = recomputed.merge(published, on=KEYS, validate="one_to_one")
        for metric in METRICS:
            diff = np.abs(merged[metric] - merged[f"{metric}_mean"])
            if diff.max() > 1e-9:
                raise AssertionError(f"{name} summary mismatch for {metric}")


def build_conditions(tanh: pd.DataFrame, cand: pd.DataFrame, key: str) -> pd.DataFrame:
    indexed = cand.set_index(KEYS)
    rows = []
    for _, rec in tanh.sort_values(KEYS).iterrows():
        other = indexed.loc[(rec["n_auv"], rec["vmax_ms"], rec["radius_km"])]
        row = {
            "n_auv": int(rec["n_auv"]),
            "vmax_ms": float(rec["vmax_ms"]),
            "radius_km": int(rec["radius_km"]),
        }
        for metric in METRICS:
            b = float(rec[f"{metric}_mean"])
            c = float(other[f"{metric}_mean"])
            row[f"{metric}_tanh_mean"] = b
            row[f"{metric}_tanh_std"] = float(rec[f"{metric}_std"])
            row[f"{metric}_{key}_mean"] = c
            row[f"{metric}_{key}_std"] = float(other[f"{metric}_std"])
            row[f"{metric}_delta"] = c - b
            row[f"{metric}_pct_delta"] = 100.0 * (c - b) / abs(b) if b else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def build_fleet_speed(conditions: pd.DataFrame, key: str) -> pd.DataFrame:
    rows = []
    for (n, speed), group in conditions.groupby(["n_auv", "vmax_ms"]):
        row = {"n_auv": int(n), "vmax_ms": float(speed), "n_radii": len(group)}
        for metric, spec in METRICS.items():
            delta = group[f"{metric}_delta"]
            row[f"{metric}_tanh_mean"] = float(group[f"{metric}_tanh_mean"].mean())
            row[f"{metric}_{key}_mean"] = float(group[f"{metric}_{key}_mean"].mean())
            row[f"{metric}_delta"] = float(delta.mean())
            row[f"{metric}_pct_delta"] = (
                100.0 * float(delta.mean())
                / abs(float(group[f"{metric}_tanh_mean"].mean()))
                if group[f"{metric}_tanh_mean"].mean()
                else np.nan
            )
            row[f"{metric}_{key}_better_radii"] = int(
                better_mask(delta, spec["better"]).sum()
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["vmax_ms", "n_auv"]).reset_index(drop=True)


def build_overall(conditions: pd.DataFrame, key: str) -> pd.DataFrame:
    rows = []
    for metric, spec in METRICS.items():
        delta = conditions[f"{metric}_delta"]
        better = better_mask(delta, spec["better"])
        base = conditions[f"{metric}_tanh_mean"].mean()
        cand = conditions[f"{metric}_{key}_mean"].mean()
        rows.append(
            {
                "metric": metric,
                "label": spec["label"],
                "better": spec["better"],
                "tanh_mean": float(base),
                f"{key}_mean": float(cand),
                "delta": float(cand - base),
                "pct_delta": 100.0 * float(cand - base) / abs(float(base))
                if base
                else np.nan,
                f"{key}_better_conditions": int(better.sum()),
                f"{key}_worse_conditions": int((~better & (delta != 0)).sum())
                if spec["better"] != "neutral"
                else 0,
                "total_conditions": len(conditions),
            }
        )
    return pd.DataFrame(rows)


def build_paired(
    tanh_seeds: pd.DataFrame, cand_seeds: pd.DataFrame, key: str
) -> pd.DataFrame:
    merged = tanh_seeds.merge(
        cand_seeds,
        on=KEYS + ["training_seed"],
        suffixes=("_tanh", f"_{key}"),
        validate="one_to_one",
    )
    rows = []
    for group_key, group in merged.groupby(KEYS):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        for metric, spec in METRICS.items():
            delta = group[f"{metric}_{key}"] - group[f"{metric}_tanh"]
            n = len(delta)
            mean_delta = float(delta.mean())
            std_delta = float(delta.std(ddof=1)) if n > 1 else np.nan
            half = (
                float(stats.t.ppf(0.975, n - 1) * std_delta / np.sqrt(n))
                if n > 1
                else np.nan
            )
            if n > 1 and std_delta > 0:
                t_stat, p_value = stats.ttest_rel(
                    group[f"{metric}_{key}"], group[f"{metric}_tanh"]
                )
            else:
                t_stat, p_value = np.nan, np.nan
            better = better_mask(delta, spec["better"])
            row = {
                "metric": metric,
                "label": spec["label"],
                "better": spec["better"],
                "n_paired_seeds": n,
                "paired_mean_delta": mean_delta,
                "paired_std_delta": std_delta,
                "ci95_low": mean_delta - half if np.isfinite(half) else np.nan,
                "ci95_high": mean_delta + half if np.isfinite(half) else np.nan,
                f"{key}_better_seeds": int(better.sum())
                if spec["better"] != "neutral"
                else np.nan,
                f"{key}_higher_seeds": int((delta > 0).sum()),
                f"{key}_lower_seeds": int((delta < 0).sum()),
                "paired_t_p": float(p_value),
            }
            for col, val in zip(KEYS, group_key):
                row[col] = val
            rows.append(row)
    return pd.DataFrame(rows)


def write_report(overall, fleet_speed, activation: str, key: str, out: Path) -> None:
    lines = [
        f"# Surface {activation} vs Tanh",
        "",
        "Matched 80-model surface evaluation over 40 held-out TCs / 262 segments.",
        "",
        "| Metric | Tanh | " + activation + " | Delta | % change |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, row in overall.iterrows():
        lines.append(
            f"| {row['label']} | {row['tanh_mean']:.3f} | "
            f"{row[f'{key}_mean']:.3f} | {row['delta']:+.3f} | "
            f"{row['pct_delta']:+.2f}% |"
        )
    lines += [
        "",
        "## Final tracking error by fleet and speed",
        "",
        "| Speed | Fleet | Tanh (km) | " + activation + " (km) | Delta | % |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in fleet_speed.iterrows():
        lines.append(
            f"| {row['vmax_ms']:g} | {int(row['n_auv'])} | "
            f"{row['final_tracking_error_km_tanh_mean']:.2f} | "
            f"{row[f'final_tracking_error_km_{key}_mean']:.2f} | "
            f"{row['final_tracking_error_km_delta']:+.2f} | "
            f"{row['final_tracking_error_km_pct_delta']:+.2f}% |"
        )
    lines += [""]
    (out / f"surface_{key}_vs_tanh_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--activation", required=True, choices=("elu", "silu", "relu")
    )
    parser.add_argument("--candidate-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    key = args.activation
    activation = {"elu": "ELU", "silu": "SiLU", "relu": "ReLU"}[key]
    cand_dir = Path(args.candidate_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    tanh_summary = pd.read_csv(BASELINE_DIR / "surface_main_summary.csv")
    tanh_seeds = pd.read_csv(BASELINE_DIR / "surface_main_seed_medians.csv")
    cand_summary = pd.read_csv(cand_dir / "surface_main_summary.csv")
    cand_seeds = pd.read_csv(cand_dir / "surface_main_seed_medians.csv")
    validate(tanh_summary, tanh_seeds, cand_summary, cand_seeds)

    conditions = build_conditions(tanh_summary, cand_summary, key)
    fleet_speed = build_fleet_speed(conditions, key)
    overall = build_overall(conditions, key)
    paired = build_paired(tanh_seeds, cand_seeds, key)
    conditions.to_csv(out / f"surface_{key}_vs_tanh_conditions.csv", index=False)
    fleet_speed.to_csv(out / f"surface_{key}_vs_tanh_fleet_speed.csv", index=False)
    overall.to_csv(out / f"surface_{key}_vs_tanh_overall.csv", index=False)
    paired.to_csv(out / f"surface_{key}_vs_tanh_paired_seeds.csv", index=False)
    write_report(overall, fleet_speed, activation, key, out)
    report = {
        "status": "pass",
        "activation": activation,
        "conditions": 40,
        "training_seeds": 10,
        "baseline": str(BASELINE_DIR),
        "candidate": str(cand_dir),
        "overall": overall.to_dict(orient="records"),
    }
    (out / f"surface_{key}_vs_tanh_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
