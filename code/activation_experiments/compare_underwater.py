#!/usr/bin/env python3
"""Compare an underwater IPPO activation summary with the official Tanh baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from common import ROOT


KEYS = ["depth_m", "vmax_ms"]
METRICS = {
    "mean_current_speed_ms": {
        "label": "Mean experienced current (m/s)",
        "better": "higher",
    },
    "geometric_coverage_km2": {
        "label": "Geometric coverage (km²)",
        "better": "higher",
    },
    "current_weighted_coverage": {
        "label": "Current-weighted coverage",
        "better": "higher",
    },
    "path_km": {"label": "Path length (km)", "better": "neutral"},
}
BASELINE_DIR = ROOT / "results" / "primary"


def better_mask(values: pd.Series, direction: str) -> pd.Series:
    if direction == "higher":
        return values > 0
    if direction == "lower":
        return values < 0
    return pd.Series(False, index=values.index)


def validate(tanh_summary, tanh_seeds, cand_summary, cand_seeds):
    for name, frame in (("Tanh", tanh_summary), ("Candidate", cand_summary)):
        if len(frame) != 14:
            raise AssertionError(f"{name} must have 14 conditions, got {len(frame)}")
        if not (frame["n_training_seeds"] == 10).all():
            raise AssertionError(f"{name} does not have 10 seeds")
    if not tanh_summary[KEYS].sort_values(KEYS).reset_index(drop=True).equals(
        cand_summary[KEYS].sort_values(KEYS).reset_index(drop=True)
    ):
        raise AssertionError("underwater condition grids differ")
    for name, seed_df, summary_df in (
        ("Tanh", tanh_seeds, tanh_summary),
        ("Candidate", cand_seeds, cand_summary),
    ):
        if len(seed_df) != 140:
            raise AssertionError(f"{name} seed medians must have 140 rows")
        if set(seed_df["training_seed"].unique()) != set(range(10)):
            raise AssertionError(f"{name} seed set is not 0..9")
        recomputed = seed_df.groupby(KEYS)[list(METRICS)].mean().reset_index()
        published = summary_df[KEYS + [f"{m}_mean" for m in METRICS]]
        merged = recomputed.merge(published, on=KEYS, validate="one_to_one")
        for metric in METRICS:
            if np.abs(merged[metric] - merged[f"{metric}_mean"]).max() > 1e-9:
                raise AssertionError(f"{name} summary mismatch for {metric}")


def build_conditions(tanh: pd.DataFrame, cand: pd.DataFrame, key: str) -> pd.DataFrame:
    indexed = cand.set_index(KEYS)
    rows = []
    for _, rec in tanh.sort_values(KEYS).iterrows():
        other = indexed.loc[(rec["depth_m"], rec["vmax_ms"])]
        row = {"depth_m": float(rec["depth_m"]), "vmax_ms": float(rec["vmax_ms"])}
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


def build_by_depth(conditions: pd.DataFrame, key: str) -> pd.DataFrame:
    rows = []
    for depth, group in conditions.groupby("depth_m"):
        row = {"depth_m": float(depth), "n_speeds": len(group)}
        for metric, spec in METRICS.items():
            delta = group[f"{metric}_delta"]
            base = group[f"{metric}_tanh_mean"].mean()
            cand = group[f"{metric}_{key}_mean"].mean()
            row[f"{metric}_tanh_mean"] = float(base)
            row[f"{metric}_{key}_mean"] = float(cand)
            row[f"{metric}_delta"] = float(cand - base)
            row[f"{metric}_pct_delta"] = (
                100.0 * float(cand - base) / abs(float(base)) if base else np.nan
            )
            row[f"{metric}_{key}_better_speeds"] = int(
                better_mask(delta, spec["better"]).sum()
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values("depth_m").reset_index(drop=True)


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


def build_algorithm_subset(
    tanh_seeds: pd.DataFrame, cand_seeds: pd.DataFrame, key: str
) -> pd.DataFrame:
    def subset(df: pd.DataFrame) -> pd.DataFrame:
        return df[
            (df["depth_m"] == 30.0)
            & (df["vmax_ms"] == 1.5)
            & (df["training_seed"].isin([0, 1]))
        ]

    base = subset(tanh_seeds)
    cand = subset(cand_seeds)
    rows = []
    for metric, spec in METRICS.items():
        rows.append(
            {
                "metric": metric,
                "label": spec["label"],
                "better": spec["better"],
                "n_training_seeds": 2,
                "tanh_mean": float(base[metric].mean()),
                "tanh_std": float(base[metric].std(ddof=1)),
                f"{key}_mean": float(cand[metric].mean()),
                f"{key}_std": float(cand[metric].std(ddof=1)),
                "delta": float(cand[metric].mean() - base[metric].mean()),
            }
        )
    return pd.DataFrame(rows)


def write_report(
    overall, by_depth, algorithm, activation: str, key: str, out: Path
) -> None:
    lines = [
        f"# Underwater IPPO {activation} vs Tanh",
        "",
        "Matched 140-model underwater matrix over 14 depth-speed conditions.",
        "",
        "| Metric | Tanh | " + activation + " | Delta | % change |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, row in overall.iterrows():
        lines.append(
            f"| {row['label']} | {row['tanh_mean']:.4f} | "
            f"{row[f'{key}_mean']:.4f} | {row['delta']:+.4f} | "
            f"{row['pct_delta']:+.2f}% |"
        )
    lines += [
        "",
        "## Mean experienced current by depth",
        "",
        "| Depth | Tanh | " + activation + " | Delta | % |",
        "|---:|---:|---:|---:|---:|",
    ]
    for _, row in by_depth.iterrows():
        lines.append(
            f"| {row['depth_m']:g} m | "
            f"{row['mean_current_speed_ms_tanh_mean']:.4f} | "
            f"{row[f'mean_current_speed_ms_{key}_mean']:.4f} | "
            f"{row['mean_current_speed_ms_delta']:+.4f} | "
            f"{row['mean_current_speed_ms_pct_delta']:+.2f}% |"
        )
    lines += [
        "",
        "## Representative IPPO subset (30 m, 1.5 m/s, seeds 0-1)",
        "",
        "| Metric | Tanh | " + activation + " | Delta |",
        "|---|---:|---:|---:|",
    ]
    for _, row in algorithm.iterrows():
        lines.append(
            f"| {row['label']} | {row['tanh_mean']:.4f} | "
            f"{row[f'{key}_mean']:.4f} | {row['delta']:+.4f} |"
        )
    lines += [""]
    (out / f"underwater_{key}_vs_tanh_report.md").write_text(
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

    tanh_summary = pd.read_csv(BASELINE_DIR / "underwater_ippo_summary.csv")
    tanh_seeds = pd.read_csv(BASELINE_DIR / "underwater_ippo_seed_medians.csv")
    cand_summary = pd.read_csv(cand_dir / "underwater_ippo_summary.csv")
    cand_seeds = pd.read_csv(cand_dir / "underwater_ippo_seed_medians.csv")
    validate(tanh_summary, tanh_seeds, cand_summary, cand_seeds)

    conditions = build_conditions(tanh_summary, cand_summary, key)
    by_depth = build_by_depth(conditions, key)
    overall = build_overall(conditions, key)
    paired = build_paired(tanh_seeds, cand_seeds, key)
    algorithm = build_algorithm_subset(tanh_seeds, cand_seeds, key)
    conditions.to_csv(
        out / f"underwater_{key}_vs_tanh_conditions.csv", index=False
    )
    by_depth.to_csv(
        out / f"underwater_{key}_vs_tanh_by_depth.csv", index=False
    )
    overall.to_csv(
        out / f"underwater_{key}_vs_tanh_overall.csv", index=False
    )
    paired.to_csv(
        out / f"underwater_{key}_vs_tanh_paired_seeds.csv", index=False
    )
    algorithm.to_csv(
        out / f"underwater_{key}_vs_tanh_algorithm_condition.csv", index=False
    )
    write_report(overall, by_depth, algorithm, activation, key, out)
    report = {
        "status": "pass",
        "activation": activation,
        "conditions": 14,
        "training_seeds": 10,
        "baseline": str(BASELINE_DIR),
        "candidate": str(cand_dir),
        "overall": overall.to_dict(orient="records"),
    }
    (out / f"underwater_{key}_vs_tanh_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
