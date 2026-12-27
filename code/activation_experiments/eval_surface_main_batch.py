#!/usr/bin/env python3
"""Evaluate one surface variant/speed while loading TC fields only once."""

from __future__ import annotations

import fcntl
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SPEED = float(sys.argv[1])
VARIANT = sys.argv[2]
RADII = tuple(float(x) for x in sys.argv[3:])
if not RADII:
    raise SystemExit("usage: eval_surface_main_batch.py SPEED VARIANT RADIUS [RADIUS ...]")

MODEL_DIR = Path(
    os.environ.get(
        "SURFACE_MODEL_DIR",
        str(
            ROOT
            / "runs"
            / "activation_experiments"
            / f"surface_{VARIANT}"
            / "models"
        ),
    )
)
RESULT_DIR = Path(
    os.environ.get(
        "SURFACE_RESULT_DIR",
        str(
            ROOT
            / "runs"
            / "activation_experiments"
            / f"surface_{VARIANT}"
            / "results"
            / "evaluation"
        ),
    )
)
LOG_DIR = RESULT_DIR / "logs"
SPLIT = Path(os.environ["SPLIT_JSON"])
SEGCSV = Path(os.environ["SEGMENTS_CSV"])
R_TRAIN = float(os.environ.get("XFER_R_TRAIN", "800"))
LIMIT = int(os.environ.get("XFER_LIMIT", "0"))
DUMP_SEGMENTS = os.environ.get("SURFACE_DUMP_SEGMENTS", "0") == "1"
DUMP_PER_CONDITION = (
    os.environ.get("SURFACE_DUMP_PER_CONDITION", "0") == "1"
)
SEEDS = tuple(
    int(x) for x in os.environ.get("SURFACE_SEEDS", "0").split()
)

# eval_deploy_xfer parses argv at import time.  Supply harmless placeholders;
# this module reuses only its numerical rollout helper.
sys.argv = ["eval_deploy_xfer.py", "/tmp/unused-model.zip", "4", "100", "1"]
import code.surface.eval_deploy_xfer as rollout  # noqa: E402
from code.surface.fleet_segment_env import FleetSegmentEnv  # noqa: E402
from code.surface.nearest_tc import NearestTCCatalog  # noqa: E402
from code.surface.surface_wind_env import load_storm  # noqa: E402

if not np.isclose(rollout.VMAX, SPEED):
    raise SystemExit(
        f"FLEET_VMAX mismatch: evaluator={rollout.VMAX:g}, requested={SPEED:g}"
    )


def write_evaluation(
    log_path: Path, done_path: Path, rows: list[dict], n_auv: int
) -> None:
    df = pd.DataFrame(rows)
    n_seg = max(len(df), 1)
    sem_dist = float(df.dist.std(ddof=1) / np.sqrt(n_seg)) if n_seg > 1 else 0.0
    sem_path = float(df.path.std(ddof=1) / np.sqrt(n_seg)) if n_seg > 1 else 0.0
    sem_vmean = float(df.vmean.std(ddof=1) / np.sqrt(n_seg)) if n_seg > 1 else 0.0
    final_mean = float(df.final_dist.mean())
    final_sem = (
        float(df.final_dist.std(ddof=1) / np.sqrt(n_seg)) if n_seg > 1 else 0.0
    )
    centre_mean = float(df.centre_dist.mean())
    centre_sem = (
        float(df.centre_dist.std(ddof=1) / np.sqrt(n_seg))
        if n_seg > 1 else 0.0
    )
    final_centre_mean = float(df.final_centre_dist.mean())
    final_centre_sem = (
        float(df.final_centre_dist.std(ddof=1) / np.sqrt(n_seg))
        if n_seg > 1 else 0.0
    )
    max_surface_current = (
        float(df.max_surface_current_ms.max())
        if "max_surface_current_ms" in df
        else 0.0
    )
    max_formation_offset_drift = (
        float(df.max_formation_offset_drift_km.max())
        if "max_formation_offset_drift_km" in df
        else 0.0
    )
    nearest_mean = float(df.nearest_tc_dist.mean())
    nearest_final_mean = float(df.final_nearest_tc_dist.mean())
    multi_tc_step_fraction = float(df.multi_tc_step_fraction.mean())
    text = "\n".join(
        [
            f"batch surface variant={VARIANT} vmax={SPEED:g} n_auv={n_auv} "
            f"R_train={R_TRAIN:g} D={rollout.D_FIXED:g} rows={len(df)}",
            f"ROW|{R_TRAIN:.0f}|{rollout.D_FIXED:.0f}|{n_auv}|"
            f"{df.dist.mean():.1f}|{sem_dist:.2f}|{df.path.mean():.1f}|"
            f"{sem_path:.2f}|{df.vmean.mean():.2f}|{sem_vmean:.3f}|"
            f"{df.T_h.mean():.2f}|{df.land_frac.mean():.4f}|"
            f"{df.touched.mean():.3f}|{df.dep_centre_km.mean():.1f}|"
            f"{df.dep_coast_km.mean():.1f}|{df.init_land_frac.mean():.2f}|{len(df)}",
            f"FINALROW|{R_TRAIN:.0f}|{rollout.D_FIXED:.0f}|"
            f"{n_auv}|{final_mean:.1f}|{final_sem:.2f}|{len(df)}",
            f"CENTERROW|{R_TRAIN:.0f}|{rollout.D_FIXED:.0f}|{n_auv}|"
            f"{centre_mean:.1f}|{centre_sem:.2f}|"
            f"{final_centre_mean:.1f}|{final_centre_sem:.2f}|{len(df)}",
            f"CONSTRAINTROW|{R_TRAIN:.0f}|{rollout.D_FIXED:.0f}|"
            f"{n_auv}|{df.max_prop_speed_ms.max():.6f}|"
            f"{df.max_accel_mps2.max():.6f}|{df.max_yaw_rate_dps.max():.6f}|"
            f"{max_surface_current:.6f}",
            f"RIGIDROW|{R_TRAIN:.0f}|{rollout.D_FIXED:.0f}|"
            f"{n_auv}|{max_formation_offset_drift:.9f}",
            f"NEARESTROW|{R_TRAIN:.0f}|{rollout.D_FIXED:.0f}|"
            f"{n_auv}|{nearest_mean:.1f}|{nearest_final_mean:.1f}|"
            f"{multi_tc_step_fraction:.6f}",
        ]
    )
    log_path.write_text(text + "\n")
    done_path.touch()


def main() -> None:
    use_surface_current = os.environ.get("DYN_SURFACE_CURRENT", "0") == "1"
    if os.environ.get("NEAREST_TC_METRICS", "0") == "1":
        rollout.NEAREST_CATALOG = NearestTCCatalog()

    split = json.loads(SPLIT.read_text())
    storms = split[os.environ.get("SPLIT_KEY", "test")]
    seg = pd.read_csv(SEGCSV)
    seg = seg[seg.storm.isin(storms)].reset_index(drop=True)
    if LIMIT > 0:
        seg = seg.iloc[:LIMIT].reset_index(drop=True)

    print(f"preload variant={VARIANT} vmax={SPEED:g} storms={len(storms)}", flush=True)
    data = {
        storm: load_storm(
            storm,
            use_uv=True,
            crop_margin_km=R_TRAIN + 200.0,
            use_sst=False,
            use_hycom0=use_surface_current,
            hycom0_native=False,
            use_mslp=False,
            hycom0_motion_only=True,
        )
        for storm in storms
    }
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    fleets = [
        int(x)
        for x in os.environ.get("SURFACE_FLEET_SIZES", "4 8 12 16").split()
    ]
    segment_path = RESULT_DIR / "segments_by_radius.csv"
    per_condition_dir = RESULT_DIR / "segments"
    if DUMP_PER_CONDITION:
        per_condition_dir.mkdir(parents=True, exist_ok=True)
    segment_records: list[dict] = []
    if DUMP_SEGMENTS and segment_path.is_file():
        segment_records = pd.read_csv(segment_path).to_dict("records")
    for n_auv in fleets:
        for seed in SEEDS:
            lock_path = LOG_DIR / f".batch_v{SPEED:g}_n{n_auv}_s{seed}.lock"
            lock_stream = lock_path.open("a+")
            try:
                fcntl.flock(lock_stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(
                    f"skip n={n_auv} seed={seed}: another batch evaluator is active",
                    flush=True,
                )
                lock_stream.close()
                continue
            model_path = MODEL_DIR / (
                f"surface_n{n_auv}_v{SPEED:g}_s{seed}.zip"
            )
            if not model_path.is_file():
                raise SystemExit(f"missing model: {model_path}")
            model = rollout.PPO.load(model_path, device="cpu")
            env = FleetSegmentEnv(
                storms=storms,
                segments_df=seg,
                use_uv=True,
                n_auv=n_auv,
                smooth_penalty=0.05,
                spacing_deg=0.25,
                patch_n=1,
                deploy_radius=R_TRAIN,
                formation=rollout.FORMATION,
                ring_radius=rollout.RING_RADIUS,
                sst_mode="none",
                use_mslp=False,
                vmax=rollout.VMAX,
                preloaded=data,
            )
            for radius in RADII:
                tag = f"n{n_auv}_v{SPEED:g}_s{seed}_d{radius:g}"
                log_path = LOG_DIR / f"{tag}.log"
                done_path = LOG_DIR / f"{tag}.done"
                if done_path.is_file():
                    print(f"skip {tag}", flush=True)
                    continue
                rollout.D_FIXED = radius
                rows = [
                    rollout.run_segment(model, env, row, idx, seed)
                    for idx, (_, row) in enumerate(seg.iterrows())
                ]
                write_evaluation(log_path, done_path, rows, n_auv)
                if DUMP_PER_CONDITION:
                    condition_path = per_condition_dir / f"{tag}_seg.csv"
                    tmp_condition = condition_path.with_suffix(".csv.tmp")
                    pd.DataFrame(rows).to_csv(tmp_condition, index=False)
                    tmp_condition.replace(condition_path)
                if DUMP_SEGMENTS:
                    for idx, (result, (_, segment_row)) in enumerate(
                        zip(rows, seg.iterrows())
                    ):
                        segment_records.append(
                            {
                                "seed": seed,
                                "radius_km": radius,
                                "segment_index": idx,
                                "storm": segment_row["storm"],
                                "t0": segment_row["t0"],
                                "mean_tracking_error_km": float(
                                    result["centre_dist"]
                                ),
                                "final_tracking_error_km": float(
                                    result["final_centre_dist"]
                                ),
                                "mean_nearest_tc_error_km": float(
                                    result["nearest_tc_dist"]
                                ),
                                "final_nearest_tc_error_km": float(
                                    result["final_nearest_tc_dist"]
                                ),
                                "final_nearest_tc": result[
                                    "final_nearest_tc_name"
                                ],
                                "multi_tc_step_fraction": float(
                                    result["multi_tc_step_fraction"]
                                ),
                                "path_km": float(result["path"]),
                                "max_formation_offset_drift_km": float(
                                    result["max_formation_offset_drift_km"]
                                ),
                            }
                        )
                    segment_df = pd.DataFrame(segment_records)
                    segment_df = segment_df.drop_duplicates(
                        subset=["seed", "radius_km", "segment_index"],
                        keep="last",
                    )
                    tmp_segment = segment_path.with_suffix(".csv.tmp")
                    segment_df.to_csv(tmp_segment, index=False)
                    tmp_segment.replace(segment_path)
                print(f"done {tag}", flush=True)
            lock_stream.close()


if __name__ == "__main__":
    main()
