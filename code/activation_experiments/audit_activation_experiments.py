#!/usr/bin/env python3
"""Audit activation-experiment code paths, weight mapping, and isolation."""

from __future__ import annotations

import json
import re
from pathlib import Path

from stable_baselines3 import PPO

from common import (
    ACTIVATIONS,
    BASELINE_RESULTS,
    ROOT,
    RUNS,
    UW_DEPTHS,
    UW_SEEDS,
    UW_SPEEDS,
    get_spec,
)
from surface_runner import audit_code as audit_surface_code, expected_model_paths
from underwater_runner import audit_code as audit_underwater_code


def activation_types(model: PPO) -> list[str]:
    return [
        type(module).__name__
        for _, module in model.policy.named_modules()
        if type(module).__name__ in ("Tanh", "ELU", "SiLU", "ReLU")
    ]


def main() -> None:
    report: dict[str, object] = {
        "status": "pass",
        "activation_dirs": {},
        "weights": {},
        "baseline_results": {},
        "evaluation_contracts": {},
        "failures": [],
    }
    failures: list[str] = report["failures"]
    activation_roots = [RUNS / f"surface_{key}" for key in ACTIVATIONS] + [
        RUNS / f"underwater_{key}" for key in ACTIVATIONS
    ]
    if len({path.resolve() for path in activation_roots}) != len(activation_roots):
        failures.append("activation output directories are not unique")

    for key, spec in ACTIVATIONS.items():
        full = get_spec(key)
        surface_dir = full["surface_dir"]
        uw_dir = full["uw_dir"]
        audit_surface_code(surface_dir, full)
        audit_underwater_code(uw_dir, full)
        report["activation_dirs"][key] = {
            "surface": str(surface_dir),
            "underwater": str(uw_dir),
        }

        surface_zips = sorted((surface_dir / "models").glob("*.zip"))
        surface_pattern = re.compile(
            rf"^surface_{key}_n(?:4|8|12|16)_v(?:12|20)_s[0-9]\.zip$"
        )
        for path in surface_zips:
            if not surface_pattern.match(path.name):
                failures.append(f"unexpected surface filename: {path}")
                continue
            model = PPO.load(path, device="cpu")
            acts = activation_types(model)
            if len(acts) != 4 or not all(name == spec["nn_name"] for name in acts):
                failures.append(
                    f"surface {key} weight activation mismatch: {path.name} -> {acts}"
                )

        uw_zips = sorted((uw_dir / "models").glob("*.zip"))
        uw_pattern = re.compile(
            r"^uw_d(?:0|10|20|30|40|50|60)_v(?:1\.5|2)_s[0-9]\.zip$"
        )
        for path in uw_zips:
            if not uw_pattern.match(path.name):
                failures.append(f"unexpected underwater filename: {path}")
                continue
            model = PPO.load(path, device="cpu")
            acts = activation_types(model)
            if len(acts) != 4 or not all(name == spec["nn_name"] for name in acts):
                failures.append(
                    f"underwater {key} weight activation mismatch: "
                    f"{path.name} -> {acts}"
                )
            if type(model.policy).__name__ != spec["uw_policy_class"]:
                failures.append(
                    f"underwater {key} policy class mismatch: {path.name}"
                )
        report["weights"][key] = {
            "surface_count": len(surface_zips),
            "underwater_count": len(uw_zips),
        }

        # Every activation has its own evaluator alias and result directories.
        report["evaluation_contracts"][key] = {
            "surface_model_dir": str(surface_dir / "models"),
            "surface_alias_dir": str(surface_dir / "evaluation_model_aliases"),
            "surface_result_dir": str(surface_dir / "results" / "evaluation"),
            "underwater_model_dir": str(uw_dir / "models"),
            "underwater_result_dir": str(uw_dir / "results" / "evaluation"),
        }

    surface_models = {
        key: {
            path.resolve()
            for path in expected_model_paths(
                get_spec(key)["surface_dir"], key
            )
        }
        for key in ACTIVATIONS
    }
    if len(set().union(*surface_models.values())) != sum(
        len(paths) for paths in surface_models.values()
    ):
        failures.append("surface model paths overlap across activations")
    uw_models = {
        key: {
            get_spec(key)["uw_dir"]
            / "models"
            / f"uw_d{depth:g}_v{speed:g}_s{seed}.zip"
            for seed in UW_SEEDS
            for depth in UW_DEPTHS
            for speed in UW_SPEEDS
        }
        for key in ACTIVATIONS
    }
    if len(set().union(*uw_models.values())) != sum(
        len(paths) for paths in uw_models.values()
    ):
        failures.append("underwater model paths overlap across activations")

    for name in (
        "surface_main_summary.csv",
        "surface_main_seed_medians.csv",
        "underwater_ippo_summary.csv",
        "underwater_ippo_seed_medians.csv",
    ):
        path = BASELINE_RESULTS / name
        report["baseline_results"][name] = path.is_file()
        if not path.is_file():
            failures.append(f"missing official baseline result: {path}")

    if failures:
        report["status"] = "fail"
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "audit_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
