"""Shared configuration for controlled surface/underwater activation studies."""

from __future__ import annotations

import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PIPE = Path(__file__).resolve().parent
RUNS = ROOT / "runs" / "activation_experiments"
BASELINE_RESULTS = ROOT / "results" / "primary"
PYTHON = os.environ.get("PYTHON_BIN", sys.executable)

SURFACE_FLEETS = (4, 8, 12, 16)
SURFACE_SPEEDS = (12.0, 20.0)
SURFACE_SEEDS = tuple(range(10))
SURFACE_RADII = (100, 200, 400, 600, 800)
SURFACE_NENV = 2
SURFACE_MAX_JOBS = 2

UW_DEPTHS = (0, 10, 20, 30, 40, 50, 60)
UW_SPEEDS = (1.5, 2.0)
UW_SEEDS = tuple(range(10))
UW_NENV = 4
UW_MAX_JOBS = 5
UW_DURATION_H = 20
UW_START_KM = 200.0

ACTIVATIONS = {
    "elu": {
        "name": "ELU",
        "nn_name": "ELU",
        "surface_script": ROOT
        / "code"
        / "activation_experiments"
        / "surface_elu"
        / "train_surface_elu.py",
        "uw_script": ROOT
        / "code"
        / "activation_experiments"
        / "underwater_elu"
        / "train_uwflow_sb3_elu.py",
        "uw_policy_module": "shared_per_agent_elu",
        "uw_policy_class": "SharedPerAgentELUPolicy",
    },
    "silu": {
        "name": "SiLU",
        "nn_name": "SiLU",
        "surface_script": ROOT
        / "code"
        / "activation_experiments"
        / "surface_silu"
        / "train_surface_silu.py",
        "uw_script": ROOT
        / "code"
        / "activation_experiments"
        / "underwater_silu"
        / "train_uwflow_sb3_silu.py",
        "uw_policy_module": "shared_per_agent_silu",
        "uw_policy_class": "SharedPerAgentSiLUPolicy",
    },
    "relu": {
        "name": "ReLU",
        "nn_name": "ReLU",
        "surface_script": ROOT
        / "code"
        / "activation_experiments"
        / "surface_relu"
        / "train_surface_relu.py",
        "uw_script": ROOT
        / "code"
        / "activation_experiments"
        / "underwater_relu"
        / "train_uwflow_sb3_relu.py",
        "uw_policy_module": "shared_per_agent_relu",
        "uw_policy_class": "SharedPerAgentReLUPolicy",
    },
}


def get_spec(activation: str) -> dict[str, object]:
    key = activation.strip().lower()
    if key not in ACTIVATIONS:
        raise ValueError(
            f"unsupported activation {activation!r}; expected elu, silu, or relu"
        )
    spec = dict(ACTIVATIONS[key])
    spec["key"] = key
    spec["surface_dir"] = RUNS / f"surface_{key}"
    spec["uw_dir"] = RUNS / f"underwater_{key}"
    return spec
