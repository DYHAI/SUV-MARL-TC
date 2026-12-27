#!/usr/bin/env python3
"""Run one independent surface activation experiment end-to-end."""

from __future__ import annotations

import argparse
import ast
import fcntl
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    PYTHON,
    ROOT,
    SURFACE_FLEETS,
    SURFACE_MAX_JOBS,
    SURFACE_NENV,
    SURFACE_RADII,
    SURFACE_SEEDS,
    SURFACE_SPEEDS,
    get_spec,
)


ELU_TRAIN = ROOT / "code" / "activation_experiments" / "surface_elu" / "train_surface_elu.py"
EXPECTED_PARAMS = {4: 141061, 8: 147205, 12: 153349, 16: 159493}


def model_name(key: str, n_auv: int, speed: float, seed: int) -> str:
    return f"surface_{key}_n{n_auv}_v{speed:g}_s{seed}.zip"


def expected_model_paths(exp: Path, key: str) -> list[Path]:
    return [
        exp / "models" / model_name(key, n_auv, speed, seed)
        for seed in SURFACE_SEEDS
        for speed in SURFACE_SPEEDS
        for n_auv in SURFACE_FLEETS
    ]


def surface_env(exp: Path, speed: float, n_auv: int, seed: int) -> dict[str, str]:
    env = os.environ.copy()
    pythonpath = os.pathsep.join(
        [str(exp), str(ROOT), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    env.update(
        {
            "DYNAMICS_MODE": "constrained",
            "DYN_SURFACE_CURRENT": "0",
            "DYN_SURFACE_ACC_MS2": "0.02",
            "DYN_SURFACE_DEC_MS2": "0.03",
            "DYN_SURFACE_YAW_DEG_S": "1.0",
            "DYN_SURFACE_MIN_TURN_RADIUS_M": "200",
            "OBS_HEADING": "1",
            "SPLIT_JSON": str(ROOT / "data" / "typhoon_split_400.json"),
            "SEGMENTS_CSV": str(ROOT / "data" / "segments_primary_400.csv"),
            "FLEET_MODEL_DIR": str(exp / "models"),
            "FLEET_VMAX": f"{speed:g}",
            "RIGID_FORMATION": "1",
            "FORMATION": "ring",
            "FORMATION_RADIUS_KM": "100",
            "ACTION_FILTER_BETA": "0.8",
            "SEED": str(seed),
            "NENV": str(SURFACE_NENV),
            "DEPLOY_OCEAN_ONLY": "1",
            "DEPLOY_MIN_COAST_KM": "100",
            "SAFETY_MARGIN_KM": "100",
            "OBS_AGENT_ID": "0",
            "SST_MODE": "none",
            "USE_MSLP": "0",
            "STORAGE16": "0",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONPATH": pythonpath,
        }
    )
    return env


def run_training(exp: Path, spec: dict[str, object], steps: int, max_jobs: int) -> None:
    marker = exp / "TRAINING.done"
    expected = expected_model_paths(exp, str(spec["key"]))
    if marker.is_file() and all(path.is_file() for path in expected):
        print(f"[train] {spec['name']} already complete", flush=True)
        return
    (exp / "models").mkdir(parents=True, exist_ok=True)
    (exp / "logs" / "training").mkdir(parents=True, exist_ok=True)
    jobs = []
    for seed in SURFACE_SEEDS:
        for speed in SURFACE_SPEEDS:
            for n_auv in SURFACE_FLEETS:
                name = Path(model_name(str(spec["key"]), n_auv, speed, seed)).stem
                jobs.append(
                    {
                        "name": name,
                        "command": [
                            PYTHON,
                            str(spec["surface_script"]),
                            str(steps),
                            f"{name}.zip",
                            "0.8",
                            str(n_auv),
                            "800",
                        ],
                        "env": surface_env(exp, speed, n_auv, seed),
                        "log": exp / "logs" / "training" / f"{name}.log",
                        "output": exp / "models" / f"{name}.zip",
                    }
                )
    assert len(jobs) == 80
    manifest = {
        "activation": spec["name"],
        "experiment_dir": str(exp),
        "models": 80,
        "n_env": SURFACE_NENV,
        "total_steps": steps,
        "seed_list": list(SURFACE_SEEDS),
        "fleets": list(SURFACE_FLEETS),
        "speeds_ms": list(SURFACE_SPEEDS),
        "max_concurrent_jobs": max_jobs,
        "training_script": str(spec["surface_script"]),
        "activation_fn": f"nn.{spec['nn_name']}",
    }
    (exp / "training_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    pending = [job for job in jobs if not job["output"].is_file()]
    running: dict[str, tuple[dict[str, object], subprocess.Popen[bytes], float]] = {}
    failures: dict[str, int] = {}
    print(
        f"[train] {spec['name']} total=80 complete={80 - len(pending)} "
        f"max_jobs={max_jobs} n_env={SURFACE_NENV}",
        flush=True,
    )
    while pending or running:
        while pending and len(running) < max_jobs:
            job = pending.pop(0)
            log = job["log"].open("ab")
            log.write(
                f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                f"launch {job['name']}\n".encode()
            )
            log.flush()
            proc = subprocess.Popen(
                job["command"],
                cwd=ROOT,
                env=job["env"],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            log.close()
            running[job["name"]] = (job, proc, time.time())
            print(f"[start] {job['name']} pid={proc.pid}", flush=True)
        for name, (job, proc, started) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            elapsed = (time.time() - started) / 60.0
            del running[name]
            if rc == 0 and job["output"].is_file():
                print(f"[done] {name} {elapsed:.1f} min", flush=True)
            else:
                attempts = failures.get(name, 0) + 1
                failures[name] = attempts
                print(
                    f"[fail] {name} rc={rc} attempt={attempts} log={job['log']}",
                    flush=True,
                )
                if attempts <= 2:
                    pending.append(job)
                else:
                    raise RuntimeError(f"training failed: {name}")
        time.sleep(5.0)
    marker.write_text(
        json.dumps(
            {
                "status": "complete",
                "activation": spec["name"],
                "models": 80,
                "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def parse_ast(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def class_map(tree: ast.Module) -> dict[str, ast.ClassDef]:
    return {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
    }


def function_map(tree: ast.Module) -> dict[str, ast.FunctionDef]:
    return {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }


def top_assignments(tree: ast.Module) -> dict[str, ast.AST]:
    out: dict[str, ast.AST] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name):
            out[target.id] = node.value
        elif (
            isinstance(target, (ast.Tuple, ast.List))
            and isinstance(node.value, (ast.Tuple, ast.List))
            and len(target.elts) == len(node.value.elts)
        ):
            for name, value in zip(target.elts, node.value.elts):
                if isinstance(name, ast.Name):
                    out[name.id] = value
    return out


def strip_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return list(body[1:])
    return list(body)


def class_dump(node: ast.ClassDef) -> str:
    stripped = ast.ClassDef(
        name=node.name,
        bases=node.bases,
        keywords=node.keywords,
        body=strip_docstring(node.body),
        decorator_list=node.decorator_list,
        type_params=getattr(node, "type_params", []),
    )
    return ast.dump(stripped, include_attributes=False)


def function_dump(node: ast.FunctionDef) -> str:
    stripped = ast.FunctionDef(
        name=node.name,
        args=node.args,
        body=strip_docstring(node.body),
        decorator_list=node.decorator_list,
        returns=node.returns,
        type_comment=node.type_comment,
        type_params=getattr(node, "type_params", []),
    )
    return ast.dump(stripped, include_attributes=False)


def audit_code(exp: Path, spec: dict[str, object]) -> None:
    exp.mkdir(parents=True, exist_ok=True)
    ref = parse_ast(ELU_TRAIN)
    cur = parse_ast(Path(spec["surface_script"]))
    ref_assign = top_assignments(ref)
    cur_assign = top_assignments(cur)
    ignored = {"OUT_NAME", "ACTIVATION_NAME", "ACTIVATION_FN"}
    if set(ref_assign) - ignored != set(cur_assign) - ignored:
        raise AssertionError("surface training top-level assignments differ")
    for name in set(ref_assign) - ignored:
        if ast.dump(ref_assign[name], include_attributes=False) != ast.dump(
            cur_assign[name], include_attributes=False
        ):
            raise AssertionError(f"surface training constant differs: {name}")
    if ast.literal_eval(cur_assign["ACTIVATION_NAME"]) != spec["name"]:
        raise AssertionError("wrong surface ACTIVATION_NAME")
    activation_fn = cur_assign["ACTIVATION_FN"]
    if not (
        isinstance(activation_fn, ast.Attribute)
        and activation_fn.attr == spec["nn_name"]
        and isinstance(activation_fn.value, ast.Name)
        and activation_fn.value.id == "nn"
    ):
        raise AssertionError("wrong surface ACTIVATION_FN")
    ref_classes = class_map(ref)
    cur_classes = class_map(cur)
    for name in ("FlatFleetSegmentEnvActFilter", "LogCallback"):
        if class_dump(ref_classes[name]) != class_dump(cur_classes[name]):
            raise AssertionError(f"surface class differs: {name}")
    ref_functions = function_map(ref)
    cur_functions = function_map(cur)
    for name in ("make_env", "main"):
        if function_dump(ref_functions[name]) != function_dump(cur_functions[name]):
            raise AssertionError(f"surface function differs: {name}")
    report = {
        "status": "pass",
        "activation": spec["name"],
        "only_activation_constants_changed_vs_ELU": True,
        "unchanged_classes": ["FlatFleetSegmentEnvActFilter", "LogCallback"],
        "unchanged_functions": ["make_env", "main"],
    }
    (exp / "code_audit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


def audit_models(exp: Path, spec: dict[str, object]) -> None:
    paths = expected_model_paths(exp, str(spec["key"]))
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise AssertionError(f"missing {len(missing)} surface models")
    verified = 0
    for path in paths:
        n_auv = int(re.search(r"_n(\d+)_v", path.name).group(1))
        model = PPO.load(path, device="cpu")
        acts = [
            type(module).__name__
            for _, module in model.policy.named_modules()
            if type(module).__name__ in ("Tanh", "ELU", "SiLU", "ReLU")
        ]
        if len(acts) != 4 or not all(name == spec["nn_name"] for name in acts):
            raise AssertionError(f"wrong activations in {path}: {acts}")
        if sum(p.numel() for p in model.policy.parameters()) != EXPECTED_PARAMS[n_auv]:
            raise AssertionError(f"parameter count mismatch: {path}")
        if int(model.num_timesteps) < int(model._total_timesteps):
            raise AssertionError(f"incomplete training: {path}")
        log = exp / "logs" / "training" / f"{path.stem}.log"
        text = log.read_text(errors="ignore")
        if f"activation={spec['name']}" not in text or "n_env=2" not in text:
            raise AssertionError(f"missing activation/n_env evidence in {log}")
        verified += 1
    report = {
        "status": "pass",
        "activation": spec["name"],
        "models_verified": verified,
        "baseline_results": str(ROOT / "results" / "primary"),
    }
    (exp / "model_audit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


def prepare_aliases(exp: Path, spec: dict[str, object]) -> Path:
    alias_dir = exp / "evaluation_model_aliases"
    alias_dir.mkdir(parents=True, exist_ok=True)
    for seed in SURFACE_SEEDS:
        for speed in SURFACE_SPEEDS:
            for n_auv in SURFACE_FLEETS:
                source = exp / "models" / model_name(
                    str(spec["key"]), n_auv, speed, seed
                )
                alias = alias_dir / f"surface_n{n_auv}_v{speed:g}_s{seed}.zip"
                if alias.is_symlink() or alias.exists():
                    alias.unlink()
                alias.symlink_to(source.resolve())
    return alias_dir


def eval_env(
    exp: Path, alias_dir: Path, speed: float
) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "DYNAMICS_MODE": "constrained",
            "DYN_SURFACE_CURRENT": "0",
            "DYN_SURFACE_ACC_MS2": "0.02",
            "DYN_SURFACE_DEC_MS2": "0.03",
            "DYN_SURFACE_YAW_DEG_S": "1.0",
            "DYN_SURFACE_MIN_TURN_RADIUS_M": "200",
            "OBS_HEADING": "1",
            "SPLIT_JSON": str(ROOT / "data" / "typhoon_split_400.json"),
            "SEGMENTS_CSV": str(ROOT / "data" / "segments_primary_400.csv"),
            "SURFACE_MODEL_DIR": str(alias_dir),
            "SURFACE_RESULT_DIR": str(exp / "results" / "evaluation"),
            "SURFACE_FLEET_SIZES": " ".join(str(x) for x in SURFACE_FLEETS),
            "SURFACE_SEEDS": " ".join(str(x) for x in SURFACE_SEEDS),
            "SURFACE_DUMP_PER_CONDITION": "1",
            "SURFACE_DUMP_SEGMENTS": "0",
            "XFER_R_TRAIN": "800",
            "XFER_LIMIT": "0",
            "FLEET_VMAX": f"{speed:g}",
            "RIGID_FORMATION": "1",
            "FORMATION": "ring",
            "FORMATION_RADIUS_KM": "100",
            "ACTION_FILTER_BETA": "0.8",
            "DEPLOY_OCEAN_ONLY": "1",
            "DEPLOY_MIN_COAST_KM": "100",
            "SAFETY_MARGIN_KM": "100",
            "OBS_AGENT_ID": "0",
            "SST_MODE": "none",
            "USE_MSLP": "0",
            "STORAGE16": "0",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "CUDA_VISIBLE_DEVICES": "",
        }
    )
    return env


def verify_evaluation(exp: Path) -> None:
    seg_dir = exp / "results" / "evaluation" / "segments"
    expected = {
        f"n{n}_v{speed:g}_s{seed}_d{radius}_seg.csv"
        for speed in SURFACE_SPEEDS
        for n in SURFACE_FLEETS
        for seed in SURFACE_SEEDS
        for radius in SURFACE_RADII
    }
    files = sorted(seg_dir.glob("*_seg.csv"))
    names = {path.name for path in files}
    if names != expected:
        raise AssertionError(
            f"evaluation files mismatch: missing={len(expected - names)} "
            f"extra={len(names - expected)}"
        )
    for path in files:
        with path.open("r", encoding="utf-8") as stream:
            header = stream.readline().rstrip("\n").split(",")
            rows = sum(1 for _ in stream)
        if rows != 262:
            raise AssertionError(f"expected 262 rows in {path.name}, found {rows}")
        required = {"final_centre_dist", "centre_dist", "path", "vmean"}
        if not required.issubset(header):
            raise AssertionError(f"missing columns in {path.name}")


def evaluate(exp: Path, spec: dict[str, object]) -> None:
    marker = exp / "EVALUATION.done"
    if marker.is_file():
        verify_evaluation(exp)
        print(f"[eval] {spec['name']} already complete", flush=True)
        return
    alias_dir = prepare_aliases(exp, spec)
    eval_dir = exp / "results" / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    log_dir = exp / "logs" / "evaluation"
    log_dir.mkdir(parents=True, exist_ok=True)
    procs = []
    for speed in SURFACE_SPEEDS:
        log = (log_dir / f"eval_v{speed:g}.log").open("ab")
        log.write(
            f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
            f"eval {spec['name']} vmax={speed:g}\n".encode()
        )
        log.flush()
        proc = subprocess.Popen(
            [
                PYTHON,
                str(Path(__file__).resolve().parent / "eval_surface_main_batch.py"),
                f"{speed:g}",
                str(spec["key"]),
                *(str(radius) for radius in SURFACE_RADII),
            ],
            cwd=ROOT,
            env=eval_env(exp, alias_dir, speed),
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        log.close()
        procs.append((speed, proc))
        print(f"[eval-start] {spec['name']} vmax={speed:g} pid={proc.pid}", flush=True)
    for speed, proc in procs:
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"surface eval failed: {spec['name']} vmax={speed:g}")
    verify_evaluation(exp)
    summary_env = os.environ.copy()
    summary_env.update(
        {
            "PRIMARY_SURFACE_MAIN_DIR": str(eval_dir / "segments"),
            "PRIMARY_MEDIAN_OUT": str(exp / "results" / "summary"),
        }
    )
    subprocess.run(
        [
            PYTHON,
            str(Path(__file__).resolve().parent / "aggregate_surface.py"),
        ],
        cwd=ROOT,
        env=summary_env,
        check=True,
    )
    marker.write_text(
        json.dumps(
            {
                "status": "complete",
                "activation": spec["name"],
                "conditions": 400,
                "segments_per_condition": 262,
                "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[eval-done] {spec['name']} 400 conditions complete", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--activation", required=True, choices=("elu", "silu", "relu")
    )
    parser.add_argument("--steps", type=int, default=2_000_000)
    parser.add_argument("--max-jobs", type=int, default=SURFACE_MAX_JOBS)
    args = parser.parse_args()
    spec = dict(get_spec(args.activation))
    spec["key"] = args.activation
    exp = Path(spec["surface_dir"])
    exp.mkdir(parents=True, exist_ok=True)
    lock = (exp / "pipeline.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"surface {args.activation} pipeline already active")

    run_training(exp, spec, args.steps, args.max_jobs)
    audit_code(exp, spec)
    audit_models(exp, spec)
    evaluate(exp, spec)
    subprocess.run(
        [
            PYTHON,
            str(Path(__file__).resolve().parent / "compare_surface.py"),
            "--activation",
            args.activation,
            "--candidate-dir",
            str(exp / "results" / "summary"),
            "--output-dir",
            str(exp / "results" / "comparison"),
        ],
        cwd=ROOT,
        check=True,
    )
    (exp / "PIPELINE.done").write_text(
        json.dumps(
            {
                "status": "complete",
                "activation": spec["name"],
                "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
