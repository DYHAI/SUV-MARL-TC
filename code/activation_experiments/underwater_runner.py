#!/usr/bin/env python3
"""Run one independent underwater IPPO activation experiment end-to-end."""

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
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    PYTHON,
    ROOT,
    UW_DEPTHS,
    UW_DURATION_H,
    UW_MAX_JOBS,
    UW_NENV,
    UW_SEEDS,
    UW_SPEEDS,
    UW_START_KM,
    get_spec,
)


ELU_UW_DIR = ROOT / "code" / "activation_experiments" / "underwater_elu"
ELU_POLICY = ELU_UW_DIR / "shared_per_agent_elu.py"
ELU_TRAIN = ELU_UW_DIR / "train_uwflow_sb3_elu.py"


def model_name(depth: int, speed: float, seed: int) -> str:
    return f"uw_d{depth:g}_v{speed:g}_s{seed}.zip"


def expected_model_paths(exp: Path) -> list[Path]:
    return [
        exp / "models" / model_name(depth, speed, seed)
        for seed in UW_SEEDS
        for depth in UW_DEPTHS
        for speed in UW_SPEEDS
    ]


def training_env(exp: Path) -> dict[str, str]:
    env = os.environ.copy()
    pythonpath = os.pathsep.join(
        [str(exp), str(ROOT), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    env.update(
        {
            "DYNAMICS_MODE": "constrained",
            "DYN_SUB_ACC_MS2": "0.002",
            "DYN_SUB_DEC_MS2": "0.003",
            "DYN_SUB_YAW_DEG_S": "2.0",
            "DYN_SUB_MIN_TURN_RADIUS_M": "100",
            "SPLIT_JSON": str(ROOT / "data" / "typhoon_split_400.json"),
            "SEGMENTS_CSV": str(ROOT / "data" / "segments_primary_400.csv"),
            "UWFLOW_MODEL_DIR": str(exp / "models"),
            "PRELOAD": "1",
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
    expected = expected_model_paths(exp)
    if marker.is_file() and all(path.is_file() for path in expected):
        print(f"[train] {spec['name']} already complete", flush=True)
        return
    (exp / "models").mkdir(parents=True, exist_ok=True)
    (exp / "logs" / "training").mkdir(parents=True, exist_ok=True)
    jobs = []
    for seed in UW_SEEDS:
        for depth in UW_DEPTHS:
            for speed in UW_SPEEDS:
                name = Path(model_name(depth, speed, seed)).stem
                jobs.append(
                    {
                        "name": name,
                        "command": [
                            PYTHON,
                            str(spec["uw_script"]),
                            str(steps),
                            name,
                            f"{speed:g}",
                            "C",
                            f"{depth:g}",
                            f"{UW_DURATION_H:g}",
                            str(seed),
                            "0.25",
                            f"{UW_START_KM:g}",
                            str(UW_NENV),
                        ],
                        "env": training_env(exp),
                        "log": exp / "logs" / "training" / f"{name}.log",
                        "output": exp / "models" / f"{name}.zip",
                    }
                )
    assert len(jobs) == 140
    manifest = {
        "activation": spec["name"],
        "experiment_dir": str(exp),
        "models": 140,
        "n_env": UW_NENV,
        "total_steps": steps,
        "seed_list": list(UW_SEEDS),
        "depths_m": list(UW_DEPTHS),
        "speeds_ms": list(UW_SPEEDS),
        "duration_h": UW_DURATION_H,
        "start_radius_km": UW_START_KM,
        "reward_mode": "C",
        "max_concurrent_jobs": max_jobs,
        "training_script": str(spec["uw_script"]),
        "policy_class": spec["uw_policy_class"],
    }
    (exp / "training_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    pending = [job for job in jobs if not job["output"].is_file()]
    running: dict[str, tuple[dict[str, object], subprocess.Popen[bytes], float]] = {}
    failures: dict[str, int] = {}
    print(
        f"[train] {spec['name']} total=140 complete={140 - len(pending)} "
        f"max_jobs={max_jobs} n_env={UW_NENV}",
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
                    raise RuntimeError(f"underwater training failed: {name}")
        time.sleep(5.0)
    marker.write_text(
        json.dumps(
            {
                "status": "complete",
                "activation": spec["name"],
                "models": 140,
                "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def parse_ast(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def strip_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return list(body[1:])
    return list(body)


class NormalizePolicyClass(ast.NodeTransformer):
    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        self.generic_visit(node)
        node.name = "POLICY_CLASS"
        node.body = strip_docstring(node.body)
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "nn"
            and node.func.attr in ("Tanh", "ELU", "SiLU", "ReLU")
        ):
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id="ACTIVATION", ctx=ast.Load()),
                    args=[],
                    keywords=[],
                ),
                node,
            )
        return node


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


def class_map(tree: ast.Module) -> dict[str, ast.ClassDef]:
    return {
        node.name: node for node in tree.body if isinstance(node, ast.ClassDef)
    }


def function_map(tree: ast.Module) -> dict[str, ast.FunctionDef]:
    return {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }


def class_dump(node: ast.ClassDef) -> str:
    node = ast.ClassDef(
        name=node.name,
        bases=node.bases,
        keywords=node.keywords,
        body=strip_docstring(node.body),
        decorator_list=node.decorator_list,
        type_params=getattr(node, "type_params", []),
    )
    return ast.dump(node, include_attributes=False)


def function_dump(node: ast.FunctionDef) -> str:
    node = ast.FunctionDef(
        name=node.name,
        args=node.args,
        body=strip_docstring(node.body),
        decorator_list=node.decorator_list,
        returns=node.returns,
        type_comment=node.type_comment,
        type_params=getattr(node, "type_params", []),
    )
    return ast.dump(node, include_attributes=False)


def ppo_call(tree: ast.Module) -> ast.Call:
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "PPO"
        ):
            return node
    raise AssertionError("PPO call not found")


def audit_code(exp: Path, spec: dict[str, object]) -> None:
    exp.mkdir(parents=True, exist_ok=True)
    exp_policy = (
        Path(str(spec["uw_script"])).parent
        / f"{spec['uw_policy_module']}.py"
    )
    exp_train = Path(str(spec["uw_script"]))
    ref_policy = class_map(parse_ast(ELU_POLICY))["SharedPerAgentELUPolicy"]
    cur_policy = class_map(parse_ast(exp_policy))[str(spec["uw_policy_class"])]
    ref_norm = NormalizePolicyClass().visit(
        ast.parse(ast.unparse(ref_policy)).body[0]
    )
    cur_norm = NormalizePolicyClass().visit(
        ast.parse(ast.unparse(cur_policy)).body[0]
    )
    if ast.dump(ref_norm, include_attributes=False) != ast.dump(
        cur_norm, include_attributes=False
    ):
        raise AssertionError("underwater policy differs beyond activation")

    ref_train_tree = parse_ast(ELU_TRAIN)
    cur_train_tree = parse_ast(exp_train)
    ref_assign = top_assignments(ref_train_tree)
    cur_assign = top_assignments(cur_train_tree)
    for name in ("N_AUV", "FRAME_K", "OBS_DIM", "CROP_M"):
        if ast.dump(ref_assign[name], include_attributes=False) != ast.dump(
            cur_assign[name], include_attributes=False
        ):
            raise AssertionError(f"underwater constant differs: {name}")
    ref_classes = class_map(ref_train_tree)
    cur_classes = class_map(cur_train_tree)
    for name in ("FlatUnderwaterFleetEnv", "LogCallback"):
        if class_dump(ref_classes[name]) != class_dump(cur_classes[name]):
            raise AssertionError(f"underwater class differs: {name}")
    ref_funcs = function_map(ref_train_tree)
    cur_funcs = function_map(cur_train_tree)
    if function_dump(ref_funcs["make_env"]) != function_dump(
        cur_funcs["make_env"]
    ):
        raise AssertionError("underwater make_env differs")
    ref_ppo = ppo_call(ref_train_tree)
    cur_ppo = ppo_call(cur_train_tree)
    if ast.dump(ref_ppo.args[0], include_attributes=False) != (
        "Name(id='SharedPerAgentELUPolicy', ctx=Load())"
    ):
        raise AssertionError("ELU reference policy class changed")
    if ast.dump(cur_ppo.args[0], include_attributes=False) != (
        f"Name(id='{spec['uw_policy_class']}', ctx=Load())"
    ):
        raise AssertionError("wrong candidate policy class")
    if any(
        ast.dump(a, include_attributes=False)
        != ast.dump(b, include_attributes=False)
        for a, b in zip(ref_ppo.args[1:], cur_ppo.args[1:])
    ):
        raise AssertionError("PPO non-policy positional args differ")
    ref_kwargs = {
        kw.arg: ast.dump(kw.value, include_attributes=False)
        for kw in ref_ppo.keywords
        if kw.arg is not None
    }
    cur_kwargs = {
        kw.arg: ast.dump(kw.value, include_attributes=False)
        for kw in cur_ppo.keywords
        if kw.arg is not None
    }
    if ref_kwargs != cur_kwargs:
        raise AssertionError("PPO kwargs differ")

    report = {
        "status": "pass",
        "activation": spec["name"],
        "policy_structure_identical_except_activation": True,
        "unchanged_constants": ["N_AUV", "FRAME_K", "OBS_DIM", "CROP_M"],
        "unchanged_classes": ["FlatUnderwaterFleetEnv", "LogCallback"],
        "unchanged_ppo_kwargs": True,
    }
    (exp / "code_audit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


def audit_models(exp: Path, spec: dict[str, object]) -> None:
    training_dir = str(Path(str(spec["uw_script"])).parent)
    for path in (training_dir, str(ROOT)):
        if path not in sys.path:
            sys.path.insert(0, path)
    paths = expected_model_paths(exp)
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise AssertionError(f"missing {len(missing)} underwater models")
    verified = 0
    for path in paths:
        model = PPO.load(path, device="cpu")
        if type(model.policy).__name__ != spec["uw_policy_class"]:
            raise AssertionError(
                f"wrong policy class {type(model.policy).__name__}: {path}"
            )
        acts = [
            type(module).__name__
            for _, module in model.policy.named_modules()
            if type(module).__name__ in ("Tanh", "ELU", "SiLU", "ReLU")
        ]
        if len(acts) != 4 or not all(name == spec["nn_name"] for name in acts):
            raise AssertionError(f"wrong activations in {path}: {acts}")
        if sum(p.numel() for p in model.policy.parameters()) != 142597:
            raise AssertionError(f"parameter count mismatch: {path}")
        if int(model.num_timesteps) < int(model._total_timesteps):
            raise AssertionError(f"incomplete underwater model: {path}")
        log = exp / "logs" / "training" / f"{path.stem}.log"
        text = log.read_text(errors="ignore")
        if f"activation={spec['name']}" not in text or "NENV=4" not in text:
            raise AssertionError(f"missing NENV=4/activation evidence: {log}")
        verified += 1
    report = {
        "status": "pass",
        "activation": spec["name"],
        "models_verified": verified,
    }
    (exp / "model_audit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


def eval_env(
    exp: Path, spec: dict[str, object], depth: int, speed: float
) -> dict[str, str]:
    env = os.environ.copy()
    pythonpath = os.pathsep.join(
        [
            str(Path(str(spec["uw_script"])).parent),
            str(ROOT),
            env.get("PYTHONPATH", ""),
        ]
    ).rstrip(os.pathsep)
    env.update(
        {
            "DYNAMICS_MODE": "constrained",
            "DYN_SUB_ACC_MS2": "0.002",
            "DYN_SUB_DEC_MS2": "0.003",
            "DYN_SUB_YAW_DEG_S": "2.0",
            "DYN_SUB_MIN_TURN_RADIUS_M": "100",
            "SPLIT_JSON": str(ROOT / "data" / "typhoon_split_400.json"),
            "SEGMENTS_CSV": str(ROOT / "data" / "segments_primary_400.csv"),
            "UWFLOW_MODEL_DIR": str(exp / "models"),
            "UWFLOW_EVAL_DIR": str(exp / "results" / "evaluation"),
            "UWFLOW_EVAL_LOG_DIR": str(exp / "logs" / "evaluation"),
            "INCLUDE_IDLE_RANDOM": "0",
            "VMAX": f"{speed:g}",
            "REWARD": "C",
            "GRID_DEG": "0.25",
            "EVAL_TAG": f"_v{speed:g}_40",
            "OMP_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONPATH": pythonpath,
        }
    )
    return env


def condition_result_name(depth: int, speed: float) -> str:
    return f"eval_info_info_d{depth:g}_start200_20h_v{speed:g}_40.csv"


def result_complete(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        frame = pd.read_csv(path, usecols=["policy", "seed"])
    except Exception:
        return False
    return (
        len(frame) == 4000
        and frame["policy"].nunique() == 10
        and set(frame["seed"].unique()) == set(range(10))
    )


def evaluate_condition(
    exp: Path, spec: dict[str, object], depth: int, speed: float
) -> float:
    output = exp / "results" / "evaluation" / condition_result_name(depth, speed)
    if result_complete(output):
        return 0.0
    (exp / "results" / "evaluation").mkdir(parents=True, exist_ok=True)
    (exp / "logs" / "evaluation").mkdir(parents=True, exist_ok=True)
    log = exp / "logs" / "evaluation" / f"d{depth:g}_v{speed:g}_20h.log"
    models = [
        str(exp / "models" / model_name(depth, speed, seed))
        for seed in UW_SEEDS
    ]
    command = [
        PYTHON,
        str(ROOT / "code" / "underwater" / "eval_uwflow_info.py"),
        "10",
        f"{depth:g}",
        "200",
        "20",
        *models,
    ]
    started = time.time()
    with log.open("wb") as stream:
        rc = subprocess.call(
            command,
            cwd=ROOT,
            env=eval_env(exp, spec, depth, speed),
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    if rc != 0:
        raise RuntimeError(
            f"underwater eval failed depth={depth:g}, speed={speed:g}, log={log}"
        )
    if not result_complete(output):
        raise RuntimeError(f"incomplete underwater result: {output}")
    return (time.time() - started) / 60.0


def verify_evaluation(exp: Path) -> None:
    files = sorted(
        (exp / "results" / "evaluation").glob(
            "eval_info_info_d*_start200_20h_v*_40.csv"
        )
    )
    if len(files) != 14:
        raise AssertionError(f"expected 14 eval files, found {len(files)}")
    for path in files:
        with path.open("r", encoding="utf-8") as stream:
            header = stream.readline().rstrip("\n").split(",")
            rows = sum(1 for _ in stream)
        if rows != 4000:
            raise AssertionError(f"expected 4000 rows in {path.name}, found {rows}")
        required = {
            "mean_V",
            "cov_area_km2",
            "path_km",
            "current_weighted_coverage",
            "policy",
            "seed",
        }
        if not required.issubset(header):
            raise AssertionError(f"missing columns in {path.name}")


def evaluate(exp: Path, spec: dict[str, object]) -> None:
    marker = exp / "EVALUATION.done"
    if marker.is_file():
        verify_evaluation(exp)
        print(f"[eval] {spec['name']} already complete", flush=True)
        return
    if len(sys.path) == 0 or str(exp) not in sys.path:
        sys.path.insert(0, str(exp))
    todo = [
        (depth, speed)
        for depth in UW_DEPTHS
        for speed in UW_SPEEDS
        if not result_complete(
            exp / "results" / "evaluation" / condition_result_name(depth, speed)
        )
    ]
    print(
        f"[eval] {spec['name']} conditions=14 pending={len(todo)} workers=4",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {
            pool.submit(
                evaluate_condition, exp, spec, depth, speed
            ): (depth, speed)
            for depth, speed in todo
        }
        for future in as_completed(futures):
            depth, speed = futures[future]
            elapsed = future.result()
            print(
                f"[eval-done] {spec['name']} d={depth:g} v={speed:g} "
                f"{elapsed:.1f} min",
                flush=True,
            )
    verify_evaluation(exp)
    env = os.environ.copy()
    env.update(
        {
            "UWFLOW_EVAL_DIR": str(exp / "results" / "evaluation"),
            "UWFLOW_SUMMARY_DIR": str(exp / "results" / "summary"),
        }
    )
    subprocess.run(
        [
            PYTHON,
            str(Path(__file__).resolve().parent / "aggregate_underwater.py"),
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )
    marker.write_text(
        json.dumps(
            {
                "status": "complete",
                "activation": spec["name"],
                "conditions": 14,
                "models": 140,
                "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[eval] {spec['name']} 14-condition evaluation complete", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--activation", required=True, choices=("elu", "silu", "relu")
    )
    parser.add_argument("--steps", type=int, default=2_000_000)
    parser.add_argument("--max-jobs", type=int, default=UW_MAX_JOBS)
    args = parser.parse_args()
    spec = dict(get_spec(args.activation))
    spec["key"] = args.activation
    exp = Path(spec["uw_dir"])
    exp.mkdir(parents=True, exist_ok=True)
    lock = (exp / "pipeline.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"underwater {args.activation} pipeline already active")

    run_training(exp, spec, args.steps, args.max_jobs)
    audit_code(exp, spec)
    audit_models(exp, spec)
    evaluate(exp, spec)
    subprocess.run(
        [
            PYTHON,
            str(Path(__file__).resolve().parent / "compare_underwater.py"),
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
