#!/usr/bin/env python3
"""Fast policy save/load checks for SiLU and ReLU surface/underwater models."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs" / "activation_experiments" / "smoke_models"
sys.path.insert(0, str(ROOT / "code" / "activation_experiments" / "underwater_silu"))
sys.path.insert(0, str(ROOT / "code" / "activation_experiments" / "underwater_relu"))

from shared_per_agent_silu import SharedPerAgentSiLUPolicy  # noqa: E402
from shared_per_agent_relu import SharedPerAgentReLUPolicy  # noqa: E402


class DummyEnv(gym.Env):
    def __init__(self, obs_dim, act_dim):
        self.observation_space = spaces.Box(
            -1.0, 1.0, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            -1.0, 1.0, shape=(act_dim,), dtype=np.float32
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(self, action):
        return (
            np.zeros(self.observation_space.shape, dtype=np.float32),
            0.0,
            False,
            False,
            {},
        )


def inspect_loaded(path: Path, extra_pythonpath: Path | None = None) -> dict[str, object]:
    code = r"""
import json, numpy as np
from stable_baselines3 import PPO
path = __PATH__
model = PPO.load(path, device="cpu")
obs = np.zeros(model.observation_space.shape, dtype=np.float32)
actions, _ = model.predict(obs, deterministic=True)
acts = [
    (name, type(module).__name__)
    for name, module in model.policy.named_modules()
    if type(module).__name__ in ("Tanh", "ELU", "SiLU", "ReLU")
]
print(json.dumps({
    "policy_class": type(model.policy).__name__,
    "observation_space": list(model.observation_space.shape),
    "action_space": list(model.action_space.shape),
    "actions_shape": list(np.asarray(actions).shape),
    "parameter_count": sum(p.numel() for p in model.policy.parameters()),
    "activations": acts,
}))
""".replace("__PATH__", repr(str(path)))
    env = os.environ.copy()
    paths = [str(ROOT), env.get("PYTHONPATH", "")]
    if extra_pythonpath is not None:
        paths.insert(0, str(extra_pythonpath))
    env["PYTHONPATH"] = os.pathsep.join(paths).rstrip(os.pathsep)
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(completed.stdout.strip().splitlines()[-1])


def make_and_save(name: str, policy, obs_dim: int, act_dim: int, policy_kwargs: dict) -> Path:
    path = OUT / f"{name}.zip"
    env = DummyVecEnv([lambda: DummyEnv(obs_dim, act_dim)])
    model = PPO(
        policy,
        env,
        policy_kwargs=policy_kwargs,
        n_steps=16,
        batch_size=16,
        n_epochs=1,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        clip_range_vf=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        seed=0,
        device="cpu",
        verbose=0,
    )
    model.learn(total_timesteps=16)
    model.save(str(path))
    return path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    for key, act_cls, uw_policy, expected_class in (
        ("silu", nn.SiLU, SharedPerAgentSiLUPolicy, "SharedPerAgentSiLUPolicy"),
        ("relu", nn.ReLU, SharedPerAgentReLUPolicy, "SharedPerAgentReLUPolicy"),
    ):
        surface_path = make_and_save(
            f"surface_{key}",
            "MlpPolicy",
            16,
            2,
            dict(net_arch=[256, 256], activation_fn=act_cls),
        )
        surface = inspect_loaded(surface_path)
        if not all(name == act_cls.__name__ for _, name in surface["activations"]):
            raise AssertionError(surface)
        if surface["parameter_count"] != 141061:
            raise AssertionError(surface)

        uw_dir = ROOT / "code" / "activation_experiments" / f"underwater_{key}"
        uw_path = make_and_save(
            f"underwater_{key}",
            uw_policy,
            76,
            8,
            dict(n_auv=4, obs_dim=19, act_dim=2, hidden=256),
        )
        underwater = inspect_loaded(uw_path, extra_pythonpath=uw_dir)
        if underwater["policy_class"] != expected_class:
            raise AssertionError(underwater)
        if not all(
            name == act_cls.__name__ for _, name in underwater["activations"]
        ):
            raise AssertionError(underwater)
        if underwater["parameter_count"] != 142597:
            raise AssertionError(underwater)
        report[key] = {
            "surface": surface,
            "underwater": underwater,
        }
    (ROOT / "runs" / "activation_experiments" / "smoke_activation_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
