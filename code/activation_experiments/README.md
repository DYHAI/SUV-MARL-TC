# Controlled activation-function experiments

This directory contains independent training, evaluation, aggregation, and
comparison code for controlled **ELU / SiLU / ReLU** versions of the surface
and underwater IPPO experiments.

The official Tanh code and results are not modified. Every activation has its
own training script, model directory, evaluation directory, and comparison
output under:

```text
runs/activation_experiments/
├── surface_elu/
├── surface_silu/
├── surface_relu/
├── underwater_elu/
├── underwater_silu/
└── underwater_relu/
```

`runs/` is intentionally ignored by Git; the public repository tracks source
code and the final paper-facing results, not model checkpoints or raw logs.

## Experiment matrix

Surface:

- 4/8/12/16 SUVs x 12/20 m/s x seeds 0..9 = 80 models per activation
- 2,000,000 steps per model, `NENV=2`, 2 concurrent training jobs
- Same 400-TC split, constrained dynamics, wind-only observation, ring
  formation, deployment disk, action filter `beta=0.8`, PPO settings, and
  evaluation protocol as the official Tanh surface matrix
- Evaluation: 40 held-out TCs / 262 segments x five radii x ten seeds

Underwater IPPO:

- 4 SUVs, depths 0/10/20/30/40/50/60 m, speeds 1.5/2.0 m/s, seeds 0..9
  = 140 models per activation
- 2,000,000 steps per model, `NENV=4`, 5 concurrent training jobs
- Reward `C`, 20 h episodes, `0-200 km` deployment disk, same constrained
  dynamics, PPO settings, and evaluation protocol as the official Tanh
  underwater matrix
- Evaluation: 14 depth-speed conditions, 40 held-out TCs x 10 deployment
  seeds = 400 episodes per model

No SAC or TD3 models are included in this activation study.

## Exact model change

Only the hidden activation in the policy and value MLPs is changed:

- Surface: SB3 `MlpPolicy` with `activation_fn=nn.ELU`, `nn.SiLU`, or
  `nn.ReLU`.
- Underwater: the shared per-SUV Actor/Critic class uses the selected
  activation in both hidden layers; layer widths, initialization,
  observation/action dimensions, and PPO settings are unchanged.

The two surface baseline models that were retained from earlier runs with
`n_env=3` (`surface_n8_v12_s0`, `surface_n8_v20_s0`) are the only known
historical `n_env` difference in the official Tanh matrix; all new activation
experiments use the documented uniform `NENV=2` surface protocol. All 140
official underwater models used `NENV=4`.

## PyTorch optional arguments

- `torch.nn.ReLU(inplace=False)`: optional `inplace` only (default `False`).
- `torch.nn.SiLU(inplace=False)`: optional `inplace` only (default `False`);
  SiLU is `x * sigmoid(x)`, with no learnable beta/alpha parameter in PyTorch.
- `torch.nn.ELU(alpha=1.0, inplace=False)`: optional `alpha` and `inplace`.

All activation experiments use the default `inplace=False`.

## Run

From the repository root:

```bash
# Optional fast policy serialization checks
python code/activation_experiments/smoke_test_activations.py

# Train, audit, evaluate, aggregate, and compare one activation
python code/activation_experiments/surface_runner.py --activation elu
python code/activation_experiments/underwater_runner.py --activation elu
python code/activation_experiments/surface_runner.py --activation silu
python code/activation_experiments/underwater_runner.py --activation silu
python code/activation_experiments/surface_runner.py --activation relu
python code/activation_experiments/underwater_runner.py --activation relu

# Combined Tanh / ELU / SiLU / ReLU report
python code/activation_experiments/combined_report.py
```

`run_future_activations.py` is a resumable orchestrator that waits for ELU
surface and underwater `PIPELINE.done` markers, then runs SiLU surface, SiLU
underwater, ReLU surface, and ReLU underwater in that order, followed by the
combined report.

## Main files

- `surface_{elu,silu,relu}/train_surface_*.py`: controlled surface training.
- `underwater_{elu,silu,relu}/train_uwflow_sb3_*.py`: controlled underwater
  training.
- `underwater_{elu,silu,relu}/shared_per_agent_*.py`: shared per-SUV
  Actor/Critic policies.
- `eval_surface_main_batch.py`: surface batch evaluator with model-name
  aliasing for the official evaluator.
- `aggregate_surface.py`, `aggregate_underwater.py`: episode-median
  aggregation matching the official protocol.
- `compare_surface.py`, `compare_underwater.py`: comparisons against the
  official Tanh results in `results/primary/`.
- `combined_report.py`: final four-activation summary.
- `run_future_activations.py`: ordered future-task orchestrator.
