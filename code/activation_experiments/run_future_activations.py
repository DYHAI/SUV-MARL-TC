#!/usr/bin/env python3
"""After ELU surface+underwater finish, run SiLU then ReLU experiments."""

from __future__ import annotations

import fcntl
import json
import subprocess
import time
from pathlib import Path

from common import PYTHON, ROOT, RUNS


HERE = Path(__file__).resolve().parent
SURFACE_ELU_DONE = RUNS / "surface_elu" / "PIPELINE.done"
UNDERWATER_ELU_DONE = RUNS / "underwater_elu" / "PIPELINE.done"
DONE_MARKER = RUNS / "FUTURE_PIPELINE.done"


def run(command: list[str]) -> None:
    print(
        f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] RUN {' '.join(command)}",
        flush=True,
    )
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "logs").mkdir(parents=True, exist_ok=True)
    lock = (RUNS / "future_pipeline.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another future activation pipeline is active; exiting", flush=True)
        return
    if DONE_MARKER.is_file():
        print("future activation pipeline already complete", flush=True)
        return

    print(
        f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
        "waiting for surface ELU and underwater ELU PIPELINE.done",
        flush=True,
    )
    last = 0.0
    while not (SURFACE_ELU_DONE.is_file() and UNDERWATER_ELU_DONE.is_file()):
        now = time.time()
        if now - last >= 1800:
            print(
                f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                f"surface_elu_done={SURFACE_ELU_DONE.is_file()} "
                f"underwater_elu_done={UNDERWATER_ELU_DONE.is_file()}",
                flush=True,
            )
            last = now
        time.sleep(60)

    print(
        f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
        "ELU complete; starting SiLU surface -> SiLU underwater "
        "-> ReLU surface -> ReLU underwater",
        flush=True,
    )
    sequence = [
        ("surface", "silu"),
        ("underwater", "silu"),
        ("surface", "relu"),
        ("underwater", "relu"),
    ]
    for mode, activation in sequence:
        script = HERE / (
            "surface_runner.py" if mode == "surface" else "underwater_runner.py"
        )
        run(
            [
                PYTHON,
                str(script),
                "--activation",
                activation,
            ]
        )
    run([PYTHON, str(HERE / "combined_report.py")])

    DONE_MARKER.write_text(
        json.dumps(
            {
                "status": "complete",
                "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "sequence": [
                    "SiLU surface",
                    "SiLU underwater",
                    "ReLU surface",
                    "ReLU underwater",
                ],
                "combined_report": str(
                    RUNS / "combined_results" / "combined_report.md"
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
        "future activation pipelines complete",
        flush=True,
    )


if __name__ == "__main__":
    main()
