#!/usr/bin/env python3
"""Preflight the published ScienceWorld and ALFWorld experiment setup."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


EXPECTED = {
    "scienceworld": {"benchmark": "ScienceWorld", "actions": 41},
    "alfworld": {"benchmark": "ALFWorldRefined", "actions": 66},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", required=True)
    parser.add_argument("--dmpo-root", required=True)
    parser.add_argument("--smoke-simulators", action="store_true")
    return parser.parse_args()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def check_checkpoint(root: Path, benchmark: str) -> None:
    path = root / "tbrm" / benchmark
    required = (
        "backbone/adapter_config.json",
        "backbone/adapter_model.safetensors",
        "tokenizer/tokenizer.json",
        "tbrm_heads.pt",
        "metadata.json",
        "training_config.json",
        "eval_summary.json",
    )
    for relative in required:
        require((path / relative).is_file(), f"missing checkpoint file: {path / relative}")
    metadata = json.loads((path / "metadata.json").read_text())
    expected = EXPECTED[benchmark]
    require(metadata["benchmark"] == expected["benchmark"], f"unexpected benchmark metadata: {metadata}")
    require(metadata["num_actions"] == expected["actions"], f"unexpected action head: {metadata}")
    adapter = json.loads((path / "backbone" / "adapter_config.json").read_text())
    require(
        adapter.get("base_model_name_or_path") == "Skywork/Skywork-Reward-V2-Llama-3.1-8B",
        f"unexpected critic base model: {adapter.get('base_model_name_or_path')}",
    )


def check_generator_adapter(root: Path, benchmark: str) -> None:
    path = root / "dmpo-qwen35" / benchmark
    required = (
        "adapter_config.json",
        "adapter_model.safetensors",
        "tokenizer.json",
        "eval_summary.json",
    )
    for filename in required:
        require((path / filename).is_file(), f"missing generator adapter file: {path / filename}")
    adapter = json.loads((path / "adapter_config.json").read_text())
    require(
        adapter.get("base_model_name_or_path") == "Qwen/Qwen3.5-4B",
        f"unexpected generator base model: {adapter.get('base_model_name_or_path')}",
    )


def smoke_simulator(dmpo_root: Path, benchmark: str) -> None:
    from tbrm_alignment.eval_dmpo_benchmark import load_dmpo_task_setup

    tasks, total, env_config = load_dmpo_task_setup(dmpo_root, benchmark, "test")
    require(total > 0, f"{benchmark} returned no test tasks")
    task = next(tasks)
    wrapper_config = dict(env_config)
    env_class = wrapper_config.pop("_env_class")
    wrapper = env_class(task=task, **wrapper_config)
    observation, state = wrapper.reset()
    require(observation and not state.finished, f"{benchmark} reset failed")
    command = "look around" if benchmark == "scienceworld" else "look"
    _, stepped = wrapper.step(f"Thought: preflight\nAction: {command}")
    require(stepped.steps == 1, f"{benchmark} step did not advance")

    raw_env = env_config.get("env") if benchmark == "scienceworld" else getattr(task, "env", None)
    for method in ("shutdown", "close"):
        callback = getattr(raw_env, method, None)
        if callable(callback):
            try:
                callback()
            except Exception:
                pass
            break
    print(f"simulator.{benchmark}=ok tasks={total} task_id={task.task_id}")


def main() -> None:
    args = parse_args()
    artifact_root = Path(args.artifact_root).expanduser().resolve()
    dmpo_root = Path(args.dmpo_root).expanduser().resolve()
    sys.path.insert(0, str(dmpo_root))
    sys.path.insert(0, str(dmpo_root / "envs/webshop/src"))

    import alfworld
    import scienceworld
    import torch
    import transformers
    from tbrm_alignment.action_schema import benchmark_valid_actions

    require(torch.cuda.is_available(), "CUDA-enabled PyTorch is required for the published checkpoints")
    java = subprocess.run(
        ["java", "-version"], capture_output=True, text=True, check=False,
    )
    require(java.returncode == 0, "Java is required by ScienceWorld")
    require((dmpo_root / "envs/scienceworld/scienceworld.jar").is_file(), "ScienceWorld JAR is missing")
    alf_data = dmpo_root / "eval_agent/data/alfworld/json_2.1.1"
    require(alf_data.is_dir(), f"ALFWorld game data is missing: {alf_data}")
    require((dmpo_root / "eval_agent/data/alfworld/base_config.yaml").is_file(), "ALFWorld config is missing")

    for benchmark in EXPECTED:
        check_checkpoint(artifact_root, benchmark)
        check_generator_adapter(artifact_root, benchmark)
    require(len(benchmark_valid_actions("ScienceWorld")) == 22, "ScienceWorld action schema mismatch")
    require(len(benchmark_valid_actions("ALFWorldRefined")) == 16, "ALFWorld refined schema mismatch")

    print(f"python={sys.version.split()[0]}")
    print(f"torch={torch.__version__} cuda={torch.version.cuda} gpus={torch.cuda.device_count()}")
    print(f"transformers={transformers.__version__}")
    print(f"scienceworld={getattr(scienceworld, '__version__', 'installed')}")
    print(f"alfworld={getattr(alfworld, '__version__', 'installed')}")
    print(f"artifacts={artifact_root}")
    print(f"alfworld_data={alf_data}")

    if args.smoke_simulators:
        previous = Path.cwd()
        try:
            os.chdir(dmpo_root)
            smoke_simulator(dmpo_root, "scienceworld")
            smoke_simulator(dmpo_root, "alfworld")
        finally:
            os.chdir(previous)
    print("preflight=ok")


if __name__ == "__main__":
    main()
