# Stochastic TBRM on DMPO Benchmarks

This repository is set up to train and evaluate a stochastic TBRM macro-action
critic on the three benchmarks used in the DMPO paper:

- WebShop
- ScienceWorld
- ALFWorld

The intended DMPO experiment uses:

- Q/xi backbone: `Skywork/Skywork-Reward-V2-Llama-3.1-8B`
- Macro policy: `softmax(Q(h, a))` over benchmark-specific macro actions
- Micro policy for online evaluation/smoke rollout: `Qwen/Qwen3.5-4B`

The stochastic TBRM model is not the micro-action language agent. It learns
`Q` and `xi` over a finite macro-action space. Offline training uses DMPO SFT
expert trajectories. Online evaluation lets the critic choose a macro action
and lets Qwen3.5-4B generate the concrete ReAct `Thought:` and `Action:` text.

## Final matched held-out results

The locked seed-42 test evaluations completed on all 211 ScienceWorld tasks
and all 134 ALFWorld tasks. The paired validator confirmed identical ordered
task IDs, base-model revision, greedy decoding, batching, command budgets, and
public action interfaces; TBRM used the base Qwen generator and DMPO used its
benchmark-specific LoRA adapter.

| Benchmark | Episodes | DMPO reward | TBRM reward | DMPO success | TBRM success | Paired success delta (95% bootstrap CI) |
|---|---:|---:|---:|---:|---:|---:|
| ScienceWorld | 211 | 0.371 | 0.333 | 59.24% | **72.99%** | **+13.74 pp** (+6.64, +21.33) |
| ALFWorld | 134 | 0.828 | **1.000** | 82.84% | **100.00%** | **+17.16 pp** (+11.19, +23.88) |

ScienceWorld's success improvement is statistically separated from zero, but
its shaped-reward difference is -0.0381 with a 95% CI that crosses zero. The
claim is therefore a held-out success-rate win, not a ScienceWorld shaped-
reward win. ALFWorld improves both reward and success with zero paired losses.
Exact paths, hashes, contracts, checkpoint-selection rules, and paired counts
are recorded in [`docs/final_heldout_results.md`](docs/final_heldout_results.md).

## Reproduce the published ScienceWorld and ALFWorld evaluations

The setup script creates `.venv-experiments`, installs the pinned runtime,
downloads the published TBRM and DMPO-Qwen3.5 checkpoints at revision
`be3161dd9c247d604cd494f37f59c728ac6591dc`, caches the exact Skywork and Qwen
base-model revisions, checks out the pinned DMPO simulator code, installs the
ALFWorld games, and smoke-tests both simulators:

```bash
cd /path/to/stochastic_TBRM
./scripts/setup_agent_benchmarks.sh
```

The full base-model cache is about 25 GB. Set `TBRM_DOWNLOAD_BASE_MODELS=0` to
defer it. Rerunning the script is safe and reuses downloaded files. The
preflight can also be repeated independently:

```bash
.venv-experiments/bin/python scripts/check_agent_benchmarks.py \
  --artifact-root artifacts/stochastic-tbrm-agent-benchmarks \
  --dmpo-root benchmark_deps/DMPO \
  --smoke-simulators
```

Evaluation uses an OpenAI-compatible local Qwen endpoint. For TBRM, serve the
unmodified Qwen base model in one terminal and run the Skywork critic in a
second terminal (put them on separate GPUs):

```bash
CUDA_VISIBLE_DEVICES=1 ./scripts/serve_agent_generator.sh scienceworld base

# In another terminal. EPISODES defaults to 211 for ScienceWorld.
CUDA_VISIBLE_DEVICES=0 ./scripts/run_agent_benchmark.sh scienceworld tbrm
```

ALFWorld uses the same base generator, so the server may stay running:

```bash
# EPISODES defaults to all 134 out-of-distribution test games.
CUDA_VISIBLE_DEVICES=0 ./scripts/run_agent_benchmark.sh alfworld tbrm
```

For the published DMPO-Qwen3.5 baseline, restart the generator with the
benchmark-specific adapter, then select the `dmpo` evaluator:

```bash
CUDA_VISIBLE_DEVICES=1 ./scripts/serve_agent_generator.sh scienceworld dmpo
CUDA_VISIBLE_DEVICES=0 ./scripts/run_agent_benchmark.sh scienceworld dmpo

# Restart the server with the ALFWorld adapter before this run.
CUDA_VISIBLE_DEVICES=1 ./scripts/serve_agent_generator.sh alfworld dmpo
CUDA_VISIBLE_DEVICES=0 ./scripts/run_agent_benchmark.sh alfworld dmpo
```

Use `EPISODES=1` for an end-to-end smoke run. Outputs are written beneath
`evals/agent_benchmarks/`; `SPLIT`, `OUTPUT_DIR`, `HOST`, `PORT`, and
`GENERATOR_API_BASE_URL` are overridable environment variables.
For concurrent train-split rollout shards, set `GENERATOR_MAX_BATCH_SIZE` to
the number of clients and use a small `GENERATOR_BATCH_WAIT_MS` queueing window
(for example, `4` and `10`). Deterministic evaluation remains equivalent;
sampling requests deliberately bypass batching.

## Current DMPO Status

DMPO replay preparation and smoke training/eval have been run locally.

Prepared replay files:

| Benchmark | Prepared File | Trajectories | Transitions |
|---|---|---:|---:|
| WebShop | `data/dmpo/webshop_sft_stochastic_tbrm.jsonl` | 1824 | 7103 |
| ScienceWorld | `data/dmpo/scienceworld_sft_stochastic_tbrm.jsonl` | 1483 | 19880 |
| ALFWorld | `data/dmpo/alfworld_sft_stochastic_tbrm.jsonl` | 3119 | 30657 |

Smoke runs were written under `/tmp/tbrm_dmpo_smoke/{webshop,scienceworld,alfworld}`
and each produced `metrics.jsonl`, `final_checkpoint`, and
`offline_eval/summary.json`.

No full 760-iteration DMPO production checkpoint was found under either:

```text
/home/ehwkang/TBRM/runs
/mnt/sdb1/ehwkang/TBRM/runs
```

The instructions below are the fresh-clone path for running the DMPO workflow.

## Fresh Clone Setup

Use Linux with a CUDA GPU for the full Skywork runs. The local environment used
Python `3.12.8`, PyTorch `2.9.0+cu128`, Transformers `5.15.0`, PEFT `0.19.1`,
Accelerate `1.13.0`, and an NVIDIA RTX A6000.

```bash
cd /path/to/TBRM
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Install the CUDA build matching the local machine used for these experiments.
python -m pip install --index-url https://download.pytorch.org/whl/cu128 "torch==2.9.0+cu128"

python -m pip install -r requirements.txt
python -m pip install -e .
```

Log in to Hugging Face if the Skywork or Qwen model downloads require access:

```bash
huggingface-cli login
```

Set portable runtime paths:

```bash
export TBRM_ROOT="$(pwd)"
export PYTHONPATH="$TBRM_ROOT/src"
export HF_HOME="${HF_HOME:-$TBRM_ROOT/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HUB_CACHE}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
```

## DMPO Data

Offline training needs the DMPO expert trajectory files:

```text
benchmark_deps/DMPO/data/webshop_sft.json
benchmark_deps/DMPO/data/sciworld_sft.json
benchmark_deps/DMPO/data/alfworld_sft.json
```

If `benchmark_deps/DMPO` is not present after cloning this repo, fetch it:

```bash
mkdir -p "$TBRM_ROOT/benchmark_deps"
git clone https://github.com/swt-user/DMPO "$TBRM_ROOT/benchmark_deps/DMPO"
```

If the three `data/*_sft.json` files are missing, download the DMPO ETO data
archive from the DMPO setup script:

```bash
cd "$TBRM_ROOT/benchmark_deps/DMPO"
python -m pip install gdown
gdown "https://drive.google.com/uc?id=1YbhbL8RhQGDWFv5y6k1qgwRqSyFFsao8"
unzip ETO_data.zip

test -f data/webshop_sft.json
test -f data/sciworld_sft.json
test -f data/alfworld_sft.json
```

Do not run `benchmark_deps/DMPO/setup.sh` inside the TBRM training environment
unless you intentionally want all simulator dependencies. That script pins older
packages such as `torch==2.1.0`. Offline Q/xi training only needs the three SFT
JSON files above.

## Create Portable DMPO Configs

The checked-in production YAMLs record the original local paths under
`/home/ehwkang` and `/mnt/sdb1`. Make clone-local copies before running:

```bash
mkdir -p "$TBRM_ROOT/configs/dmpo/local" "$TBRM_ROOT/data/dmpo" "$TBRM_ROOT/runs"

python - <<'PY'
import os
from pathlib import Path
import yaml

root = Path(os.environ["TBRM_ROOT"])

specs = {
    "webshop": {
        "source": "skywork_reward_v2_llama3_1_8b_stochastic_tbrm_webshop.yaml",
        "data_file": "benchmark_deps/DMPO/data/webshop_sft.json",
        "prepared_file": "data/dmpo/webshop_sft_stochastic_tbrm.jsonl",
    },
    "scienceworld": {
        "source": "skywork_reward_v2_llama3_1_8b_stochastic_tbrm_scienceworld.yaml",
        "data_file": "benchmark_deps/DMPO/data/sciworld_sft.json",
        "prepared_file": "data/dmpo/scienceworld_sft_stochastic_tbrm.jsonl",
    },
    "alfworld": {
        "source": "skywork_reward_v2_llama3_1_8b_stochastic_tbrm_alfworld.yaml",
        "data_file": "benchmark_deps/DMPO/data/alfworld_sft.json",
        "prepared_file": "data/dmpo/alfworld_sft_stochastic_tbrm.jsonl",
    },
}

for benchmark, spec in specs.items():
    src = root / "configs" / "dmpo" / spec["source"]
    config = yaml.safe_load(src.read_text())
    config["dataset"]["data_file"] = str(root / spec["data_file"])
    config["dataset"]["prepared_file"] = str(root / spec["prepared_file"])
    config["output"]["dir"] = str(
        root / "runs" / f"skywork_reward_v2_llama3_1_8b_stochastic_tbrm_dmpo_{benchmark}"
    )

    dst = root / "configs" / "dmpo" / "local" / f"{benchmark}.yaml"
    dst.write_text(yaml.safe_dump(config, sort_keys=False))
    print(dst)
PY
```

The rest of this README assumes:

```bash
export WEBSHOP_CONFIG="$TBRM_ROOT/configs/dmpo/local/webshop.yaml"
export SCIENCEWORLD_CONFIG="$TBRM_ROOT/configs/dmpo/local/scienceworld.yaml"
export ALFWORLD_CONFIG="$TBRM_ROOT/configs/dmpo/local/alfworld.yaml"
```

## Smoke Test

Run a tiny CPU-friendly smoke test before launching full Skywork training:

```bash
python - <<'PY'
import os
from pathlib import Path
import yaml

root = Path(os.environ["TBRM_ROOT"])
for benchmark in ("webshop", "scienceworld", "alfworld"):
    src = root / "configs" / "dmpo" / "local" / f"{benchmark}.yaml"
    config = yaml.safe_load(src.read_text())
    config["model"] = {
        "name": "sshleifer/tiny-gpt2",
        "trust_remote_code": False,
        "torch_dtype": "float32",
        "gradient_checkpointing": False,
        "use_lora": False,
    }
    config["dataset"]["max_trajectories"] = 2
    config["dataset"]["prepared_file"] = str(root / "data" / "dmpo" / f"smoke_{benchmark}.jsonl")
    config["training"].update({
        "seed": 7,
        "outer_iterations": 1,
        "aux_updates_per_step": 1,
        "transition_batch_size": 1,
        "replay_buffer_size": 8,
        "max_state_length": 256,
    })
    config["output"] = {
        "dir": f"/tmp/tbrm_dmpo_smoke/{benchmark}",
        "checkpoint_every": 1,
        "log_every": 1,
    }
    dst = root / "configs" / "dmpo" / "local" / f"smoke_{benchmark}.yaml"
    dst.write_text(yaml.safe_dump(config, sort_keys=False))
    print(dst)
PY

for benchmark in webshop scienceworld alfworld; do
  config="$TBRM_ROOT/configs/dmpo/local/smoke_${benchmark}.yaml"
  run_dir="/tmp/tbrm_dmpo_smoke/${benchmark}"
  rm -rf "$run_dir"

  python -m tbrm_alignment.prepare_dmpo_offline_tbrm --config "$config"
  python -m tbrm_alignment.train_offline_stochastic_tbrm \
    --config "$config" \
    --output-dir "$run_dir" \
    --force-rebuild-dataset

  python -m tbrm_alignment.eval_offline_stochastic_tbrm \
    --config "$config" \
    --checkpoint-dir "$run_dir/final_checkpoint" \
    --output-dir "$run_dir/offline_eval" \
    --max-trajectories 0
done
```

Expected smoke sizes:

| Benchmark | Smoke Trajectories | Smoke Transitions |
|---|---:|---:|
| WebShop | 2 | 8 |
| ScienceWorld | 2 | 39 |
| ALFWorld | 2 | 50 |

## Prepare Full Replay Data

```bash
python -m tbrm_alignment.prepare_dmpo_offline_tbrm --config "$WEBSHOP_CONFIG"
python -m tbrm_alignment.prepare_dmpo_offline_tbrm --config "$SCIENCEWORLD_CONFIG"
python -m tbrm_alignment.prepare_dmpo_offline_tbrm --config "$ALFWORLD_CONFIG"
```

Each command writes a `.summary.json` next to the prepared JSONL.

## Train Q/xi

Train one benchmark at a time unless multiple GPUs are available. The Skywork
reward model uses most of a 48GB RTX A6000 with the current LoRA setup.

```bash
run_dmpo_train() {
  benchmark="$1"
  config="$TBRM_ROOT/configs/dmpo/local/${benchmark}.yaml"
  run_dir="$TBRM_ROOT/runs/skywork_reward_v2_llama3_1_8b_stochastic_tbrm_dmpo_${benchmark}"

  mkdir -p "$run_dir"
  python -m tbrm_alignment.prepare_dmpo_offline_tbrm --config "$config"
  python -m tbrm_alignment.train_offline_stochastic_tbrm \
    --config "$config" \
    --output-dir "$run_dir" >"$run_dir/train.log" 2>&1
}

run_dmpo_train webshop
run_dmpo_train scienceworld
run_dmpo_train alfworld
```

Default production settings:

- `gamma: 0.8`
- `outer_iterations: 760`
- `trajectory_batch_size: 1`
- `transition_batch_size: 4`
- `aux_updates_per_step: 4`
- `q_optimizer: adafactor`
- `xi_optimizer: adamw`
- `max_state_length: 2048`
- LoRA rank `16` on `q_proj`, `k_proj`, `v_proj`, `o_proj`

Each run writes:

```text
<run_dir>/train.log
<run_dir>/metrics.jsonl
<run_dir>/dataset_summary.json
<run_dir>/resolved_config.json
<run_dir>/checkpoints/iter_0020 ... iter_0760
<run_dir>/final_checkpoint
```

Monitor progress:

```bash
tail -f "$TBRM_ROOT/runs/skywork_reward_v2_llama3_1_8b_stochastic_tbrm_dmpo_webshop/train.log"
tail -n 5 "$TBRM_ROOT/runs/skywork_reward_v2_llama3_1_8b_stochastic_tbrm_dmpo_webshop/metrics.jsonl"
```

## Offline Checkpoint Evaluation

This reloads a checkpoint and checks trajectory-label predictions on the
prepared replay data. It is not the final online DMPO simulator score.

```bash
eval_dmpo_offline() {
  benchmark="$1"
  config="$TBRM_ROOT/configs/dmpo/local/${benchmark}.yaml"
  run_dir="$TBRM_ROOT/runs/skywork_reward_v2_llama3_1_8b_stochastic_tbrm_dmpo_${benchmark}"

  python -m tbrm_alignment.eval_offline_stochastic_tbrm \
    --config "$config" \
    --checkpoint-dir "$run_dir/final_checkpoint" \
    --output-dir "$run_dir/final_checkpoint/offline_eval" \
    --max-trajectories 200 \
    --selection random
}

eval_dmpo_offline webshop
eval_dmpo_offline scienceworld
eval_dmpo_offline alfworld
```

The summary is written to:

```text
<run_dir>/final_checkpoint/offline_eval/summary.json
```

## Standalone Macro-To-Qwen3.5 Smoke

This validates the core stochastic-TBRM control flow without the DMPO simulator:

1. load a trained stochastic-TBRM checkpoint;
2. compute `Q(h, a)` over the valid macro-action set;
3. select the macro action using `softmax(Q / temperature)` or argmax;
4. send the state plus selected macro-action rule to a Qwen3.5 micro policy.

The recommended serving boundary is an OpenAI-compatible Qwen3.5 endpoint. This
keeps the TBRM training environment stable, while the Qwen3.5 serving
environment can use the newer model/runtime stack it needs.

Serve Qwen3.5 from a separate environment with a Qwen3.5-compatible vLLM build:

```bash
# Example serving environment. Keep this separate from the TBRM training venv.
uv venv .venv-qwen35-serving
source .venv-qwen35-serving/bin/activate
uv pip install vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly

GENERATOR_MODEL="Qwen/Qwen3.5-4B" \
MAX_MODEL_LEN=32768 \
scripts/serve_qwen35_vllm.sh
```

Then run macro selection plus micro generation from the TBRM environment:

```bash
export OPENAI_BASE_URL="http://localhost:8000/v1"
export OPENAI_API_KEY="EMPTY"

PYTHONPATH="$TBRM_ROOT/src" \
HF_HOME="$TBRM_ROOT/.cache/huggingface" \
HF_HUB_CACHE="$TBRM_ROOT/.cache/huggingface/hub" \
.venv/bin/python -m tbrm_alignment.macro_qwen_rollout \
  --config "$TBRM_ROOT/configs/dmpo/local/quick_skywork_webshop.yaml" \
  --checkpoint-dir "$TBRM_ROOT/runs/quick_skywork_reward_v2_llama3_1_8b_stochastic_tbrm_dmpo_webshop/final_checkpoint" \
  --output-file "$TBRM_ROOT/runs/quick_skywork_reward_v2_llama3_1_8b_stochastic_tbrm_dmpo_webshop/macro_qwen35.jsonl" \
  --max-examples 5 \
  --selection head
```

Use `--dry-run` to verify checkpoint loading, macro-action probabilities, and
prompt construction without calling a Qwen server.

## Online DMPO Benchmark Evaluation

Online evaluation requires the full DMPO simulator assets, not just the SFT JSON
files:

- WebShop package, product data, and search index
- ScienceWorld package and Java/OpenJDK runtime
- ALFWorld package and downloaded ALFWorld data

The upstream simulator references are:

- WebShop: <https://github.com/princeton-nlp/WebShop>
- ScienceWorld: <https://github.com/allenai/ScienceWorld>
- ALFWorld: <https://github.com/alfworld/alfworld>

The DMPO `setup.sh` installs these assets, but it also installs old training
dependencies such as `torch==2.1.0`. Prefer a separate simulator environment,
or run only the environment/data sections you need. If you use one environment
for both training and online evaluation, install the simulator dependencies
after the offline training dependencies and re-check that your PyTorch/CUDA
build is still the one you expect.

### WebShop Simulator

The upstream WebShop setup expects Python `3.8.13`, Java, and its `setup.sh`
data/index build. For this DMPO evaluator, install the WebShop package from the
DMPO checkout and put the product/search files under
`benchmark_deps/DMPO/envs/webshop`:

```bash
cd "$TBRM_ROOT/benchmark_deps/DMPO/envs/webshop"
python -m pip install -e .
python -m spacy download en_core_web_lg

python -m pip install gdown
gdown "https://drive.google.com/uc?id=1G_0ccLWn5kZE5rpeyAdh_YuoNzvBUjT9" -O data.zip
gdown "https://drive.google.com/uc?id=11zOUDkJSgGhYin9NxQtG8PVpDsika86y" -O indexes.zip

unzip data.zip
mkdir -p search_index
unzip indexes.zip -d search_index/
```

Checks:

```bash
test -d "$TBRM_ROOT/benchmark_deps/DMPO/envs/webshop/search_index"
PYTHONPATH="$TBRM_ROOT/benchmark_deps/DMPO/envs/webshop/src:$PYTHONPATH" \
  python - <<'PY'
from webshop.web_agent_site.envs import WebAgentTextEnv
print(WebAgentTextEnv)
PY
```

### ScienceWorld Simulator

ScienceWorld requires Java `1.8+` and Python `3.8+`. The DMPO evaluator uses
the JAR at `benchmark_deps/DMPO/envs/scienceworld/scienceworld.jar`.

```bash
# Ubuntu example. Use your system package manager if not on Ubuntu.
sudo apt-get update
sudo apt-get install -y openjdk-21-jdk

python -m pip install "scienceworld==1.1.3"
test -f "$TBRM_ROOT/benchmark_deps/DMPO/envs/scienceworld/scienceworld.jar"

python - <<'PY'
from scienceworld import ScienceWorldEnv
print(ScienceWorldEnv)
PY
```

If the JAR is missing, restore it from the DMPO checkout or build/install
ScienceWorld from the upstream repository.

### ALFWorld Simulator

The upstream ALFWorld quickstart uses Python `3.9+`, `pip install
alfworld[full]`, and `alfworld-download`. DMPO also expects its ALFWorld eval
data under `benchmark_deps/DMPO/eval_agent/data/alfworld`.

```bash
python -m pip install "alfworld[full]"
alfworld-download

cd "$TBRM_ROOT/benchmark_deps/DMPO/eval_agent/data/alfworld"
python -m pip install gdown
gdown "https://drive.google.com/uc?id=1y7Vqeo0_xm9d3I07vZaP6qbPFtyuJ6kI" -O alfworld_data.zip
unzip alfworld_data.zip
```

Checks:

```bash
test -f "$TBRM_ROOT/benchmark_deps/DMPO/eval_agent/data/alfworld/base_config.yaml"
test -d "$TBRM_ROOT/benchmark_deps/DMPO/eval_agent/data/alfworld/json_2.1.1"

python - <<'PY'
import alfworld
print(alfworld.__file__)
PY
```

### Shared DMPO Eval Dependencies

Install the DMPO evaluator dependencies after the simulator packages:

```bash
cd "$TBRM_ROOT/benchmark_deps/DMPO"
python -m pip install -r requirements.txt
python -m pip install -r eval_agent/requirements.txt
```

These files may pull versions that conflict with the training environment. A
separate online-eval environment is the lower-risk option.

Use these commands after full Q/xi training and simulator setup:

```bash
export GENERATOR_MODEL="${GENERATOR_MODEL:-Qwen/Qwen3.5-4B}"
export PYTHONPATH="$TBRM_ROOT/src:$TBRM_ROOT/benchmark_deps/DMPO:$TBRM_ROOT/benchmark_deps/DMPO/envs/webshop/src"

run_dmpo_online_eval() {
  benchmark="$1"
  split="$2"
  episodes="$3"
  config="$TBRM_ROOT/configs/dmpo/local/${benchmark}.yaml"
  run_dir="$TBRM_ROOT/runs/skywork_reward_v2_llama3_1_8b_stochastic_tbrm_dmpo_${benchmark}"
  output_dir="$run_dir/final_checkpoint/dmpo_${benchmark}_${split}_eval_${episodes}"

  python -m tbrm_alignment.eval_dmpo_benchmark \
    --config "$config" \
    --checkpoint-dir "$run_dir/final_checkpoint" \
    --benchmark "$benchmark" \
    --split "$split" \
    --episodes "$episodes" \
    --output-dir "$output_dir" \
    --generator-model "$GENERATOR_MODEL"
}

run_dmpo_online_eval webshop test 200
run_dmpo_online_eval scienceworld dev 194
run_dmpo_online_eval scienceworld test 241
run_dmpo_online_eval alfworld dev 140
run_dmpo_online_eval alfworld test 134
```

By default, `eval_dmpo_benchmark` now uses the clean WebShop setup selected in
the ablation: deterministic `argmax Q` macro actions, fine WebShop macros,
augmented critic state, and no structured product or option scorer. To restore
the older sampled/structured settings, pass overrides such as
`--no-argmax-macro-action`, `--webshop-product-scorer structured`, or
`--webshop-option-scorer structured`.

## Seeds And Reporting

The DMPO paper reports mean and standard deviation over three random seeds. Run
online evaluation three times per table cell:

```bash
for seed in 1 2 3; do
  python -m tbrm_alignment.eval_dmpo_benchmark \
    --config "$WEBSHOP_CONFIG" \
    --checkpoint-dir "$TBRM_ROOT/runs/skywork_reward_v2_llama3_1_8b_stochastic_tbrm_dmpo_webshop/final_checkpoint" \
    --benchmark webshop \
    --split test \
    --episodes 200 \
    --seed "$seed" \
    --output-dir "$TBRM_ROOT/evals/dmpo/webshop/seed_${seed}" \
    --generator-model "$GENERATOR_MODEL"
done
```

Then compute mean and standard deviation of `summary.avg_reward` from the
three `summary.json` files for each table column.

Final table columns:

- WebShop: `split=test`, `episodes=200`
- ScienceWorld Seen: `split=dev`, `episodes=194`
- ScienceWorld Unseen: `split=test`, `episodes=211` after removing authoritative
  train/test overlap
- ALFWorld Seen: `split=dev`, `episodes=140`
- ALFWorld Unseen: `split=test`, `episodes=134`

The DMPO paper reference numbers are stored in
`configs/dmpo/dmpo_paper_results.json`.

## Train-only outcome-diverse replay

ScienceWorld and ALFWorld SFT demonstrations are all successful and therefore
all receive label `1`. To add outcome contrast without using development or
test interactions, collect ordinary policy rollouts on the training split and
retain their scalar environment returns:

```bash
# Start the pinned, unmodified base policy server on an allowed GPU.
CUDA_VISIBLE_DEVICES=0 ./scripts/serve_agent_generator.sh scienceworld base

# This evaluator is CPU-side and sends generation requests to the server.
GENERATOR_API_BASE_URL=http://127.0.0.1:8000/v1 \
TRAJECTORY_BENCHMARK=scienceworld_phase \
CRITIC_HISTORY_WINDOW_MESSAGES=2 \
CUDA_VISIBLE_DEVICES=0 \
SEED=42 ./scripts/collect_train_outcome_rollouts.sh \
  scienceworld runs/train_outcome_rollouts

./scripts/build_outcome_diverse_replay.sh \
  scienceworld \
  data/dmpo/scienceworld_phase_expert_train_only.jsonl \
  data/dmpo/scienceworld_phase_train_outcome_diverse.jsonl \
  runs/train_outcome_rollouts/scienceworld/seed_42
```

Repeat collection with distinct seeds or non-overlapping shards and pass every
bundle directory to `build_outcome_diverse_replay.sh`. A bundle contains
`summary.json`, `episodes.jsonl`, and `trajectories.jsonl`; do not copy the
trajectory file without its companions.

The merger fails closed unless all bundles say `split=train`, use exactly the
same ordered macro-action vocabulary as the expert replay, preserve companion
episode rewards exactly as trajectory scalar labels, and yield at least two
distinct outcomes. It checks ScienceWorld
task IDs against the pinned train/dev/test index files and removes the 54
upstream train IDs that also occur in dev. For ALFWorld it requires the actual
game-file provenance on every rollout and accepts only paths under
`json_2.1.1/train`, never `valid_seen` or `valid_unseen`. The generated
`*.report.json` records input/output hashes, policy metadata, exclusions,
action counts, and the label histogram.

Train without changing the stochastic-TBRM objective by pointing a normal
`prepared_jsonl` dataset config at the merged file:

```yaml
dataset:
  name: prepared_jsonl
  benchmark_name: ScienceWorldPhase
  data_file: data/dmpo/scienceworld_phase_train_outcome_diverse.jsonl
  require_outcome_diversity: true
  require_replay_audit: true
  replay_buffer_size: 8000

warm_start:
  type: behavior_cloning
  successful_trajectories_only: true

training:
  balance_trajectory_outcomes: true
  trajectory_failure_fraction: 0.25
```

Behavior cloning is imitation, so the publishable phase configs imitate only
successful training trajectories. Failed training rollouts are not discarded:
they remain in the stochastic-TBRM replay, whose trajectory sampler balances
success and failure outcomes so rare failures are represented in every outer
batch. This changes neither the stochastic-TBRM loss nor evaluation policy and
uses no development/test labels.

`TRAJECTORY_BENCHMARK` and `CRITIC_HISTORY_WINDOW_MESSAGES` must match the
expert-preparation config. The collection script defaults to
`scienceworld_phase`/`alfworld_phase` and a two-message critic history, matching
the phase training configs under `configs/agent_benchmarks/`. ScienceWorld
collection additionally constrains generation to commands published as
executable by the environment. The merger rejects a phase/base/refined mismatch
instead of silently changing the meaning of action IDs. Collection rejects an
adapter-backed generator and the audit report records the server-published base
model revision, so the behavior data can be reproduced without distilling the
DMPO baseline.

Use the analogous `alfworld` collection/build commands for ALFWorld. Rollout
policies and checkpoint selection must be fixed using training/development
data only; held-out test evaluation remains a final locked run.

The phase launcher keeps representation and action schemas aligned with those
replays. Run each method after starting its corresponding generator server,
then validate the completed pair before reporting it:

```bash
# Training refuses missing/single-outcome replay and existing run output.
CUDA_VISIBLE_DEVICES=0 ./scripts/train_publishable_agent_benchmark.sh scienceworld

CUDA_VISIBLE_DEVICES=0 ./scripts/run_phase_agent_benchmark.sh scienceworld tbrm
CUDA_VISIBLE_DEVICES=0 ./scripts/run_phase_agent_benchmark.sh scienceworld dmpo

PYTHONPATH=src .venv-experiments/bin/python scripts/validate_paired_agent_eval.py \
  --tbrm-dir evals/publishable_phase/tbrm/scienceworld/test/seed_42 \
  --baseline-dir evals/publishable_phase/dmpo/scienceworld/test/seed_42
```

The validator requires complete test runs with identical ordered task IDs,
seed, generator, decoding settings, phase action schema, split, episode count,
and public-action constraint setting. It also checks the server-published model
revision and verifies that TBRM used the base generator while DMPO used an
adapter. Development comparisons require the explicit `--allow-non-test`
diagnostic flag.

Long evaluations can be sharded with `--episode-start` and combined only after
every shard is complete. `scripts/merge_agent_eval_shards.py` rejects gaps,
overlaps, checkpoint changes, contract changes, and generator identity changes.

## Local Hardcoded Launchers

These convenience scripts exist, but they assume this workstation layout:

```text
repo root: /home/ehwkang/TBRM
venv:      /home/ehwkang/TBRM/.venv-userrl
HF cache:  /mnt/sdb1/ehwkang/huggingface
run dirs:  /mnt/sdb1/ehwkang/TBRM/runs/...
```

Scripts:

- `scripts/smoke_run_dmpo_stochastic_tbrm.sh`
- `scripts/run_skywork_reward_v2_stochastic_tbrm_dmpo.sh`
- `scripts/eval_offline_skywork_reward_v2_stochastic_tbrm_dmpo.sh`
- `scripts/eval_skywork_reward_v2_stochastic_tbrm_dmpo_benchmark.sh`

For a fresh clone on another machine, use the portable commands above instead.

## Troubleshooting

If replay preparation fails, confirm these files exist:

```text
benchmark_deps/DMPO/data/webshop_sft.json
benchmark_deps/DMPO/data/sciworld_sft.json
benchmark_deps/DMPO/data/alfworld_sft.json
```

If Skywork training runs out of memory:

- keep `trajectory_batch_size: 1`;
- reduce `transition_batch_size` from `4` to `2`;
- reduce `max_state_length` from `2048` to `1024`;
- keep `PYTORCH_ALLOC_CONF=expandable_segments:True`;
- run only one benchmark at a time.

If online WebShop evaluation fails:

- confirm `benchmark_deps/DMPO/envs/webshop/src` is on `PYTHONPATH`;
- confirm the WebShop `search_index` and product data were downloaded.

If online ScienceWorld evaluation fails:

- install `scienceworld==1.1.3`;
- confirm Java/OpenJDK is available;
- confirm `benchmark_deps/DMPO/envs/scienceworld/scienceworld.jar` exists.

If online ALFWorld evaluation fails:

- install `alfworld`;
- download the DMPO ALFWorld data into `benchmark_deps/DMPO/eval_agent/data/alfworld`;
- confirm `json_2.1.1` exists under that directory.
