"""Train a Qwen LoRA adapter with the DMPO trajectory preference objective."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler

from .eval_dmpo_benchmark import _history_from_rendered_state
from .runtime import dump_json, set_global_seed


DIRECT_QWEN_SYSTEM_PROMPT = (
    "You are controlling a ReAct-style benchmark agent. "
    "Choose the next valid environment action directly from the current observation. "
    "For WebShop, use search[keywords] when search is available, or click[value] "
    "where value exactly matches one listed clickable. Do not output observations, "
    "analysis blocks, or extra commentary."
)

DIRECT_QWEN_ACTION_PROMPT = (
    "Output exactly two lines:\n"
    "Thought: <one concise reason>\n"
    "Action: <one valid environment action>"
)


@dataclass(frozen=True)
class EncodedTurn:
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]
    weight: float


@dataclass(frozen=True)
class EncodedPair:
    task_id: str
    chosen_reward: float
    rejected_reward: float
    chosen: tuple[EncodedTurn, ...]
    rejected: tuple[EncodedTurn, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preference-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument(
        "--init-adapter",
        help="Optional LoRA adapter used to initialize the DMPO policy, e.g. the SFT adapter.",
    )
    parser.add_argument(
        "--reference-adapter",
        help="Optional frozen LoRA reference adapter. If omitted, the base model is used as reference.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--max-pairs", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--turn-micro-batch-size",
        type=int,
        default=1,
        help="Number of trajectory turns scored per model forward pass.",
    )
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument(
        "--streaming-backward",
        action="store_true",
        help="Backpropagate the exact DMPO gradient turn-by-turn to avoid retaining full trajectory graphs.",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--lr-scheduler-type", default="constant_with_warmup")
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.7)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    dtype = _dtype_from_name(args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Encoding DMPO preference pairs...", flush=True)
    pairs = _load_encoded_pairs(
        args.preference_file,
        tokenizer=tokenizer,
        max_length=args.max_length,
        gamma=args.gamma,
        max_pairs=args.max_pairs,
    )
    if not pairs:
        raise ValueError("No usable DMPO preference pairs were found.")

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    print(f"Loading {args.model} on {device}...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        trust_remote_code=True,
    ).to(device)
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    if args.init_adapter:
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )
        model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    _disable_dropout(model)

    reference_model = None
    if args.reference_adapter:
        print(f"Loading frozen reference adapter {args.reference_adapter}...", flush=True)
        reference_base = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=dtype,
            trust_remote_code=True,
        ).to(device)
        reference_base.config.use_cache = False
        reference_model = PeftModel.from_pretrained(reference_base, args.reference_adapter, is_trainable=False)
        reference_model.eval()
        _disable_dropout(reference_model)
        for parameter in reference_model.parameters():
            parameter.requires_grad_(False)

    trainable_params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = AdamW(trainable_params, lr=args.learning_rate, weight_decay=args.weight_decay)
    total_update_steps = _estimate_update_steps(
        num_pairs=len(pairs),
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps,
    )
    warmup_steps = int(args.warmup_ratio * total_update_steps)
    scheduler = get_scheduler(
        args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_update_steps,
    )

    log_path = output_dir / "train_metrics.jsonl"
    random_source = random.Random(args.seed)
    optimizer_step = 0
    micro_step = 0
    optimizer.zero_grad(set_to_none=True)

    with log_path.open("w", encoding="utf-8") as log_handle:
        for epoch in range(args.epochs):
            epoch_pairs = list(pairs)
            random_source.shuffle(epoch_pairs)
            accumulation_count = 0
            for batch_start in range(0, len(epoch_pairs), args.batch_size):
                if args.max_steps is not None and optimizer_step >= args.max_steps:
                    break
                batch = epoch_pairs[batch_start : batch_start + args.batch_size]
                metrics = _training_step(
                    model,
                    reference_model,
                    batch,
                    beta=args.beta,
                    pad_token_id=int(tokenizer.pad_token_id),
                    device=device,
                    turn_micro_batch_size=args.turn_micro_batch_size,
                    backward_scale=(1.0 / max(1, args.gradient_accumulation_steps))
                    if args.streaming_backward
                    else None,
                )
                if not args.streaming_backward:
                    loss = metrics["loss"] / max(1, args.gradient_accumulation_steps)
                    loss.backward()
                micro_step += 1
                accumulation_count += 1

                should_step = accumulation_count >= max(1, args.gradient_accumulation_steps)
                if should_step:
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    optimizer_step += 1
                    accumulation_count = 0

                    record = _metrics_record(
                        metrics,
                        optimizer_step=optimizer_step,
                        micro_step=micro_step,
                        epoch=epoch,
                        learning_rate=float(scheduler.get_last_lr()[0]),
                    )
                    log_handle.write(json.dumps(record, sort_keys=True) + "\n")
                    log_handle.flush()
                    if optimizer_step == 1 or optimizer_step % args.log_every == 0:
                        print(
                            "step={optimizer_step} loss={loss:.4f} margin={margin:.4f} acc={reward_accuracy:.3f}".format(
                                **record
                            ),
                            flush=True,
                        )
            if accumulation_count > 0 and (args.max_steps is None or optimizer_step < args.max_steps):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_step += 1
                record = _metrics_record(
                    metrics,
                    optimizer_step=optimizer_step,
                    micro_step=micro_step,
                    epoch=epoch,
                    learning_rate=float(scheduler.get_last_lr()[0]),
                )
                log_handle.write(json.dumps(record, sort_keys=True) + "\n")
                log_handle.flush()
                if optimizer_step == 1 or optimizer_step % args.log_every == 0:
                    print(
                        "step={optimizer_step} loss={loss:.4f} margin={margin:.4f} acc={reward_accuracy:.3f}".format(
                            **record
                        ),
                        flush=True,
                    )
            if args.max_steps is not None and optimizer_step >= args.max_steps:
                break

    adapter_dir = output_dir / "final_adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    dump_json(
        output_dir / "summary.json",
        {
            "model": args.model,
            "init_adapter": str(Path(args.init_adapter).expanduser().resolve()) if args.init_adapter else None,
            "reference_adapter": str(Path(args.reference_adapter).expanduser().resolve()) if args.reference_adapter else None,
            "preference_file": str(Path(args.preference_file).expanduser().resolve()),
            "preference_pairs": len(pairs),
            "optimizer_steps": optimizer_step,
            "micro_steps": micro_step,
            "beta": args.beta,
            "gamma": args.gamma,
            "batch_size": args.batch_size,
            "turn_micro_batch_size": args.turn_micro_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "effective_batch_size": args.batch_size * args.gradient_accumulation_steps,
            "streaming_backward": args.streaming_backward,
            "learning_rate": args.learning_rate,
            "warmup_ratio": args.warmup_ratio,
            "lr_scheduler_type": args.lr_scheduler_type,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "adapter_dir": str(adapter_dir),
        },
    )
    print(f"Saved DMPO adapter to {adapter_dir}", flush=True)


def _load_encoded_pairs(
    path: str,
    *,
    tokenizer,
    max_length: int,
    gamma: float,
    max_pairs: int | None,
) -> list[EncodedPair]:
    pairs: list[EncodedPair] = []
    with Path(path).expanduser().open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            chosen = _encode_trajectory(record["chosen"], tokenizer, max_length=max_length, gamma=gamma)
            rejected = _encode_trajectory(record["rejected"], tokenizer, max_length=max_length, gamma=gamma)
            if not chosen or not rejected:
                continue
            pairs.append(
                EncodedPair(
                    task_id=str(record["task_id"]),
                    chosen_reward=float(record["chosen_reward"]),
                    rejected_reward=float(record["rejected_reward"]),
                    chosen=tuple(chosen),
                    rejected=tuple(rejected),
                )
            )
            if max_pairs is not None and len(pairs) >= max_pairs:
                break
    return pairs


def _encode_trajectory(
    turns: list[dict[str, Any]],
    tokenizer,
    *,
    max_length: int,
    gamma: float,
) -> list[EncodedTurn]:
    weights = _dmpo_turn_weights(len(turns), gamma)
    encoded: list[EncodedTurn] = []
    for turn, weight in zip(turns, weights, strict=False):
        prompt = _render_direct_qwen_prompt(tokenizer, str(turn["state_text"]))
        action_text = str(turn["action_text"]).strip()
        if not action_text:
            continue
        encoded_turn = _encode_prompt_response(
            tokenizer,
            prompt,
            action_text,
            max_length=max_length,
            weight=weight,
        )
        if encoded_turn is not None:
            encoded.append(encoded_turn)
    return encoded


def _render_direct_qwen_prompt(tokenizer, state_text: str) -> str:
    history = _history_from_rendered_state(state_text)
    messages = [
        {"role": "system", "content": DIRECT_QWEN_SYSTEM_PROMPT},
        *history,
        {"role": "user", "content": DIRECT_QWEN_ACTION_PROMPT},
    ]
    if getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
    return "\n\n".join(
        f"{message['role'].upper()}:\n{message['content']}" for message in messages
    ) + "\n\nASSISTANT:\n"


def _encode_prompt_response(
    tokenizer,
    prompt: str,
    response: str,
    *,
    max_length: int,
    weight: float,
) -> EncodedTurn | None:
    suffix = tokenizer.eos_token or ""
    answer = response + suffix
    full = tokenizer(prompt + answer, add_special_tokens=False)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    input_ids = list(full["input_ids"])
    label_start = len(prompt_ids)
    if input_ids[:label_start] != prompt_ids:
        label_start = max(0, label_start - 1)
    labels = [-100] * label_start + input_ids[label_start:]
    if len(input_ids) > max_length:
        overflow = len(input_ids) - max_length
        input_ids = input_ids[overflow:]
        labels = labels[overflow:]
    if not any(label != -100 for label in labels):
        return None
    return EncodedTurn(input_ids=tuple(input_ids), labels=tuple(labels), weight=float(weight))


def _dmpo_turn_weights(num_turns: int, gamma: float) -> list[float]:
    if num_turns <= 0:
        return []
    if gamma == 1.0:
        return [(num_turns - index) / num_turns for index in range(num_turns)]
    denominator = 1.0 - gamma**num_turns
    if abs(denominator) < 1e-12:
        return [1.0 for _ in range(num_turns)]
    return [
        gamma**index * (1.0 - gamma ** (num_turns - index)) / denominator
        for index in range(num_turns)
    ]


def _training_step(
    model,
    reference_model,
    batch: list[EncodedPair],
    *,
    beta: float,
    pad_token_id: int,
    device: torch.device,
    turn_micro_batch_size: int,
    backward_scale: float | None = None,
):
    if backward_scale is not None:
        return _training_step_streaming_backward(
            model,
            reference_model,
            batch,
            beta=beta,
            pad_token_id=pad_token_id,
            device=device,
            turn_micro_batch_size=turn_micro_batch_size,
            backward_scale=backward_scale,
        )

    model.train()
    policy_chosen = _batch_trajectory_logps(
        model,
        [pair.chosen for pair in batch],
        pad_token_id=pad_token_id,
        device=device,
        turn_micro_batch_size=turn_micro_batch_size,
    )
    policy_rejected = _batch_trajectory_logps(
        model,
        [pair.rejected for pair in batch],
        pad_token_id=pad_token_id,
        device=device,
        turn_micro_batch_size=turn_micro_batch_size,
    )
    if reference_model is None:
        with torch.no_grad(), model.disable_adapter():
            reference_chosen = _batch_trajectory_logps(
                model,
                [pair.chosen for pair in batch],
                pad_token_id=pad_token_id,
                device=device,
                turn_micro_batch_size=turn_micro_batch_size,
            )
            reference_rejected = _batch_trajectory_logps(
                model,
                [pair.rejected for pair in batch],
                pad_token_id=pad_token_id,
                device=device,
                turn_micro_batch_size=turn_micro_batch_size,
            )
    else:
        with torch.no_grad():
            reference_chosen = _batch_trajectory_logps(
                reference_model,
                [pair.chosen for pair in batch],
                pad_token_id=pad_token_id,
                device=device,
                turn_micro_batch_size=turn_micro_batch_size,
            )
            reference_rejected = _batch_trajectory_logps(
                reference_model,
                [pair.rejected for pair in batch],
                pad_token_id=pad_token_id,
                device=device,
                turn_micro_batch_size=turn_micro_batch_size,
            )

    chosen_logratio = policy_chosen - reference_chosen
    rejected_logratio = policy_rejected - reference_rejected
    margin = chosen_logratio - rejected_logratio
    loss = -F.logsigmoid(beta * margin).mean()
    return {
        "loss": loss,
        "margin": margin.mean().detach(),
        "reward_accuracy": (chosen_logratio > rejected_logratio).float().mean().detach(),
        "chosen_logratio": chosen_logratio.mean().detach(),
        "rejected_logratio": rejected_logratio.mean().detach(),
    }


def _training_step_streaming_backward(
    model,
    reference_model,
    batch: list[EncodedPair],
    *,
    beta: float,
    pad_token_id: int,
    device: torch.device,
    turn_micro_batch_size: int,
    backward_scale: float,
):
    model.train()
    with torch.no_grad():
        policy_chosen = _batch_trajectory_logps(
            model,
            [pair.chosen for pair in batch],
            pad_token_id=pad_token_id,
            device=device,
            turn_micro_batch_size=turn_micro_batch_size,
        )
        policy_rejected = _batch_trajectory_logps(
            model,
            [pair.rejected for pair in batch],
            pad_token_id=pad_token_id,
            device=device,
            turn_micro_batch_size=turn_micro_batch_size,
        )
        if reference_model is None:
            with model.disable_adapter():
                reference_chosen = _batch_trajectory_logps(
                    model,
                    [pair.chosen for pair in batch],
                    pad_token_id=pad_token_id,
                    device=device,
                    turn_micro_batch_size=turn_micro_batch_size,
                )
                reference_rejected = _batch_trajectory_logps(
                    model,
                    [pair.rejected for pair in batch],
                    pad_token_id=pad_token_id,
                    device=device,
                    turn_micro_batch_size=turn_micro_batch_size,
                )
        else:
            reference_chosen = _batch_trajectory_logps(
                reference_model,
                [pair.chosen for pair in batch],
                pad_token_id=pad_token_id,
                device=device,
                turn_micro_batch_size=turn_micro_batch_size,
            )
            reference_rejected = _batch_trajectory_logps(
                reference_model,
                [pair.rejected for pair in batch],
                pad_token_id=pad_token_id,
                device=device,
                turn_micro_batch_size=turn_micro_batch_size,
            )

    chosen_logratio = policy_chosen - reference_chosen
    rejected_logratio = policy_rejected - reference_rejected
    margin = chosen_logratio - rejected_logratio
    loss = -F.logsigmoid(beta * margin).mean()
    coeff = (-beta * torch.sigmoid(-beta * margin) / max(1, len(batch))).detach()
    coeff = coeff * float(backward_scale)

    model.train()
    _backward_trajectory_logps(
        model,
        [pair.chosen for pair in batch],
        coeff,
        sign=1.0,
        pad_token_id=pad_token_id,
        device=device,
        turn_micro_batch_size=turn_micro_batch_size,
    )
    _backward_trajectory_logps(
        model,
        [pair.rejected for pair in batch],
        coeff,
        sign=-1.0,
        pad_token_id=pad_token_id,
        device=device,
        turn_micro_batch_size=turn_micro_batch_size,
    )
    return {
        "loss": loss.detach(),
        "margin": margin.mean().detach(),
        "reward_accuracy": (chosen_logratio > rejected_logratio).float().mean().detach(),
        "chosen_logratio": chosen_logratio.mean().detach(),
        "rejected_logratio": rejected_logratio.mean().detach(),
    }


def _batch_trajectory_logps(
    model,
    trajectories: list[tuple[EncodedTurn, ...]],
    *,
    pad_token_id: int,
    device: torch.device,
    turn_micro_batch_size: int,
) -> torch.Tensor:
    flat_turns: list[EncodedTurn] = []
    pair_indices: list[int] = []
    for pair_index, turns in enumerate(trajectories):
        for turn in turns:
            flat_turns.append(turn)
            pair_indices.append(pair_index)
    if not flat_turns:
        return torch.zeros(len(trajectories), device=device)

    output = None
    chunk_size = max(1, int(turn_micro_batch_size))
    for start in range(0, len(flat_turns), chunk_size):
        stop = min(len(flat_turns), start + chunk_size)
        chunk_turns = flat_turns[start:stop]
        turn_logps = _sequence_logps(model, chunk_turns, pad_token_id=pad_token_id, device=device)
        weights = torch.tensor([turn.weight for turn in chunk_turns], dtype=turn_logps.dtype, device=device)
        indices = torch.tensor(pair_indices[start:stop], dtype=torch.long, device=device)
        if output is None:
            output = torch.zeros(len(trajectories), dtype=turn_logps.dtype, device=device)
        output = output.index_add(0, indices, turn_logps * weights)
    assert output is not None
    return output


def _backward_trajectory_logps(
    model,
    trajectories: list[tuple[EncodedTurn, ...]],
    coeff: torch.Tensor,
    *,
    sign: float,
    pad_token_id: int,
    device: torch.device,
    turn_micro_batch_size: int,
) -> None:
    flat_turns: list[EncodedTurn] = []
    pair_indices: list[int] = []
    for pair_index, turns in enumerate(trajectories):
        for turn in turns:
            flat_turns.append(turn)
            pair_indices.append(pair_index)
    if not flat_turns:
        return

    chunk_size = max(1, int(turn_micro_batch_size))
    for start in range(0, len(flat_turns), chunk_size):
        stop = min(len(flat_turns), start + chunk_size)
        chunk_turns = flat_turns[start:stop]
        turn_logps = _sequence_logps(model, chunk_turns, pad_token_id=pad_token_id, device=device)
        weights = torch.tensor([turn.weight for turn in chunk_turns], dtype=turn_logps.dtype, device=device)
        indices = torch.tensor(pair_indices[start:stop], dtype=torch.long, device=device)
        turn_coeff = coeff.to(dtype=turn_logps.dtype, device=device)[indices] * weights * float(sign)
        (turn_logps * turn_coeff).sum().backward()


def _sequence_logps(
    model,
    turns: list[EncodedTurn],
    *,
    pad_token_id: int,
    device: torch.device,
) -> torch.Tensor:
    max_length = max(len(turn.input_ids) for turn in turns)
    input_ids = torch.full((len(turns), max_length), pad_token_id, dtype=torch.long, device=device)
    labels = torch.full((len(turns), max_length), -100, dtype=torch.long, device=device)
    attention_mask = torch.zeros((len(turns), max_length), dtype=torch.long, device=device)
    for row, turn in enumerate(turns):
        length = len(turn.input_ids)
        input_ids[row, :length] = torch.tensor(turn.input_ids, dtype=torch.long, device=device)
        labels[row, :length] = torch.tensor(turn.labels, dtype=torch.long, device=device)
        attention_mask[row, :length] = 1

    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    shifted_logits = logits[:, :-1, :]
    shifted_labels = labels[:, 1:]
    token_nll = F.cross_entropy(
        shifted_logits.reshape(-1, shifted_logits.shape[-1]),
        shifted_labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).view_as(shifted_labels)
    return -token_nll.sum(dim=1)


def _disable_dropout(model) -> None:
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0


def _estimate_update_steps(
    *,
    num_pairs: int,
    epochs: int,
    batch_size: int,
    gradient_accumulation_steps: int,
    max_steps: int | None,
) -> int:
    batches_per_epoch = (num_pairs + batch_size - 1) // batch_size
    micro_steps = batches_per_epoch * epochs
    update_steps = (micro_steps + gradient_accumulation_steps - 1) // gradient_accumulation_steps
    if max_steps is not None:
        update_steps = min(update_steps, max_steps)
    return max(1, update_steps)


def _metrics_record(
    metrics: dict[str, torch.Tensor],
    *,
    optimizer_step: int,
    micro_step: int,
    epoch: int,
    learning_rate: float,
) -> dict[str, float | int]:
    return {
        "optimizer_step": optimizer_step,
        "micro_step": micro_step,
        "epoch": epoch,
        "loss": float(metrics["loss"].detach().cpu()),
        "margin": float(metrics["margin"].detach().cpu()),
        "reward_accuracy": float(metrics["reward_accuracy"].detach().cpu()),
        "chosen_logratio": float(metrics["chosen_logratio"].detach().cpu()),
        "rejected_logratio": float(metrics["rejected_logratio"].detach().cpu()),
        "learning_rate": learning_rate,
    }


def _dtype_from_name(name: str) -> torch.dtype:
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float16":
        return torch.float16
    if name == "float32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


if __name__ == "__main__":
    main()
