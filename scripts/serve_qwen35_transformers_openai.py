#!/usr/bin/env python3
"""Minimal OpenAI-compatible chat-completions server for a Transformers model."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
import traceback
from typing import Any

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("GENERATOR_MODEL", "Qwen/Qwen3.5-4B"))
    parser.add_argument("--revision", default=os.environ.get("GENERATOR_MODEL_REVISION"))
    parser.add_argument("--adapter", default=os.environ.get("GENERATOR_ADAPTER"))
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    parser.add_argument("--max-model-len", type=int, default=int(os.environ.get("MAX_MODEL_LEN", "8192")))
    parser.add_argument(
        "--prompt-style",
        default=os.environ.get("PROMPT_STYLE", "auto"),
        choices=("auto", "qevolve-chatml"),
        help=(
            "How to render chat messages into a prompt. 'auto' (default) uses the "
            "tokenizer's own chat template and is what the published TBRM and DMPO "
            "evaluations use. 'qevolve-chatml' emits the position-invariant ChatML "
            "rendering from eval_agent/data_utils.py that Q-Evolve trains against; "
            "use it when serving a Q-Evolve policy so that training and serving "
            "agree (Qwen3.5's own template injects a <think> block the policy never "
            "saw during training)."
        ),
    )
    parser.add_argument("--dtype", default=os.environ.get("TORCH_DTYPE", "bfloat16"))
    parser.add_argument("--device", default=os.environ.get("DEVICE", "cuda"))
    parser.add_argument(
        "--max-batch-size",
        type=int,
        default=int(os.environ.get("MAX_BATCH_SIZE", "1")),
        help="Maximum concurrent greedy requests per generate call; 1 disables batching.",
    )
    parser.add_argument(
        "--batch-wait-ms",
        type=float,
        default=float(os.environ.get("BATCH_WAIT_MS", "0")),
        help="Small queueing window used to form a greedy microbatch.",
    )
    return parser.parse_args()


def dtype_from_name(name: str) -> torch.dtype:
    normalized = name.lower()
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16
    if normalized in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


def message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    pieces.append(str(item.get("text", "")))
                elif "text" in item:
                    pieces.append(str(item["text"]))
            else:
                pieces.append(str(item))
        return "\n".join(piece for piece in pieces if piece)
    return str(content)


class ChatModel:
    def __init__(
        self,
        *,
        model_name: str,
        revision: str | None,
        adapter_path: str | None,
        dtype: torch.dtype,
        device: str,
        max_model_len: int,
        prompt_style: str = "auto",
    ) -> None:
        self.model_name = model_name
        self.prompt_style = prompt_style
        self.revision = revision
        self.adapter_path = str(Path(adapter_path).expanduser().resolve()) if adapter_path else None
        self.adapter_sha256 = _adapter_sha256(Path(adapter_path)) if adapter_path else None
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        self.dtype_name = str(dtype).removeprefix("torch.")
        self.max_model_len = max_model_len
        local_model_path = model_name
        if not os.path.isdir(model_name):
            local_model_path = snapshot_download(
                repo_id=model_name,
                revision=revision,
                local_files_only=os.environ.get("HF_HUB_OFFLINE", "0") == "1",
            )
        self.tokenizer = AutoTokenizer.from_pretrained(
            local_model_path, trust_remote_code=True,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # Decoder-only generation must left-pad a prompt batch so generation
        # starts after each prompt's final real token. This does not affect the
        # unpadded single-request path.
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            local_model_path,
            dtype=dtype,
            trust_remote_code=True,
        ).to(self.device)
        if adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter_path).merge_and_unload()
        self.model.eval()
        self.lock = threading.Lock()

    def render_prompt(self, messages: list[dict[str, Any]]) -> str:
        normalized_messages = [
            {
                "role": str(message.get("role", "user")),
                "content": message_content_to_text(message.get("content", "")),
            }
            for message in messages
        ]
        if self.prompt_style == "qevolve-chatml":
            # Position-invariant ChatML, matching eval_agent/data_utils.py's "qwen"
            # ChatTemplate that Q-Evolve trains against.  Deliberately does NOT emit
            # the <think> block Qwen3.5's own template forces into the final
            # assistant turn, because the Q-Evolve policy never sees it in training.
            rendered = "".join(
                f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
                for message in normalized_messages
            )
            return rendered + "<|im_start|>assistant\n"
        if getattr(self.tokenizer, "chat_template", None):
            try:
                return self.tokenizer.apply_chat_template(
                    normalized_messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                return self.tokenizer.apply_chat_template(
                    normalized_messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        return "\n\n".join(
            f"{message['role'].upper()}:\n{message['content']}" for message in normalized_messages
        ) + "\n\nASSISTANT:\n"

    def generate(
        self,
        *,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> tuple[str, dict[str, int]]:
        prompt = self.render_prompt(messages)
        encoded = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_model_len,
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        prompt_tokens = int(encoded["input_ids"].shape[1])
        kwargs: dict[str, Any] = {
            **encoded,
            "max_new_tokens": max_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if temperature and temperature > 0:
            kwargs["do_sample"] = True
            kwargs["temperature"] = float(temperature)
            kwargs["top_p"] = float(top_p)
        else:
            kwargs["do_sample"] = False

        with self.lock, torch.inference_mode():
            output = self.model.generate(**kwargs)
        new_tokens = output[0][prompt_tokens:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return text, {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": int(new_tokens.shape[0]),
            "total_tokens": int(output.shape[1]),
        }

    def generate_batch(
        self,
        requests: list["GenerationRequest"],
    ) -> list[tuple[str, dict[str, int]]]:
        """Greedily decode compatible prompts in one model invocation."""

        if not requests:
            return []
        key = requests[0].decoding_key
        if any(request.decoding_key != key for request in requests):
            raise ValueError("Batched requests must have identical decoding parameters.")
        max_tokens, temperature, top_p = key
        if temperature > 0:
            raise ValueError("Microbatching is limited to deterministic greedy decoding.")

        prompts = [self.render_prompt(request.messages) for request in requests]
        encoded = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_model_len,
        )
        encoded = {name: value.to(self.device) for name, value in encoded.items()}
        prompt_width = int(encoded["input_ids"].shape[1])
        prompt_tokens = [int(value) for value in encoded["attention_mask"].sum(dim=1).tolist()]
        kwargs: dict[str, Any] = {
            **encoded,
            "max_new_tokens": max_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "do_sample": False,
        }
        with self.lock, torch.inference_mode():
            outputs = self.model.generate(**kwargs)

        results: list[tuple[str, dict[str, int]]] = []
        for index, prompt_token_count in enumerate(prompt_tokens):
            generated = outputs[index, prompt_width:]
            completion_token_count = _completion_token_count(
                generated,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
            generated = generated[:completion_token_count]
            text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
            results.append(
                (
                    text,
                    {
                        "prompt_tokens": prompt_token_count,
                        "completion_tokens": completion_token_count,
                        "total_tokens": prompt_token_count + completion_token_count,
                    },
                )
            )
        return results


@dataclass
class GenerationRequest:
    messages: list[dict[str, Any]]
    max_tokens: int
    temperature: float
    top_p: float
    completed: threading.Event = field(default_factory=threading.Event)
    result: tuple[str, dict[str, int]] | None = None
    error: BaseException | None = None
    batch_size: int = 1

    @property
    def decoding_key(self) -> tuple[int, float, float]:
        return (self.max_tokens, self.temperature, self.top_p)


class GenerationBatcher:
    """Coalesce compatible concurrent greedy requests into microbatches."""

    def __init__(self, chat_model: ChatModel, *, max_batch_size: int, wait_ms: float) -> None:
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be at least 1")
        if wait_ms < 0:
            raise ValueError("batch_wait_ms cannot be negative")
        self.chat_model = chat_model
        self.max_batch_size = int(max_batch_size)
        self.wait_ms = float(wait_ms)
        self.enabled = self.max_batch_size > 1
        self._condition = threading.Condition()
        self._queue: deque[GenerationRequest] = deque()
        self._worker: threading.Thread | None = None
        if self.enabled:
            self._worker = threading.Thread(
                target=self._run,
                name="generator-microbatcher",
                daemon=True,
            )
            self._worker.start()

    def generate(
        self,
        *,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> tuple[str, dict[str, int], dict[str, Any]]:
        # Sampling is intentionally never batched: a shared batched RNG stream
        # would change per-request semantics relative to the original server.
        if not self.enabled or temperature > 0:
            text, usage = self.chat_model.generate(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            return text, usage, {
                "enabled": self.enabled,
                "batched": False,
                "batch_size": 1,
            }

        request = GenerationRequest(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        with self._condition:
            self._queue.append(request)
            self._condition.notify()
        request.completed.wait()
        if request.error is not None:
            raise request.error
        assert request.result is not None
        return (*request.result, {
            "enabled": True,
            "batched": request.batch_size > 1,
            "batch_size": request.batch_size,
        })

    def _run(self) -> None:
        while True:
            with self._condition:
                while not self._queue:
                    self._condition.wait()
                first = self._queue.popleft()
            if self.wait_ms > 0:
                time.sleep(self.wait_ms / 1000.0)
            batch = [first]
            with self._condition:
                remaining: deque[GenerationRequest] = deque()
                while self._queue:
                    request = self._queue.popleft()
                    if (
                        len(batch) < self.max_batch_size
                        and request.decoding_key == first.decoding_key
                    ):
                        batch.append(request)
                    else:
                        remaining.append(request)
                self._queue.extend(remaining)
            self._execute(batch)

    def _execute(self, batch: list[GenerationRequest]) -> None:
        try:
            results = self.chat_model.generate_batch(batch)
            if len(results) != len(batch):
                raise RuntimeError("Generator returned the wrong number of batched results.")
            for request, result in zip(batch, results, strict=True):
                request.result = result
                request.batch_size = len(batch)
        except BaseException as exc:  # noqa: BLE001 - propagate to request threads
            for request in batch:
                request.error = exc
        finally:
            for request in batch:
                request.completed.set()


def make_handler(chat_model: ChatModel, batcher: GenerationBatcher | None = None):
    batcher = batcher or GenerationBatcher(chat_model, max_batch_size=1, wait_ms=0)

    class Handler(BaseHTTPRequestHandler):
        server_version = "QwenTransformersOpenAI/0.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {self.address_string()} {fmt % args}", flush=True)

        def send_json(self, status: int, payload: dict[str, Any]) -> None:
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") == "/v1/models":
                self.send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": chat_model.model_name,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "local",
                                "revision": chat_model.revision,
                                "adapter_path": chat_model.adapter_path,
                                "adapter_sha256": chat_model.adapter_sha256,
                                "dtype": chat_model.dtype_name,
                                "max_model_len": chat_model.max_model_len,
                                "batching": {
                                    "enabled": batcher.enabled,
                                    "max_batch_size": batcher.max_batch_size,
                                    "batch_wait_ms": batcher.wait_ms,
                                    "greedy_only": True,
                                },
                            }
                        ],
                    },
                )
                return
            self.send_json(404, {"error": {"message": f"Unknown path: {self.path}"}})

        def do_POST(self) -> None:  # noqa: N802
            if self.path.rstrip("/") != "/v1/chat/completions":
                self.send_json(404, {"error": {"message": f"Unknown path: {self.path}"}})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                messages = payload.get("messages", [])
                if not isinstance(messages, list):
                    raise ValueError("messages must be a list")
                text, usage, batching = batcher.generate(
                    messages=messages,
                    max_tokens=int(payload.get("max_tokens", 192)),
                    temperature=float(payload.get("temperature", 0.0)),
                    top_p=float(payload.get("top_p", 1.0)),
                )
                self.send_json(
                    200,
                    {
                        "id": f"chatcmpl-{int(time.time() * 1000)}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": chat_model.model_name,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": text},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": usage,
                        "batching": batching,
                    },
                )
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                self.send_json(500, {"error": {"message": str(exc), "type": type(exc).__name__}})

    return Handler


def _adapter_sha256(adapter_path: Path) -> str:
    digest = hashlib.sha256()
    for filename in ("adapter_config.json", "adapter_model.safetensors"):
        path = adapter_path.expanduser().resolve() / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing generator adapter file: {path}")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _completion_token_count(
    generated: torch.Tensor,
    *,
    pad_token_id: int | None,
    eos_token_id: int | list[int] | tuple[int, ...] | None,
) -> int:
    eos_ids = (
        set(eos_token_id)
        if isinstance(eos_token_id, (list, tuple))
        else ({eos_token_id} if eos_token_id is not None else set())
    )
    count = 0
    for token_id in generated.tolist():
        token_id = int(token_id)
        count += 1
        if token_id in eos_ids:
            break
        if pad_token_id is not None and token_id == pad_token_id:
            count -= 1
            break
    return count


def main() -> None:
    args = parse_args()
    dtype = dtype_from_name(args.dtype)
    print(
        f"Loading {args.model} on {args.device} with dtype={args.dtype}, "
        f"adapter={args.adapter or 'none'}, max_model_len={args.max_model_len}, "
        f"max_batch_size={args.max_batch_size}, batch_wait_ms={args.batch_wait_ms}",
        flush=True,
    )
    chat_model = ChatModel(
        model_name=args.model,
        revision=args.revision,
        adapter_path=args.adapter,
        dtype=dtype,
        device=args.device,
        max_model_len=args.max_model_len,
        prompt_style=args.prompt_style,
    )
    batcher = GenerationBatcher(
        chat_model,
        max_batch_size=args.max_batch_size,
        wait_ms=args.batch_wait_ms,
    )
    print(f"Serving OpenAI-compatible endpoint on http://{args.host}:{args.port}/v1", flush=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(chat_model, batcher))
    server.serve_forever()


if __name__ == "__main__":
    main()
