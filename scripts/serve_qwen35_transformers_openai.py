#!/usr/bin/env python3
"""Minimal OpenAI-compatible chat-completions server for a Transformers model."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import threading
import time
import traceback
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("GENERATOR_MODEL", "Qwen/Qwen3.5-4B"))
    parser.add_argument("--adapter", default=os.environ.get("GENERATOR_ADAPTER"))
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    parser.add_argument("--max-model-len", type=int, default=int(os.environ.get("MAX_MODEL_LEN", "8192")))
    parser.add_argument("--dtype", default=os.environ.get("TORCH_DTYPE", "bfloat16"))
    parser.add_argument("--device", default=os.environ.get("DEVICE", "cuda"))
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
        adapter_path: str | None,
        dtype: torch.dtype,
        device: str,
        max_model_len: int,
    ) -> None:
        self.model_name = model_name
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        self.max_model_len = max_model_len
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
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


def make_handler(chat_model: ChatModel):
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
                text, usage = chat_model.generate(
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
                    },
                )
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                self.send_json(500, {"error": {"message": str(exc), "type": type(exc).__name__}})

    return Handler


def main() -> None:
    args = parse_args()
    dtype = dtype_from_name(args.dtype)
    print(
        f"Loading {args.model} on {args.device} with dtype={args.dtype}, "
        f"adapter={args.adapter or 'none'}, max_model_len={args.max_model_len}",
        flush=True,
    )
    chat_model = ChatModel(
        model_name=args.model,
        adapter_path=args.adapter,
        dtype=dtype,
        device=args.device,
        max_model_len=args.max_model_len,
    )
    print(f"Serving OpenAI-compatible endpoint on http://{args.host}:{args.port}/v1", flush=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(chat_model))
    server.serve_forever()


if __name__ == "__main__":
    main()
