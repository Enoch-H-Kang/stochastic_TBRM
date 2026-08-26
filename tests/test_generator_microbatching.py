from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
import json
import os
import sys
import threading
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen

import torch

from scripts.serve_qwen35_transformers_openai import (
    ChatModel,
    GenerationBatcher,
    GenerationRequest,
    _completion_token_count,
    make_handler,
    parse_args,
)


class FakeChatModel:
    model_name = "mock/model"
    revision = "mock-revision"
    adapter_path = None
    adapter_sha256 = None
    dtype_name = "float32"
    max_model_len = 512

    def __init__(self) -> None:
        self.batch_calls: list[list[tuple[str, int, float, float]]] = []
        self.direct_calls: list[tuple[str, int, float, float]] = []
        self.lock = threading.Lock()

    @staticmethod
    def _request_id(messages: list[dict[str, object]]) -> str:
        return str(messages[-1]["content"])

    def generate(
        self,
        *,
        messages: list[dict[str, object]],
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> tuple[str, dict[str, int]]:
        request_id = self._request_id(messages)
        with self.lock:
            self.direct_calls.append((request_id, max_tokens, temperature, top_p))
        return request_id, {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}

    def generate_batch(self, requests):
        call = [
            (
                self._request_id(request.messages),
                request.max_tokens,
                request.temperature,
                request.top_p,
            )
            for request in requests
        ]
        with self.lock:
            self.batch_calls.append(call)
        return [
            (
                request_id,
                {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
            )
            for request_id, _max_tokens, _temperature, _top_p in call
        ]


class FakeTokenizer:
    chat_template = None
    pad_token_id = 0
    eos_token_id = 2
    padding_side = "left"

    def __call__(self, prompts, **kwargs):
        if len(prompts) != 2 or kwargs.get("padding") is not True:
            raise AssertionError("Expected a left-padded two-prompt tokenizer call")
        return {
            "input_ids": torch.tensor([[0, 11, 12], [21, 22, 23]]),
            "attention_mask": torch.tensor([[0, 1, 1], [1, 1, 1]]),
        }

    def decode(self, tokens, *, skip_special_tokens: bool) -> str:
        self.last_skip_special_tokens = skip_special_tokens
        return " ".join(str(token) for token in tokens.tolist() if token not in {0, 2})


class FakeGenerator:
    def generate(self, **kwargs):
        self.kwargs = kwargs
        return torch.tensor(
            [
                [0, 11, 12, 31, 2, 0],
                [21, 22, 23, 41, 42, 43],
            ]
        )


def _messages(request_id: str) -> list[dict[str, object]]:
    return [{"role": "user", "content": request_id}]


class GeneratorMicrobatchingTest(unittest.TestCase):
    def test_default_single_request_path_does_not_start_batching(self) -> None:
        model = FakeChatModel()
        batcher = GenerationBatcher(model, max_batch_size=1, wait_ms=0)

        text, usage, metadata = batcher.generate(
            messages=_messages("one"),
            max_tokens=16,
            temperature=0.0,
            top_p=1.0,
        )

        self.assertEqual(text, "one")
        self.assertEqual(usage["total_tokens"], 3)
        self.assertEqual(model.direct_calls, [("one", 16, 0.0, 1.0)])
        self.assertEqual(model.batch_calls, [])
        self.assertEqual(
            metadata,
            {"enabled": False, "batched": False, "batch_size": 1},
        )

    def test_four_concurrent_compatible_greedy_requests_share_one_call(self) -> None:
        model = FakeChatModel()
        batcher = GenerationBatcher(model, max_batch_size=4, wait_ms=50)
        start = threading.Barrier(4)

        def issue(request_id: str):
            start.wait(timeout=2)
            return batcher.generate(
                messages=_messages(request_id),
                max_tokens=32,
                temperature=0.0,
                top_p=1.0,
            )

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(issue, str(index)) for index in range(4)]
            results = [future.result(timeout=3) for future in futures]

        self.assertEqual(len(model.batch_calls), 1)
        self.assertCountEqual(
            [item[0] for item in model.batch_calls[0]],
            ["0", "1", "2", "3"],
        )
        self.assertEqual(model.direct_calls, [])
        self.assertEqual([result[0] for result in results], ["0", "1", "2", "3"])
        for _text, _usage, metadata in results:
            self.assertEqual(
                metadata,
                {"enabled": True, "batched": True, "batch_size": 4},
            )

    def test_incompatible_decoding_parameters_are_not_mixed(self) -> None:
        model = FakeChatModel()
        batcher = GenerationBatcher(model, max_batch_size=4, wait_ms=30)
        start = threading.Barrier(2)

        def issue(request_id: str, max_tokens: int):
            start.wait(timeout=2)
            return batcher.generate(
                messages=_messages(request_id),
                max_tokens=max_tokens,
                temperature=0.0,
                top_p=1.0,
            )

        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(issue, "short", 8)
            second = executor.submit(issue, "long", 16)
            results = [first.result(timeout=3), second.result(timeout=3)]

        self.assertEqual(len(model.batch_calls), 2)
        self.assertCountEqual([call[0][1] for call in model.batch_calls], [8, 16])
        self.assertTrue(all(len(call) == 1 for call in model.batch_calls))
        self.assertTrue(all(result[2]["batched"] is False for result in results))

    def test_sampling_bypasses_batcher_to_preserve_rng_semantics(self) -> None:
        model = FakeChatModel()
        batcher = GenerationBatcher(model, max_batch_size=4, wait_ms=50)

        _text, _usage, metadata = batcher.generate(
            messages=_messages("sampled"),
            max_tokens=16,
            temperature=0.7,
            top_p=0.9,
        )

        self.assertEqual(model.direct_calls, [("sampled", 16, 0.7, 0.9)])
        self.assertEqual(model.batch_calls, [])
        self.assertEqual(
            metadata,
            {"enabled": True, "batched": False, "batch_size": 1},
        )

    def test_completion_usage_includes_eos_but_not_batch_padding(self) -> None:
        generated = torch.tensor([41, 42, 2, 0, 0])
        self.assertEqual(
            _completion_token_count(generated, pad_token_id=0, eos_token_id=2),
            3,
        )

    def test_model_batch_uses_real_prompt_and_completion_lengths(self) -> None:
        model = ChatModel.__new__(ChatModel)
        model.tokenizer = FakeTokenizer()
        model.model = FakeGenerator()
        model.device = torch.device("cpu")
        model.max_model_len = 32
        model.lock = threading.Lock()
        requests = [
            GenerationRequest(_messages("short"), 3, 0.0, 1.0),
            GenerationRequest(_messages("long"), 3, 0.0, 1.0),
        ]

        results = model.generate_batch(requests)

        self.assertFalse(model.model.kwargs["do_sample"])
        self.assertEqual(results[0][0], "31")
        self.assertEqual(
            results[0][1],
            {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
        )
        self.assertEqual(results[1][0], "41 42 43")
        self.assertEqual(
            results[1][1],
            {"prompt_tokens": 3, "completion_tokens": 3, "total_tokens": 6},
        )

    def test_cli_reads_batch_configuration_from_environment(self) -> None:
        with patch.dict(os.environ, {}, clear=True), patch.object(
            sys, "argv", ["server"]
        ):
            defaults = parse_args()
        with patch.dict(
            os.environ,
            {"MAX_BATCH_SIZE": "4", "BATCH_WAIT_MS": "7.5"},
            clear=False,
        ), patch.object(sys, "argv", ["server"]):
            args = parse_args()

        self.assertEqual(defaults.max_batch_size, 1)
        self.assertEqual(defaults.batch_wait_ms, 0.0)
        self.assertEqual(args.max_batch_size, 4)
        self.assertEqual(args.batch_wait_ms, 7.5)

    def test_models_endpoint_exposes_batch_configuration(self) -> None:
        model = FakeChatModel()
        batcher = GenerationBatcher(model, max_batch_size=4, wait_ms=6)
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(model, batcher))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(  # noqa: S310 - loopback test server
                f"http://127.0.0.1:{server.server_port}/v1/models",
                timeout=2,
            ) as response:
                payload = json.load(response)
            request = Request(  # noqa: S310 - loopback test server
                f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                data=json.dumps(
                    {
                        "messages": _messages("endpoint"),
                        "max_tokens": 8,
                        "temperature": 0.0,
                        "top_p": 1.0,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(request, timeout=2) as response:  # noqa: S310
                completion = json.load(response)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

        self.assertEqual(
            payload["data"][0]["batching"],
            {
                "enabled": True,
                "max_batch_size": 4,
                "batch_wait_ms": 6.0,
                "greedy_only": True,
            },
        )
        self.assertEqual(
            completion["batching"],
            {"enabled": True, "batched": False, "batch_size": 1},
        )
        self.assertEqual(completion["choices"][0]["message"]["content"], "endpoint")


if __name__ == "__main__":
    unittest.main()
