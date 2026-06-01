"""vLLM inference engine wrapper.

Wraps ``vllm.AsyncLLMEngine`` to submit all requests in a single shot and
stream completions back as they finish, with a live tqdm progress bar.

The engine is initialised lazily inside the async context on the first call
to ``batch_query``, which is required by the vLLM v1 engine whose background
tasks must be bound to a running event loop.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import uuid

from tqdm import tqdm
from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)


class VLLMEngine:
    """Async inference engine backed by vLLM.

    Parameters
    ----------
    model_name : str
        HuggingFace model identifier or local path.
    **kwargs
        Forwarded to ``vllm.AsyncEngineArgs`` (e.g. ``tensor_parallel_size``,
        ``gpu_memory_utilization``, ``max_model_len``).
    """

    def __init__(self, model_name: str, enable_thinking: bool = False, **kwargs):
        self.model_name = model_name
        self.enable_thinking = enable_thinking
        self.max_model_len = kwargs.get("max_model_len", 4096)
        self._engine_kwargs = dict(model=model_name, **kwargs)
        # Lazily created inside the async context (v1 engine requires a running loop)
        self._engine: AsyncLLMEngine | None = None
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

    # ── chat-template helpers ─────────────────────────────────────────────────

    def _render_prompt(
        self,
        messages: list[dict],
        tools: list[dict] | None,
        cfm: bool,
    ) -> str:
        """Apply the chat template for a single conversation."""
        kwargs: dict = {
            "tokenize": False,
            "add_generation_prompt": not cfm,
            "continue_final_message": cfm,
        }
        if tools is not None:
            kwargs["tools"] = tools
        if not self.enable_thinking:
            kwargs["enable_thinking"] = False
        return self.tokenizer.apply_chat_template(messages, **kwargs)

    @staticmethod
    def _normalize_tool_call_args(messages: list[dict]) -> list[dict]:
        """Return a deep copy of *messages* with any ``tool_calls`` arguments
        parsed from JSON strings to dicts.

        Some chat templates (e.g. Qwen3.5) iterate the ``arguments`` field with
        Jinja's ``|items`` filter, which requires a mapping. Our serialized
        conversations store ``arguments`` as a JSON-encoded string for
        cross-model compatibility, so we parse it just-in-time here.
        """
        out = copy.deepcopy(messages)
        for msg in out:
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        fn["arguments"] = json.loads(args)
                    except (ValueError, TypeError):
                        fn["arguments"] = {}
        return out

    def _prepare_prompts(
        self,
        messages_list: list[list[dict]],
        tools: list[dict] | None,
    ) -> list[str]:
        """Determine continue-final-message mode and render all prompts."""
        last_msg = messages_list[0][-1]
        if last_msg["role"] == "assistant" and not last_msg.get("content"):
            # Model's chat template cannot continue an empty assistant turn
            cfm = False
            messages_list = [conv[:-1] for conv in messages_list]
        else:
            cfm = last_msg["role"] == "assistant"

        messages_list = [self._normalize_tool_call_args(conv) for conv in messages_list]
        return [self._render_prompt(conv, tools, cfm) for conv in messages_list]

    # ── async core ────────────────────────────────────────────────────────────

    async def _generate_all(
        self,
        prompts: list[str],
        params: SamplingParams,
    ) -> list[str]:
        """Submit every prompt to the engine and collect results as they arrive."""
        # Initialise here so the engine's background tasks bind to this loop
        if self._engine is None:
            self._engine = AsyncLLMEngine.from_engine_args(
                AsyncEngineArgs(**self._engine_kwargs)
            )
        engine = self._engine

        results: list[str | None] = [None] * len(prompts)
        pbar = tqdm(total=len(prompts), desc="Generating", unit="sample")

        async def _one(idx: int, prompt: str) -> None:
            req_id = str(uuid.uuid4())
            final = None
            async for output in engine.generate(prompt, params, req_id):
                final = output
            results[idx] = final.outputs[0].text  # type: ignore[union-attr]
            pbar.update(1)

        await asyncio.gather(*[_one(i, p) for i, p in enumerate(prompts)])
        pbar.close()
        engine.shutdown()
        self._engine = None  # allow re-use in a fresh event loop if needed
        return results  # type: ignore[return-value]

    # ── public API ────────────────────────────────────────────────────────────

    def batch_query(
        self,
        messages: list[list[dict]],
        gen_kwargs: dict | None = None,
        tools: list[dict] | None = None,
    ) -> list[str]:
        """Run inference on all conversations; vLLM handles batching internally.

        All prompts are submitted at once.  A tqdm bar updates as each
        completion streams in, so progress is visible even for large batches.

        Parameters
        ----------
        messages : list[list[dict]]
            All conversations to run.
        gen_kwargs : dict, optional
            Sampling parameters (``temperature``, ``max_tokens``, etc.).
        tools : list[dict], optional
            Tool schemas to include in the chat template.

        Returns
        -------
        list[str]
            One generated text string per conversation, in input order.
        """
        gen_kwargs = gen_kwargs or {"temperature": 0.6, "max_tokens": 512}
        params = SamplingParams(**gen_kwargs)
        prompts = self._prepare_prompts(messages, tools)
        return asyncio.run(self._generate_all(prompts, params))
