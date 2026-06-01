"""vLLM inference / evaluation experiment.

Loads a serialized CSV, cuts each conversation at assistant turns, runs vLLM
to continue the turn, and writes one JSONL record per sample with the parsed
tool call vs. ground truth.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.Experiment import Experiment
from src.data.inference_dataset import build_samples
from src.data.serialization.tools import TOOL_SCHEMAS
from src.data.tool_parser import parse_tool_call_from_text
from src.model.vllm_engine import VLLMEngine


class InferenceExperiment(Experiment):
    """Config shape:
    - ``model``: name, vllm_kwargs (max_model_len, gpu_memory_utilization, ...),
      gen_kwargs (temperature, max_tokens, top_p, top_k, repetition_penalty),
      chat_kwargs (enable_thinking), tool_call_format
    - ``dataset``: list of {path: ...} — first path is used
    - ``task``: mode ("random"|"all"|"bin"), n_samples, bin_size, batch_size
    """

    def __init__(self, config, test_run=False, lazy_load=False):
        super().__init__(config, test_run, lazy_load)
        if not lazy_load:
            self._load_dataset()
            self._load_engine()

    def _load_dataset(self) -> None:
        datasets = self.config.get("dataset", [])
        if isinstance(datasets, list) and datasets:
            self.dataset_path = datasets[0].get("path", "")
        else:
            self.dataset_path = ""

        task = self.config.task
        self.mode = task.get("mode", "random")
        self.n_samples = task.get("n_samples", 50)
        self.bin_size = task.get("bin_size", 5)

        self.logger.info("Loading dataset from %s", self.dataset_path)
        self.df = pd.read_csv(self.dataset_path)
        self.logger.info("Loaded %d conversations", len(self.df))

        self.samples = build_samples(
            self.df,
            n=self.n_samples,
            seed=self.seed,
            mode=self.mode,
            bin_size=self.bin_size,
        )
        self.logger.info("Built %d inference samples", len(self.samples))

    def _load_engine(self) -> None:
        model_cfg = self.config.model
        vllm_kwargs = model_cfg.get("vllm_kwargs", {}).toDict() \
            if hasattr(model_cfg.get("vllm_kwargs", {}), "toDict") \
            else dict(model_cfg.get("vllm_kwargs", {}))
        chat_kwargs = model_cfg.get("chat_kwargs", {})

        self.max_model_len = vllm_kwargs.get("max_model_len", 4096)
        self.tool_call_format = model_cfg.get("tool_call_format", "auto")

        self.logger.info("Initialising vLLM with model %s", model_cfg.name)
        self.engine = VLLMEngine(
            model_cfg.name,
            enable_thinking=chat_kwargs.get("enable_thinking", False),
            **vllm_kwargs,
        )

        def _to_dict(d):
            if hasattr(d, "toDict"):
                return d.toDict()
            return dict(d) if d else {}

        model_gen = _to_dict(model_cfg.get("gen_kwargs", {}))
        task_gen = _to_dict(self.config.task.get("gen_kwargs", {}))
        self.gen_kwargs = {**model_gen, **task_gen}
        self.gen_kwargs.setdefault("max_tokens", 512)
        self.gen_kwargs.setdefault("temperature", 0.6)

    def run(self) -> None:
        max_prompt_tokens = self.max_model_len - self.gen_kwargs["max_tokens"]
        filtered = []
        for s in self.samples:
            prompt_text = json.dumps(s["prefix"])
            n_tok = len(self.engine.tokenizer.encode(prompt_text, add_special_tokens=False))
            if n_tok <= max_prompt_tokens:
                filtered.append(s)
            else:
                self.logger.warning(
                    "Skipping sample (student=%s, exercise=%s): prompt %d > limit %d",
                    s["student_id"], s["exercise_id"], n_tok, max_prompt_tokens,
                )
        if len(filtered) < len(self.samples):
            self.logger.info(
                "Filtered %d/%d samples due to context length",
                len(self.samples) - len(filtered), len(self.samples),
            )
        self.samples = filtered

        output_path = self.save_dir / "inference.jsonl"

        self.logger.info("Running inference on %d samples", len(self.samples))
        prefixes = [s["prefix"] for s in self.samples]
        order = sorted(
            range(len(prefixes)),
            key=lambda i: len(json.dumps(prefixes[i])),
            reverse=True,
        )
        sorted_prefixes = [prefixes[i] for i in order]
        sorted_outputs = self.engine.batch_query(
            sorted_prefixes, gen_kwargs=self.gen_kwargs, tools=TOOL_SCHEMAS
        )
        outputs = [None] * len(prefixes)
        for pos, original_idx in enumerate(order):
            outputs[original_idx] = sorted_outputs[pos]

        results = []
        for sample, generated_text in zip(self.samples, outputs):
            gt = sample["ground_truth"]
            gt_tool = gt.get("tool_calls", [{}])[0].get("function", {})
            r = {
                "student_id": sample["student_id"],
                "exercise_id": sample["exercise_id"],
                "cut_msg_idx": sample["cut_msg_idx"],
                "num_assistant_turns": sample["num_assistant_turns"],
                "ground_truth_tool": gt_tool.get("name", ""),
                "ground_truth_args": gt_tool.get("arguments", "{}"),
                "generated_text": generated_text,
                "parsed_tool_call": parse_tool_call_from_text(
                    generated_text, self.tool_call_format
                ),
            }
            if "step_idx" in sample:
                r["step_idx"] = sample["step_idx"]
                r["total_steps"] = sample["total_steps"]
            results.append(r)

        with open(output_path, "w") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        self.logger.info("Saved %d results to %s", len(results), output_path)

        n_parsed = sum(1 for r in results if r["parsed_tool_call"] is not None)
        n_name_match = sum(
            1 for r in results
            if r["parsed_tool_call"] is not None
            and r["parsed_tool_call"].get("name") == r["ground_truth_tool"]
        )
        self.logger.info(
            "Summary: %d/%d parsed, %d/%d matched ground-truth tool name",
            n_parsed, len(results), n_name_match, len(results),
        )
