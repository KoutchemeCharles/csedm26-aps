"""Unsloth model loader.

Wraps ``FastLanguageModel.from_pretrained`` + optional chat template + LoRA
adapter attachment behind a single class so training experiments don't have
to stitch the calls together.
"""

from __future__ import annotations

from typing import Any


class UnslothModel:
    """Load an Unsloth model + tokenizer, optionally apply a chat template
    and attach LoRA adapters.

    Attributes set by ``load()``:
        model: the (optionally PEFT-wrapped) model
        tokenizer: the tokenizer, with padding configured
    """

    def __init__(
        self,
        model_name: str,
        max_seq_length: int = 4096,
        trust_remote_code: bool = True,
        dtype: Any = None,
        load_in_4bit: bool = False,
        chat_template: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.max_seq_length = max_seq_length
        self.trust_remote_code = trust_remote_code
        self.dtype = dtype
        self.load_in_4bit = load_in_4bit
        self.chat_template = chat_template
        self.model = None
        self.tokenizer = None

    def load(self) -> tuple[Any, Any]:
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=self.model_name,
            max_seq_length=self.max_seq_length,
            dtype=self.dtype,
            load_in_4bit=self.load_in_4bit,
            trust_remote_code=self.trust_remote_code,
        )
        tokenizer.padding_side = "right"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        if self.chat_template:
            from unsloth.chat_templates import get_chat_template
            tokenizer = get_chat_template(tokenizer, chat_template=self.chat_template)

        self.model = model
        self.tokenizer = tokenizer
        return model, tokenizer

    def attach_lora(
        self,
        r: int = 32,
        alpha: int = 32,
        dropout: float = 0.0,
        target_modules: list[str] | None = None,
        use_gradient_checkpointing: str | bool = "unsloth",
        random_state: int = 42,
    ) -> Any:
        if self.model is None:
            raise RuntimeError("Call load() before attach_lora().")

        from unsloth import FastLanguageModel

        if target_modules is None:
            target_modules = [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ]

        self.model = FastLanguageModel.get_peft_model(
            self.model,
            r=r,
            lora_alpha=alpha,
            lora_dropout=dropout,
            target_modules=target_modules,
            bias="none",
            use_gradient_checkpointing=use_gradient_checkpointing,
            random_state=random_state,
        )
        return self.model

    def save_merged(self, save_path: str, method: str = "merged_16bit") -> None:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model/tokenizer not loaded.")
        self.model.save_pretrained_merged(save_path, self.tokenizer, save_method=method)
