"""SFT training experiment (Unsloth + TRL SFTTrainer)."""

from __future__ import annotations

from src.Experiment import Experiment
from src.utils.files import create_dir
from src.model.UnslothModel import UnslothModel


def _supports_bf16() -> bool:
    import torch
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major >= 8


class SFTExperiment(Experiment):
    """Supervised fine-tuning with LoRA via Unsloth.

    Config shape:
    - ``model.name`` (str), ``model.train_kwargs`` (chat_template, instruction_part,
      response_part), ``model.vllm_kwargs.trust_remote_code``
    - ``task`` (lora, epochs, per_device_train_batch_size, gradient_accumulation_steps,
      learning_rate, lr_scheduler_type, warmup_ratio, max_grad_norm, logging_steps,
      save_steps, eval_strategy, max_length, max_seq_length, use_gradient_checkpointing)
    - ``dataset``: list; first ``path`` is the training CSV
    """

    def run(self) -> None:
        cfg = self.config
        model_cfg = cfg.model
        task_cfg = cfg.task
        lora_cfg = task_cfg.get("lora", {})
        train_kw = model_cfg.get("train_kwargs", {})
        datasets = cfg.get("dataset", [])
        dataset_path = datasets[0].get("path", "") if datasets else ""

        max_seq_length = task_cfg.get(
            "max_seq_length",
            task_cfg.get(
                "max_length",
                model_cfg.get("vllm_kwargs", {}).get("max_model_len", 4096),
            ),
        )
        trust_remote_code = model_cfg.get("vllm_kwargs", {}).get("trust_remote_code", True)
        max_length = task_cfg.get("max_length", 4096)
        use_gradient_checkpointing = task_cfg.get("use_gradient_checkpointing", "unsloth")
        chat_template = train_kw.get("chat_template", None)
        instruction_part = train_kw.get("instruction_part", "<|im_start|>user\n")
        response_part = train_kw.get("response_part", "<|im_start|>assistant\n")
        save_dir_model = self.save_dir / "model"

        import torch
        load_dtype = torch.bfloat16 if _supports_bf16() else torch.float16
        unsloth_model = UnslothModel(
            model_name=model_cfg.name,
            max_seq_length=max_seq_length,
            trust_remote_code=trust_remote_code,
            dtype=load_dtype,
            chat_template=chat_template,
        )
        model, tokenizer = unsloth_model.load()
        if chat_template:
            self.logger.info("Applied Unsloth chat template: %s", chat_template)

        from src.data.sft_dataset import (
            load_csvs,
            make_sft_dataset,
            split_train_val_by_student,
        )
        val_ratio = float(task_cfg.get("val_ratio", 0.0))
        eval_dataset = None
        if val_ratio > 0.0:
            full_df = load_csvs([dataset_path])
            train_df, val_df = split_train_val_by_student(
                full_df, val_ratio=val_ratio, seed=self.seed,
            )
            train_dataset = make_sft_dataset(
                df=train_df, tokenizer=tokenizer, max_length=max_length,
            )
            eval_dataset = make_sft_dataset(
                df=val_df, tokenizer=tokenizer, max_length=max_length,
            )
            self.logger.info(
                "Train examples: %d | Val examples: %d",
                len(train_dataset), len(eval_dataset),
            )
        else:
            train_dataset = make_sft_dataset(
                csv_paths=[dataset_path],
                tokenizer=tokenizer,
                max_length=max_length,
            )
            self.logger.info("Train examples: %d", len(train_dataset))

        model = unsloth_model.attach_lora(
            r=lora_cfg.get("r", 32),
            alpha=lora_cfg.get("alpha", 32),
            dropout=lora_cfg.get("dropout", 0.0),
            target_modules=lora_cfg.get("target_modules", None),
            use_gradient_checkpointing=use_gradient_checkpointing,
            random_state=self.seed,
        )

        from trl import SFTConfig, SFTTrainer
        bf16 = _supports_bf16()
        fp16 = not bf16
        default_eval_strategy = "steps" if eval_dataset is not None else "no"
        eval_strategy = task_cfg.get("eval_strategy", default_eval_strategy)
        train_args = SFTConfig(
            output_dir=str(self.save_dir / "checkpoints"),
            run_name=self.name,
            dataset_text_field="text",
            max_seq_length=max_seq_length,
            packing=True,
            num_train_epochs=task_cfg.get("epochs", 3),
            per_device_train_batch_size=task_cfg.get("per_device_train_batch_size", 1),
            per_device_eval_batch_size=task_cfg.get(
                "per_device_eval_batch_size",
                task_cfg.get("per_device_train_batch_size", 1),
            ),
            gradient_accumulation_steps=task_cfg.get("gradient_accumulation_steps", 16),
            learning_rate=task_cfg.get("learning_rate", 2e-4),
            lr_scheduler_type=task_cfg.get("lr_scheduler_type", "cosine"),
            warmup_ratio=task_cfg.get("warmup_ratio", 0.1),
            max_grad_norm=task_cfg.get("max_grad_norm", 1.0),
            seed=self.seed,
            bf16=bf16, fp16=fp16,
            eval_strategy=eval_strategy,
            eval_steps=task_cfg.get("eval_steps", task_cfg.get("save_steps", 0.1)),
            logging_steps=task_cfg.get("logging_steps", 10),
            save_steps=task_cfg.get("save_steps", 0.1),
            save_total_limit=2,
            load_best_model_at_end=(eval_strategy != "no"),
            report_to="none",
            push_to_hub=False,
            **({"max_steps": 10} if self.test_run else {}),
        )

        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            args=train_args,
        )

        from unsloth.chat_templates import train_on_responses_only
        trainer = train_on_responses_only(
            trainer,
            instruction_part=instruction_part,
            response_part=response_part,
        )

        self.logger.info("Starting training...")
        trainer.train()
        self.logger.info("Training complete.")

        if self.test_run:
            self.logger.info("Test run — skipping model save.")
            return

        create_dir(save_dir_model)
        self.logger.info("Saving merged model to %s", save_dir_model)
        unsloth_model.save_merged(str(save_dir_model))
        self.logger.info("Done. Inference: python scripts/run.py --config <...> (model=%s)", save_dir_model)
