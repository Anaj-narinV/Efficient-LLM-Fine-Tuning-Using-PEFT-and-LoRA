"""LoRA & 4-bit NF4 QLoRA fine-tuning pipeline (worker/train.py)."""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any, Callable

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from common import (
    default_target_modules,
    ensure_pad_token,
    make_collate_fn,
    make_tokenize_fn,
    set_seed,
)


class JobCancelledError(RuntimeError):
    """Raised when a training job is cancelled cooperatively."""


class WorkerTrainerCallback(TrainerCallback):
    def __init__(
        self,
        total_steps: int,
        cancel_event: threading.Event | None = None,
        on_step_log: Callable[[int, int, float], None] | None = None,
    ) -> None:
        self.total_steps = max(1, total_steps)
        self.cancel_event = cancel_event
        self.on_step_log = on_step_log

    def on_step_end(self, args, state, control, **kwargs):
        if self.cancel_event and self.cancel_event.is_set():
            control.should_training_stop = True
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        if self.cancel_event and self.cancel_event.is_set():
            control.should_training_stop = True
            return control
        if logs and "loss" in logs and self.on_step_log:
            self.on_step_log(int(state.global_step), self.total_steps, float(logs["loss"]))
        return control


def run_lora_training(
    *,
    model_id: str,
    train_tasks: list[dict[str, Any]],
    test_tasks: list[dict[str, Any]],
    output_dir: Path,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    lr: float = 2e-4,
    epochs: int = 3,
    batch_size: int = 2,
    max_seq_length: int = 1024,
    grad_accum: int = 8,
    precision: str = "bf16",
    quantization: str = "4bit-nf4",
    prompt_template: str = "chatml",
    seed: int = 42,
    cancel_event: threading.Event | None = None,
    on_log: Callable[[str], None] | None = None,
    on_step_loss: Callable[[int, int, float], None] | None = None,
) -> dict[str, Any]:
    """Run real PEFT LoRA / QLoRA SFT training and return saved paths + metadata."""

    def log(msg: str) -> None:
        if on_log:
            on_log(msg)

    set_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    log(f"Loading tokenizer and base model: {model_id}")
    tokenizer = ensure_pad_token(AutoTokenizer.from_pretrained(model_id, trust_remote_code=True))
    tokenizer.padding_side = "right"

    has_cuda = torch.cuda.is_available()
    if precision == "bf16" and has_cuda:
        dtype = torch.bfloat16
    elif precision == "fp16" and has_cuda:
        dtype = torch.float16
    else:
        dtype = torch.float32

    model_kwargs: dict[str, Any] = {"trust_remote_code": True, "torch_dtype": dtype}
    prep_kbit = False

    if has_cuda:
        model_kwargs["device_map"] = "auto"
        if quantization == "4bit-nf4":
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
            prep_kbit = True
            log("Configured 4-bit NF4 double-quantization (QLoRA).")
        elif quantization == "8bit":
            model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            prep_kbit = True
            log("Configured 8-bit quantization.")
    elif quantization in ("4bit-nf4", "8bit"):
        log("WARNING: CUDA GPU not detected; falling back to full precision CPU training.")

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    if prep_kbit:
        model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False

    target_modules = default_target_modules(getattr(model.config, "model_type", ""))
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        target_modules=target_modules,
    )
    model = get_peft_model(model, peft_config)

    trainable_params, total_params = model.get_nb_trainable_parameters()
    log(
        f"Attached LoRA adapter (r={lora_r}, alpha={lora_alpha}, targets={target_modules}) — "
        f"trainable params: {trainable_params:,} / {total_params:,} "
        f"({100 * trainable_params / max(1, total_params):.2f}%)"
    )

    tokenize_fn = make_tokenize_fn(tokenizer, max_seq_length, template=prompt_template)
    train_ds = Dataset.from_list(train_tasks).map(
        tokenize_fn, remove_columns=list(train_tasks[0].keys())
    )
    eval_ds = (
        Dataset.from_list(test_tasks).map(
            tokenize_fn, remove_columns=list(test_tasks[0].keys())
        )
        if test_tasks
        else None
    )

    total_steps = max(
        1, math.ceil((epochs * len(train_ds)) / max(1, batch_size * grad_accum))
    )
    warmup_steps = max(1, int(0.05 * total_steps))

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        optim="adamw_torch",
        weight_decay=0.01,
        logging_steps=1,
        save_strategy="epoch",
        save_total_limit=2,
        seed=seed,
        bf16=precision == "bf16" and has_cuda,
        fp16=precision == "fp16" and has_cuda,
        gradient_checkpointing=has_cuda,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=make_collate_fn(tokenizer),
        callbacks=[
            WorkerTrainerCallback(
                total_steps=total_steps,
                cancel_event=cancel_event,
                on_step_log=on_step_loss,
            )
        ],
    )

    log(f"Starting LoRA training for {epochs} epoch(s) ({total_steps} optimizer steps)...")
    trainer.train()

    if cancel_event and cancel_event.is_set():
        raise JobCancelledError("Training cancelled by user request.")

    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    run_cfg = {
        "model_id": model_id,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "lr": lr,
        "epochs": epochs,
        "batch_size": batch_size,
        "max_seq_length": max_seq_length,
        "grad_accum": grad_accum,
        "precision": precision,
        "quantization": quantization,
        "prompt_template": prompt_template,
        "trainable_params": trainable_params,
        "total_params": total_params,
    }
    (output_dir / "training_config.json").write_text(
        json.dumps(run_cfg, indent=2), encoding="utf-8"
    )
    log(f"Saved LoRA adapter and tokenizer to {output_dir}.")
    return run_cfg
