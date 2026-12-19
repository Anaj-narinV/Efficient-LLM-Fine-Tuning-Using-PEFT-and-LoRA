"""Shared prompt, tokenization, LoRA target, and collation helpers for the GPU worker."""

from __future__ import annotations

import random
import numpy as np
import torch

CHATML_END = "<|im_end|>"
PROMPT_TEMPLATES = ("alpaca", "chatml")


def build_prompt(instruction: str, input_text: str = "", template: str = "alpaca") -> str:
    if template not in PROMPT_TEMPLATES:
        raise ValueError(f"Unknown prompt template: {template!r}")
    instruction = instruction.strip()
    input_text = input_text.strip() if input_text else ""
    if template == "chatml":
        text = f"<|im_start|>user\n{instruction}"
        if input_text:
            text += f"\n\n{input_text}"
        text += f"\n{CHATML_END}\n<|im_start|>assistant\n"
        return text
    text = f"### Instruction:\n{instruction}"
    if input_text:
        text += f"\n\n### Input:\n{input_text}"
    text += "\n\n### Response:\n"
    return text


def format_full_text(
    instruction: str,
    input_text: str,
    response: str,
    eos_token: str,
    template: str = "alpaca",
) -> str:
    prompt = build_prompt(instruction, input_text, template=template)
    if template == "chatml":
        terminator = CHATML_END
        if eos_token and eos_token != CHATML_END:
            terminator += eos_token
        return prompt + response.strip() + terminator
    return prompt + response.strip() + (eos_token or "")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def default_target_modules(model_type: str) -> list[str]:
    lower = model_type.lower()
    if "gpt2" in lower:
        return ["c_attn", "c_proj"]
    if any(k in lower for k in ("llama", "mistral", "qwen", "gemma", "phi")):
        return [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    return ["q_proj", "v_proj"]


def ensure_pad_token(tokenizer):
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return tokenizer


def decode_generated(tokenizer, output_ids, prompt_length: int) -> str:
    return tokenizer.decode(output_ids[prompt_length:], skip_special_tokens=True).strip()


def make_collate_fn(tokenizer):
    pad_id = tokenizer.pad_token_id
    padding_side = tokenizer.padding_side or "right"

    def collate_fn(examples):
        max_len = max(len(e["input_ids"]) for e in examples)
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        for e in examples:
            pad_len = max_len - len(e["input_ids"])
            if padding_side == "right":
                batch["input_ids"].append(e["input_ids"] + [pad_id] * pad_len)
                batch["attention_mask"].append(e["attention_mask"] + [0] * pad_len)
                batch["labels"].append(e["labels"] + [-100] * pad_len)
            else:
                batch["input_ids"].append([pad_id] * pad_len + e["input_ids"])
                batch["attention_mask"].append([0] * pad_len + e["attention_mask"])
                batch["labels"].append([-100] * pad_len + e["labels"])
        return {k: torch.tensor(v, dtype=torch.long) for k, v in batch.items()}

    return collate_fn


def make_tokenize_fn(tokenizer, max_len: int, template: str = "alpaca"):
    def tokenize_fn(example):
        prompt = build_prompt(example["instruction"], example.get("input", ""), template=template)
        full_text = format_full_text(
            example["instruction"],
            example.get("input", ""),
            example["response"],
            tokenizer.eos_token or "",
            template=template,
        )
        prompt_ids = tokenizer(
            prompt, add_special_tokens=True, truncation=True, max_length=max_len
        )["input_ids"]
        full = tokenizer(
            full_text, add_special_tokens=True, truncation=True, max_length=max_len
        )
        n_prompt = min(len(prompt_ids), len(full["input_ids"]))
        full["labels"] = [-100] * n_prompt + full["input_ids"][n_prompt:]
        return full

    return tokenize_fn
