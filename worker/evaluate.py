"""Held-out evaluation (base vs. LoRA-tuned NLL, perplexity, and ROUGE) for worker."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from common import build_prompt, decode_generated, ensure_pad_token, make_tokenize_fn
from rouge import mean_rouge, score_rouge, summarization_subset


@torch.no_grad()
def heldout_loss(
    model,
    tokenizer,
    test_tasks: list[dict[str, Any]],
    max_len: int,
    template: str = "chatml",
) -> tuple[float, float]:
    tokenize = make_tokenize_fn(tokenizer, max_len, template=template)
    total_nll, total_tokens = 0.0, 0
    model.eval()
    device = next(model.parameters()).device
    for ex in test_tasks:
        tok = tokenize(
            {
                "instruction": ex["instruction"],
                "input": ex.get("input", ""),
                "response": ex["response"],
            }
        )
        input_ids = torch.tensor([tok["input_ids"]], device=device)
        labels = torch.tensor([tok["labels"]], device=device)
        out = model(input_ids=input_ids, labels=labels)
        n_tokens = int((labels != -100).sum().item())
        if n_tokens > 0:
            total_nll += float(out.loss.item()) * n_tokens
            total_tokens += n_tokens
    mean_nll = total_nll / max(total_tokens, 1)
    return round(mean_nll, 4), round(math.exp(min(mean_nll, 20.0)), 2)


@torch.no_grad()
def _generate_greedy(model, tokenizer, prompt: str, max_new_tokens: int = 128) -> str:
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_length = inputs["input_ids"].shape[1]
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    return decode_generated(tokenizer, out[0], prompt_length)


def evaluate_adapter(
    *,
    model_id: str,
    adapter_dir: Path,
    test_tasks: list[dict[str, Any]],
    max_seq_length: int = 1024,
    prompt_template: str = "chatml",
    precision: str = "bf16",
    quantization: str = "4bit-nf4",
) -> dict[str, Any]:
    """Compute base vs. tuned held-out perplexity and ROUGE on summarization subset."""
    if not test_tasks:
        return {}

    tokenizer = ensure_pad_token(
        AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    )
    tokenizer.padding_side = "right"
    has_cuda = torch.cuda.is_available()
    dtype = (
        torch.bfloat16
        if precision == "bf16" and has_cuda
        else torch.float16
        if precision == "fp16" and has_cuda
        else torch.float32
    )

    def _load_base():
        kwargs: dict[str, Any] = {"trust_remote_code": True, "torch_dtype": dtype}
        if has_cuda:
            kwargs["device_map"] = "auto"
            if quantization == "4bit-nf4":
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=dtype,
                )
        return AutoModelForCausalLM.from_pretrained(model_id, **kwargs)

    base_model = _load_base()
    base_nll, base_ppl = heldout_loss(
        base_model, tokenizer, test_tasks, max_seq_length, template=prompt_template
    )

    tuned_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    tuned_nll, tuned_ppl = heldout_loss(
        tuned_model, tokenizer, test_tasks, max_seq_length, template=prompt_template
    )

    metrics: dict[str, Any] = {
        "baseNll": base_nll,
        "basePpl": base_ppl,
        "tunedNll": tuned_nll,
        "tunedPpl": tuned_ppl,
    }

    summary_tasks = summarization_subset(test_tasks)
    if summary_tasks:
        tuned_scores = []
        for ex in summary_tasks:
            prompt = build_prompt(
                ex["instruction"], ex.get("input", ""), template=prompt_template
            )
            gen = _generate_greedy(tuned_model, tokenizer, prompt)
            tuned_scores.append(score_rouge(gen, ex["response"]))
        mean_scores = mean_rouge(tuned_scores)
        if mean_scores:
            metrics["rouge1"] = round(mean_scores["rouge1"]["f1"], 4)
            metrics["rouge2"] = round(mean_scores["rouge2"]["f1"], 4)
            metrics["rougeL"] = round(mean_scores["rougeL"]["f1"], 4)

    return metrics
