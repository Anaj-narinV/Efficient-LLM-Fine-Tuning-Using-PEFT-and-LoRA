"""Inference module for base and LoRA-tuned models on the GPU worker."""

from __future__ import annotations

import gc
import json
import threading
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from common import CHATML_END, build_prompt, decode_generated, ensure_pad_token

_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, str | None], tuple[Any, Any]] = {}


class AdapterValidationError(ValueError):
    """Raised when a requested LoRA adapter directory is missing, incomplete, or mismatched."""

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


def validate_adapter_dir(adapter_dir: str, expected_model_id: str) -> Path:
    """Verify adapter_dir exists, contains adapter weights + config, and matches expected_model_id."""
    candidate = Path(adapter_dir)
    if not candidate.exists():
        repo_root_candidate = Path(__file__).resolve().parent.parent / adapter_dir
        if repo_root_candidate.exists():
            candidate = repo_root_candidate
    if not candidate.exists() or not candidate.is_dir():
        raise AdapterValidationError(
            f"LoRA adapter directory not found on worker: {adapter_dir}",
            status_code=404,
        )

    config_path = candidate / "adapter_config.json"
    has_weights = (candidate / "adapter_model.safetensors").exists() or (
        candidate / "adapter_model.bin"
    ).exists()
    if not config_path.exists() or not has_weights:
        raise AdapterValidationError(
            f"Incomplete LoRA adapter in '{adapter_dir}': missing adapter_config.json or adapter_model weights.",
            status_code=422,
        )

    try:
        adapter_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise AdapterValidationError(
            f"Could not parse adapter_config.json in '{adapter_dir}': {exc}",
            status_code=422,
        ) from exc

    base_name = adapter_cfg.get("base_model_name_or_path")
    if isinstance(base_name, str) and base_name.strip():
        if base_name.strip() != expected_model_id.strip():
            raise AdapterValidationError(
                f"Adapter base model mismatch: adapter '{adapter_dir}' was trained on "
                f"'{base_name.strip()}', not '{expected_model_id.strip()}'.",
                status_code=422,
            )

    return candidate


def _resolve_compute_dtype(has_cuda: bool) -> torch.dtype:
    if not has_cuda:
        return torch.float32
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _load_tokenizer(model_id: str, adapter_dir: str | None):
    source = model_id
    if adapter_dir:
        ad_path = Path(adapter_dir)
        if (ad_path / "tokenizer_config.json").exists() or (ad_path / "tokenizer.json").exists():
            source = str(ad_path)
    tokenizer = ensure_pad_token(AutoTokenizer.from_pretrained(source, trust_remote_code=True))
    return tokenizer


def _resolve_eos_token_ids(tokenizer, prompt_template: str) -> int | list[int] | None:
    ids: list[int] = []
    if isinstance(tokenizer.eos_token_id, int):
        ids.append(tokenizer.eos_token_id)
    elif isinstance(tokenizer.eos_token_id, (list, tuple)):
        ids.extend(int(i) for i in tokenizer.eos_token_id if isinstance(i, int))

    if prompt_template == "chatml":
        im_end_id = tokenizer.convert_tokens_to_ids(CHATML_END)
        if (
            isinstance(im_end_id, int)
            and im_end_id >= 0
            and im_end_id != tokenizer.unk_token_id
            and im_end_id not in ids
        ):
            ids.append(im_end_id)

    if not ids:
        return None
    return ids[0] if len(ids) == 1 else ids


def _load_model_and_tokenizer(model_id: str, adapter_dir: str | None):
    key = (model_id, adapter_dir)
    with _CACHE_LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]

    if adapter_dir:
        validate_adapter_dir(adapter_dir, model_id)

    tokenizer = _load_tokenizer(model_id, adapter_dir)
    has_cuda = torch.cuda.is_available()
    dtype = _resolve_compute_dtype(has_cuda)
    kwargs: dict[str, Any] = {"trust_remote_code": True, "torch_dtype": dtype}
    if has_cuda:
        kwargs["device_map"] = "auto"
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if adapter_dir:
        model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()

    with _CACHE_LOCK:
        if len(_MODEL_CACHE) >= 2:
            _MODEL_CACHE.clear()
            gc.collect()
            if has_cuda:
                torch.cuda.empty_cache()
        _MODEL_CACHE[key] = (model, tokenizer)
    return model, tokenizer


def _build_gen_kwargs(
    *,
    tokenizer,
    prompt_template: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
) -> dict[str, Any]:
    eos_token_id = _resolve_eos_token_ids(tokenizer, prompt_template)
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
        "repetition_penalty": repetition_penalty,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if eos_token_id is not None:
        gen_kwargs["eos_token_id"] = eos_token_id
    if temperature > 0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p
    return gen_kwargs


@torch.no_grad()
def generate_reply(
    *,
    model_id: str,
    adapter_dir: str | None,
    instruction: str,
    prompt_template: str = "chatml",
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
) -> str:
    model, tokenizer = _load_model_and_tokenizer(model_id, adapter_dir)
    prompt = build_prompt(instruction, template=prompt_template)
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
    prompt_length = inputs["input_ids"].shape[1]

    gen_kwargs = _build_gen_kwargs(
        tokenizer=tokenizer,
        prompt_template=prompt_template,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
    )
    out = model.generate(**inputs, **gen_kwargs)
    return decode_generated(tokenizer, out[0], prompt_length)


@torch.no_grad()
def generate_comparison(
    *,
    model_id: str,
    adapter_dir: str | None,
    instruction: str,
    prompt_template: str = "chatml",
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    compare_base: bool = True,
    seed: int = 42,
) -> tuple[str, str | None]:
    """Generate tuned and optional base responses using the exact same prompt, tokenizer, and params."""
    model, tokenizer = _load_model_and_tokenizer(model_id, adapter_dir)
    prompt = build_prompt(instruction, template=prompt_template)
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
    prompt_length = inputs["input_ids"].shape[1]

    gen_kwargs = _build_gen_kwargs(
        tokenizer=tokenizer,
        prompt_template=prompt_template,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
    )

    def _run(use_seed: int) -> str:
        if temperature > 0:
            torch.manual_seed(use_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(use_seed)
        out = model.generate(**inputs, **gen_kwargs)
        return decode_generated(tokenizer, out[0], prompt_length)

    if not adapter_dir:
        base_text = _run(seed)
        return base_text, base_text if compare_base else None

    tuned_text = _run(seed)
    base_text: str | None = None
    if compare_base:
        with model.disable_adapter():
            base_text = _run(seed)

    return tuned_text, base_text
