import base64
import importlib.metadata
import json
import platform
import random
from pathlib import Path

import numpy as np
import torch

from src.masking import XGrammarMasker
from src.metrics import nucleus_mask, step_grid, temperature_distribution
from src.tagger import field_path, tag_prefix


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def environment_header() -> dict:
    packages = {}
    for name in ["torch", "transformers", "xgrammar", "outlines", "numpy"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None

    gpu = None
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "cuda": torch.version.cuda,
        "gpu": gpu,
    }


def pack_mask(mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(dtype=torch.bool, device="cpu")
    padding = (-mask.numel()) % 32
    if padding:
        mask = torch.nn.functional.pad(mask, (0, padding))
    bits = mask.reshape(-1, 32).to(torch.int64)
    weights = 1 << torch.arange(32, dtype=torch.int64)
    return (bits * weights).sum(dim=1).to(torch.int32)


def encode_bitmask(bitmask: torch.Tensor) -> str:
    raw = bitmask.detach().cpu().numpy().astype("<i4", copy=False).tobytes()
    return base64.b64encode(raw).decode("ascii")


def _sample_token(
    logits: torch.Tensor,
    allowed: torch.Tensor | None,
    temperature: float,
    top_p: float,
    generator: torch.Generator,
) -> int:
    probabilities = temperature_distribution(logits, temperature, allowed)
    if top_p < 1.0:
        probabilities = probabilities * nucleus_mask(probabilities, top_p)
        probabilities = probabilities / probabilities.sum()
    return int(torch.multinomial(probabilities, 1, generator=generator))


def _topk_coverage(
    logits: torch.Tensor,
    allowed: torch.Tensor,
    top_ids: torch.Tensor,
    temperatures: list[float],
) -> dict:
    coverage = {}
    all_allowed = bool(allowed.all())
    for temperature in temperatures:
        free = temperature_distribution(logits, temperature)
        constrained = (
            free
            if all_allowed
            else temperature_distribution(logits, temperature, allowed)
        )
        free_coverage = float(free[top_ids].sum())
        constrained_coverage = float(constrained[top_ids].sum())
        coverage[str(temperature)] = {
            "free": free_coverage,
            "constrained": constrained_coverage,
            "free_tail": max(0.0, 1.0 - free_coverage),
            "constrained_tail": max(0.0, 1.0 - constrained_coverage),
        }
    return coverage


def _step_record(
    *,
    run_id: str,
    step: int,
    logits: torch.Tensor,
    allowed: torch.Tensor,
    sampled_id: int,
    sampled_text: str,
    grammar_position: str,
    field: str,
    temperatures: list[float],
    top_ps: list[float],
    top_count: int,
) -> dict:
    count = min(top_count, logits.numel())
    top_logits, top_ids = torch.topk(logits, count)
    packed = pack_mask(allowed)
    grid = step_grid(logits, allowed, temperatures, top_ps)
    return {
        "record_type": "step",
        "run_id": run_id,
        "step": step,
        "sampled_id": sampled_id,
        "sampled_text": sampled_text,
        "grammar_position": grammar_position,
        "field_path": field,
        "n_allowed": int(allowed.sum()),
        "Z_t": grid[0]["Z_t"],
        "vocab_size": logits.numel(),
        "top_logit_ids": top_ids.tolist(),
        "top_logits": top_logits.tolist(),
        "mask_b64": encode_bitmask(packed),
        "topk_coverage": _topk_coverage(logits, allowed, top_ids, temperatures),
        "grid": grid,
    }


def _model_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch cannot see a GPU")
    return requested


def _model_dtype(name: str, device: str) -> torch.dtype:
    if device == "cpu":
        return torch.float32
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[name]


def load_model(model_config: dict):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = model_config["name"]
    device = _model_device(model_config.get("device", "auto"))
    dtype = _model_dtype(model_config.get("dtype", "float16"), device)
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    model.to(device)
    model.eval()
    return model, tokenizer, device


def _prompt_text(
    tokenizer,
    prompt: str,
    schema: dict,
    *,
    include_schema: bool = True,
) -> str:
    request = prompt
    if include_schema:
        request += "\n\nReturn only JSON matching this schema:\n" + json.dumps(
            schema,
            indent=2,
        )
    messages = [
        {"role": "system", "content": "Answer with the requested JSON object."},
        {"role": "user", "content": request},
    ]
    if tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return messages[0]["content"] + "\n\n" + messages[1]["content"] + "\n"


@torch.inference_mode()
def capture_generation(
    model,
    tokenizer,
    prompt: str,
    schema: dict,
    schema_name: str,
    config: dict,
    *,
    constrained: bool,
    run_id: str,
    include_schema: bool = True,
) -> list[dict]:
    device = next(model.parameters()).device
    text = _prompt_text(
        tokenizer,
        prompt,
        schema,
        include_schema=include_schema,
    )
    encoded = tokenizer(text, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    vocab_size = model.config.vocab_size
    masker = XGrammarMasker(tokenizer, vocab_size, schema) if constrained else None
    generator = torch.Generator(device="cpu").manual_seed(config["seed"])
    reference = config["reference_sampling"]
    generated_ids = []
    records = [
        {
            "record_type": "generation_start",
            "run_id": run_id,
            "schema": schema_name,
            "prompt": prompt,
            "model": model.config.name_or_path,
            "condition": "constrained" if constrained else "free",
            "schema_in_prompt": include_schema,
            "prompt_tokens": int(input_ids.shape[1]),
            "seed": config["seed"],
        }
    ]
    past = None
    model_input = input_ids

    for step in range(config["max_new_tokens"]):
        output = model(
            input_ids=model_input,
            attention_mask=attention_mask,
            past_key_values=past,
            use_cache=True,
        )
        past = output.past_key_values
        logits = output.logits[0, -1].detach().to("cpu", dtype=torch.float32)
        allowed = (
            masker.allowed_mask()
            if masker
            else torch.ones(vocab_size, dtype=torch.bool)
        )
        prefix = tokenizer.decode(generated_ids, skip_special_tokens=True)
        token_id = _sample_token(
            logits,
            allowed,
            reference["temperature"],
            reference["top_p"],
            generator,
        )
        token_text = tokenizer.decode([token_id], skip_special_tokens=False)
        position = tag_prefix(prefix, schema) if constrained else "unconstrained"
        records.append(
            _step_record(
                run_id=run_id,
                step=step,
                logits=logits,
                allowed=allowed,
                sampled_id=token_id,
                sampled_text=token_text,
                grammar_position=position,
                field=field_path(prefix),
                temperatures=config["temperatures"],
                top_ps=config["top_p"],
                top_count=config["top_logits"],
            )
        )

        generated_ids.append(token_id)
        if masker:
            masker.accept(token_id)
        if token_id == tokenizer.eos_token_id:
            break

        model_input = torch.tensor([[token_id]], device=device)
        attention_mask = torch.cat(
            [
                attention_mask,
                torch.ones((1, 1), dtype=attention_mask.dtype, device=device),
            ],
            dim=1,
        )

    records.append(
        {
            "record_type": "generation_end",
            "run_id": run_id,
            "output": tokenizer.decode(generated_ids, skip_special_tokens=True),
            "token_ids": generated_ids,
            "finished": bool(masker.is_finished())
            if masker
            else token_id == tokenizer.eos_token_id,
        }
    )
    return records


@torch.inference_mode()
def generate_output(
    model,
    tokenizer,
    prompt: str,
    schema: dict,
    *,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    seed: int,
    masker=None,
) -> tuple[str, list[int]]:
    device = next(model.parameters()).device
    text = _prompt_text(tokenizer, prompt, schema)
    encoded = tokenizer(text, return_tensors="pt")
    model_input = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    generated_ids = []
    past = None
    if masker:
        masker.reset()

    for _ in range(max_new_tokens):
        output = model(
            input_ids=model_input,
            attention_mask=attention_mask,
            past_key_values=past,
            use_cache=True,
        )
        past = output.past_key_values
        logits = output.logits[0, -1].detach().to(device=device, dtype=torch.float32)
        allowed = (
            masker.allowed_mask().to(device)
            if masker
            else torch.ones(logits.numel(), dtype=torch.bool, device=device)
        )
        token_id = _sample_token(logits, allowed, temperature, top_p, generator)
        generated_ids.append(token_id)
        if masker:
            masker.accept(token_id)
        if token_id == tokenizer.eos_token_id:
            break

        model_input = torch.tensor([[token_id]], device=device)
        attention_mask = torch.cat(
            [
                attention_mask,
                torch.ones((1, 1), dtype=attention_mask.dtype, device=device),
            ],
            dim=1,
        )

    return tokenizer.decode(generated_ids, skip_special_tokens=True), generated_ids


@torch.inference_mode()
def generate_output_batch(
    model,
    tokenizer,
    prompt: str,
    schema: dict,
    *,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    seeds: list[int],
    masker=None,
) -> list[tuple[str, list[int]]]:
    device = next(model.parameters()).device
    text = _prompt_text(tokenizer, prompt, schema)
    encoded = tokenizer(text, return_tensors="pt")
    batch_size = len(seeds)
    model_input = encoded["input_ids"].repeat(batch_size, 1).to(device)
    attention_mask = encoded["attention_mask"].repeat(batch_size, 1).to(device)
    generators = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
    matchers = [masker.fork() for _ in seeds] if masker else [None] * batch_size
    generated_ids = [[] for _ in seeds]
    finished = [False] * batch_size
    past = None

    for _ in range(max_new_tokens):
        output = model(
            input_ids=model_input,
            attention_mask=attention_mask,
            past_key_values=past,
            use_cache=True,
        )
        past = output.past_key_values
        logits = output.logits[:, -1].detach().to(dtype=torch.float32)
        next_ids = []

        for index in range(batch_size):
            if finished[index]:
                next_ids.append(tokenizer.eos_token_id)
                continue
            allowed = (
                matchers[index].allowed_mask().to(device) if matchers[index] else None
            )
            token_id = _sample_token(
                logits[index],
                allowed,
                temperature,
                top_p,
                generators[index],
            )
            generated_ids[index].append(token_id)
            next_ids.append(token_id)
            if matchers[index]:
                matchers[index].accept(token_id)
            if token_id == tokenizer.eos_token_id:
                finished[index] = True

        if all(finished):
            break
        model_input = torch.tensor([next_ids], device=device).T
        attention_mask = torch.cat(
            [
                attention_mask,
                torch.ones(
                    (batch_size, 1),
                    dtype=attention_mask.dtype,
                    device=device,
                ),
            ],
            dim=1,
        )

    return [
        (tokenizer.decode(ids, skip_special_tokens=True), ids) for ids in generated_ids
    ]


def synthetic_records(config: dict) -> list[dict]:
    set_seeds(config["seed"])
    generator = torch.Generator().manual_seed(config["seed"])
    vocab_size = 256
    positions = [
        "structural_literal",
        "key_name",
        "string_value",
        "number",
        "enum",
        "boolean",
        "array_delimiter",
        "whitespace",
    ]
    records = [
        {
            "record_type": "header",
            "experiment": "e1",
            "source": "smoke",
            "environment": environment_header(),
            "note": "fixed synthetic logits, not a model result",
        },
        {
            "record_type": "generation_start",
            "run_id": "smoke-0",
            "schema": "smoke-fixture",
            "prompt": "fixed synthetic fixture",
            "model": "none",
            "condition": "constrained",
        },
    ]
    allowed_counts = [1, 2, 3, 8, 32, 128]

    for step in range(config["smoke_steps"]):
        logits = torch.randn(vocab_size, generator=generator) * 1.8
        allowed = torch.zeros(vocab_size, dtype=torch.bool)
        count = allowed_counts[step % len(allowed_counts)]
        candidates = torch.randperm(vocab_size, generator=generator)[:count]
        allowed[candidates] = True
        if step % 3 == 1:
            logits[candidates[0]] += 5.0
        token_id = _sample_token(logits, allowed, 1.0, 1.0, generator)
        records.append(
            _step_record(
                run_id="smoke-0",
                step=step,
                logits=logits,
                allowed=allowed,
                sampled_id=token_id,
                sampled_text=f"<{token_id}>",
                grammar_position=positions[step % len(positions)],
                field="fixture.value",
                temperatures=config["temperatures"],
                top_ps=config["top_p"],
                top_count=config["top_logits"],
            )
        )

    records.append(
        {
            "record_type": "generation_end",
            "run_id": "smoke-0",
            "output": "synthetic",
            "token_ids": [],
            "finished": True,
        }
    )
    return records


def write_jsonl(path: str | Path, records: list[dict]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
