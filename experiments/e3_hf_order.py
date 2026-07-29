import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml
from transformers import LogitsProcessorList, TemperatureLogitsWarper, TopPLogitsWarper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.instrument import load_model, set_seeds


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/e1_perstep.yaml")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--schema-index", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--output", default="data/aggregates/e3_hf_order.csv")
    return parser.parse_args()


def make_xgrammar_processor(tokenizer, vocab_size: int, schema: dict):
    import xgrammar as xgr

    info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab_size)
    compiler = xgr.GrammarCompiler(info)
    compiled = compiler.compile_json_schema(schema)
    return xgr.contrib.hf.LogitsProcessor(compiled)


def generate(
    model,
    tokenizer,
    text: str,
    schema: dict,
    order: str,
    seed: int,
    max_new_tokens: int,
) -> str:
    grammar = make_xgrammar_processor(tokenizer, model.config.vocab_size, schema)
    temperature = TemperatureLogitsWarper(0.7)
    top_p = TopPLogitsWarper(0.9)
    if order == "mask_first":
        processors = LogitsProcessorList([grammar, temperature, top_p])
    else:
        processors = LogitsProcessorList([temperature, top_p, grammar])

    set_seeds(seed)
    inputs = tokenizer(text, return_tensors="pt").to(next(model.parameters()).device)
    output = model.generate(
        **inputs,
        do_sample=True,
        max_new_tokens=max_new_tokens,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        logits_processor=processors,
        pad_token_id=tokenizer.eos_token_id,
    )
    generated = output[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated, skip_special_tokens=True)


def main() -> None:
    args = parse_args()
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    model, tokenizer, _ = load_model(config["models"]["cpu_smoke"])
    schema_path = Path(config["schemas"][args.schema_index])
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    prompt = "Return JSON for a failed request with two short tags."
    text = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": "Answer with one JSON object."},
            {
                "role": "user",
                "content": prompt + "\n" + json.dumps(schema),
            },
        ],
        tokenize=False,
        add_generation_prompt=True,
    )

    rows = []
    for sample in range(args.samples):
        seed = config["seed"] + sample
        outputs = {}
        errors = {}
        for order in ["mask_first", "mask_last"]:
            try:
                outputs[order] = generate(
                    model,
                    tokenizer,
                    text,
                    schema,
                    order,
                    seed,
                    args.max_new_tokens,
                )
                errors[order] = None
            except RuntimeError as exc:
                outputs[order] = None
                errors[order] = str(exc)
            rows.append(
                {
                    "model": model.config.name_or_path,
                    "schema": schema_path.stem,
                    "seed": seed,
                    "order": order,
                    "max_new_tokens": args.max_new_tokens,
                    "output": outputs[order],
                    "error": errors[order],
                }
            )
        both_succeeded = all(errors[order] is None for order in errors)
        output_differs = (
            outputs["mask_first"] != outputs["mask_last"] if both_succeeded else None
        )
        outcome_differs = (errors["mask_first"] is None) != (
            errors["mask_last"] is None
        ) or output_differs is True
        for row in rows[-2:]:
            row["both_succeeded"] = both_succeeded
            row["output_differs"] = output_differs
            row["outcome_differs"] = outcome_differs

    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(target, index=False)
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
