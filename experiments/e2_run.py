import argparse
import json
import math
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import pandas as pd
import yaml
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.instrument import (
    environment_header,
    generate_output_batch,
    load_model,
    set_seeds,
    write_jsonl,
)
from src.masking import XGrammarMasker


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def flatten(value, prefix=""):
    if isinstance(value, dict):
        items = {}
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else key
            items.update(flatten(child, path))
        return items
    if isinstance(value, list):
        return {prefix: json.dumps(value, sort_keys=True)}
    return {prefix: json.dumps(value, sort_keys=True)}


def value_entropy(values: list[str]) -> float:
    counts = Counter(values)
    total = len(values)
    value = -sum((count / total) * math.log(count / total) for count in counts.values())
    return max(0.0, value)


def diversity_metrics(outputs: list[str]) -> dict:
    distances = [
        Levenshtein.normalized_distance(left, right)
        for left, right in combinations(outputs, 2)
    ]
    parsed = []
    for output in outputs:
        try:
            parsed.append(flatten(json.loads(output)))
        except json.JSONDecodeError:
            # TODO: give invalid free outputs their own diversity summary.
            pass

    paths = sorted({path for item in parsed for path in item})
    field_entropy = {}
    for path in paths:
        values = [item[path] for item in parsed if path in item]
        if values:
            field_entropy[path] = value_entropy(values)

    return {
        "distinct_outputs": len(set(outputs)),
        "distinct_fraction": len(set(outputs)) / len(outputs),
        "mean_pairwise_distance": sum(distances) / len(distances) if distances else 0.0,
        "parsed_outputs": len(parsed),
        "field_entropy": field_entropy,
    }


def main() -> None:
    args = parse_args()
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    set_seeds(config["seed"])
    model, tokenizer, _ = load_model(config["model"])
    records = [
        {
            "record_type": "header",
            "experiment": "e2",
            "source": "model",
            "environment": environment_header(),
            "config": config,
        }
    ]
    aggregates = []

    for schema_path in config["schemas"]:
        schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
        schema_name = Path(schema_path).stem
        masker = XGrammarMasker(tokenizer, model.config.vocab_size, schema)
        for prompt in config["prompts"]:
            for temperature in config["temperatures"]:
                for top_p in config["top_p"]:
                    for constrained in [True, False]:
                        outputs = []
                        finished_outputs = 0
                        for start in range(0, config["samples"], config["batch_size"]):
                            seeds = [
                                config["seed"] + sample
                                for sample in range(
                                    start,
                                    min(
                                        start + config["batch_size"],
                                        config["samples"],
                                    ),
                                )
                            ]
                            batch = generate_output_batch(
                                model,
                                tokenizer,
                                prompt,
                                schema,
                                temperature=temperature,
                                top_p=top_p,
                                max_new_tokens=config["max_new_tokens"],
                                seeds=seeds,
                                masker=masker if constrained else None,
                            )
                            for seed, (output, token_ids) in zip(seeds, batch):
                                finished = bool(
                                    token_ids
                                    and token_ids[-1] == tokenizer.eos_token_id
                                )
                                finished_outputs += finished
                                outputs.append(output)
                                records.append(
                                    {
                                        "record_type": "sample",
                                        "schema": schema_name,
                                        "prompt": prompt,
                                        "temperature": temperature,
                                        "top_p": top_p,
                                        "condition": "constrained"
                                        if constrained
                                        else "free",
                                        "seed": seed,
                                        "output": output,
                                        "token_ids": token_ids,
                                        "finished": finished,
                                    }
                                )

                        result = diversity_metrics(outputs)
                        condition = "constrained" if constrained else "free"
                        aggregates.append(
                            {
                                "model": model.config.name_or_path,
                                "schema": schema_name,
                                "prompt": prompt,
                                "temperature": temperature,
                                "top_p": top_p,
                                "condition": condition,
                                "finished_outputs": finished_outputs,
                                **result,
                                "field_entropy": json.dumps(
                                    result["field_entropy"],
                                    sort_keys=True,
                                ),
                            }
                        )
                        print(
                            f"{schema_name} T={temperature:g} p={top_p:g} "
                            f"{condition}: {result['distinct_outputs']}/"
                            f"{config['samples']} distinct"
                        )

    write_jsonl(config["output"], records)
    output = Path("data/aggregates/e2_diversity.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(aggregates).to_csv(output, index=False)
    print(f"wrote {config['output']} and {output}")


if __name__ == "__main__":
    main()
