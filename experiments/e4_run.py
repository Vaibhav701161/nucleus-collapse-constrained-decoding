import argparse
import gc
import json
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.instrument import (
    capture_generation,
    environment_header,
    load_model,
    set_seeds,
    write_jsonl,
)
from src.masking import compare_tiny_schema_backends, verify_tiny_integer_mask


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    set_seeds(config["seed"])

    records = []
    counter = 0
    for model_key in ["primary", "tokenizer_crosscheck"]:
        model, tokenizer, _ = load_model(config["models"][model_key])
        checks = verify_tiny_integer_mask(tokenizer, model.config.vocab_size)
        if any(row["mismatch_count"] for row in checks):
            raise RuntimeError(f"xgrammar failed the mask check for {model_key}")
        backend_checks = compare_tiny_schema_backends(
            tokenizer,
            model.config.vocab_size,
        )
        records.append(
            {
                "record_type": "header",
                "experiment": "e4",
                "source": "model",
                "model_key": model_key,
                "environment": environment_header(),
                "config": config,
                "tiny_mask_check": checks,
                "backend_mask_check": backend_checks,
            }
        )
        for schema_path in config["schemas"]:
            schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
            schema_name = Path(schema_path).stem
            for prompt in config["prompts"]:
                for constrained in [True, False]:
                    records.extend(
                        capture_generation(
                            model,
                            tokenizer,
                            prompt,
                            schema,
                            schema_name,
                            config,
                            constrained=constrained,
                            run_id=f"{model_key}-{schema_name}-{counter}",
                        )
                    )
                    counter += 1
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    output = "data/runs/e4.jsonl"
    write_jsonl(output, records)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
