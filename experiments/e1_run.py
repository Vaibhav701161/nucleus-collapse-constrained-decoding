import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.instrument import (
    capture_generation,
    environment_header,
    load_model,
    set_seeds,
    synthetic_records,
    write_jsonl,
)
from src.masking import (
    compare_tiny_schema_backends,
    verify_tiny_integer_mask,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cpu-model", action="store_true")
    return parser.parse_args()


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.smoke:
        write_jsonl(config["smoke_output"], synthetic_records(config))
        print(f"wrote {config['smoke_output']}")
        return

    model_key = "cpu_smoke" if args.cpu_model else "primary"
    if args.cpu_model:
        config["max_new_tokens"] = config["cpu_smoke_max_new_tokens"]
        config["schemas"] = config["schemas"][:1]
        config["prompts"] = config["prompts"][:1]
        config["output"] = config["cpu_smoke_output"]
    model, tokenizer, _ = load_model(config["models"][model_key])
    set_seeds(config["seed"])
    checks = verify_tiny_integer_mask(tokenizer, model.config.vocab_size)
    if any(row["mismatch_count"] for row in checks):
        raise RuntimeError("xgrammar failed the hand-written mask check")
    backend_checks = compare_tiny_schema_backends(
        tokenizer,
        model.config.vocab_size,
    )

    records = [
        {
            "record_type": "header",
            "experiment": "e1",
            "source": "model-smoke" if args.cpu_model else "model",
            "environment": environment_header(),
            "config": config,
            "tiny_mask_check": checks,
            "backend_mask_check": backend_checks,
        }
    ]
    counter = 0
    for schema_path in config["schemas"]:
        schema_name = Path(schema_path).stem
        schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
        for prompt in config["prompts"]:
            for constrained in [True, False]:
                run_id = f"{schema_name}-{counter}"
                records.extend(
                    capture_generation(
                        model,
                        tokenizer,
                        prompt,
                        schema,
                        schema_name,
                        config,
                        constrained=constrained,
                        run_id=run_id,
                    )
                )
                counter += 1

    write_jsonl(config["output"], records)
    print(f"wrote {config['output']}")


if __name__ == "__main__":
    main()
