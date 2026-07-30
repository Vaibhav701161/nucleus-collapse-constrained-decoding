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

    schema_path = Path(config["schema"])
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    schema_name = schema_path.stem
    model, tokenizer, _ = load_model(config["model"])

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
            "experiment": "e6",
            "source": "schema-prompt-ablation",
            "environment": environment_header(),
            "config": config,
            "tiny_mask_check": checks,
            "backend_mask_check": backend_checks,
        }
    ]
    for include_schema in [True, False]:
        prompt_mode = "shown" if include_schema else "withheld"
        for seed in config["seeds"]:
            set_seeds(seed)
            run_config = config | {"seed": seed}
            run_id = f"{prompt_mode}-{schema_name}-{seed}"
            records.extend(
                capture_generation(
                    model,
                    tokenizer,
                    config["prompt"],
                    schema,
                    schema_name,
                    run_config,
                    constrained=True,
                    run_id=run_id,
                    include_schema=include_schema,
                )
            )
            print(f"{prompt_mode}, seed {seed}")

    write_jsonl(config["output"], records)
    print(f"wrote {config['output']}")


if __name__ == "__main__":
    main()
