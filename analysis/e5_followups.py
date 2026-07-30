import sys
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.sweep import read_jsonl

RAW = Path("data/runs/e4.jsonl")
AGGREGATES = Path("data/aggregates")


def tokenization_roundtrip(tokenizer, token_ids: list[int]) -> dict:
    decode_options = {
        "skip_special_tokens": False,
        "clean_up_tokenization_spaces": False,
    }
    decoded = tokenizer.decode(token_ids, **decode_options)
    reencoded = tokenizer.encode(decoded, add_special_tokens=False)
    roundtrip = tokenizer.decode(reencoded, **decode_options)
    return {
        "reencoded_count": len(reencoded),
        "retokenized_ids_changed": reencoded != token_ids,
        "decoded_bytes_changed": (
            decoded.encode("utf-8") != roundtrip.encode("utf-8")
        ),
    }


def constrained_generations():
    starts = {}
    rows = []
    for record in read_jsonl(RAW):
        if record.get("record_type") == "generation_start":
            starts[record["run_id"]] = record
        elif record.get("record_type") == "generation_end":
            start = starts[record["run_id"]]
            if start["condition"] != "constrained":
                continue
            rows.append(
                {
                    "run_id": record["run_id"],
                    "model": start["model"],
                    "schema": start["schema"],
                    "prompt": start["prompt"],
                    "token_ids": record["token_ids"],
                }
            )
    return rows


def main() -> None:
    generations = constrained_generations()
    tokenizers = {
        model: AutoTokenizer.from_pretrained(model, local_files_only=True)
        for model in sorted({row["model"] for row in generations})
    }

    rows = []
    for row in generations:
        tokenizer = tokenizers[row["model"]]
        rows.append(
            {
                **row,
                "token_count": len(row["token_ids"]),
                **tokenization_roundtrip(tokenizer, row["token_ids"]),
            }
        )

    details = pd.DataFrame(rows).drop(columns=["token_ids"])
    steps = pd.read_csv(AGGREGATES / "e4_step_summary.csv")
    steps = steps[(steps["condition"] == "constrained") & (~steps["forced"])]
    run_collapse = (
        steps.groupby("run_id")
        .agg(
            free_choice_steps=("collapse", "size"),
            collapsed_steps=("collapse", "sum"),
            collapse_rate=("collapse", "mean"),
        )
        .reset_index()
    )
    details = details.merge(run_collapse, on="run_id", how="left")

    summary = (
        details.groupby(["model", "schema"])
        .agg(
            generations=("run_id", "size"),
            decoded_byte_changes=("decoded_bytes_changed", "sum"),
            decoded_byte_change_rate=("decoded_bytes_changed", "mean"),
            mean_collapse_rate=("collapse_rate", "mean"),
        )
        .reset_index()
    )

    model_summary = (
        details.groupby("model")
        .agg(
            generations=("run_id", "size"),
            free_choice_steps=("free_choice_steps", "sum"),
            collapsed_steps=("collapsed_steps", "sum"),
            mean_generation_collapse_rate=("collapse_rate", "mean"),
            sd_generation_collapse_rate=("collapse_rate", "std"),
            min_generation_collapse_rate=("collapse_rate", "min"),
            max_generation_collapse_rate=("collapse_rate", "max"),
        )
        .reset_index()
    )
    model_summary["pooled_collapse_rate"] = (
        model_summary["collapsed_steps"] / model_summary["free_choice_steps"]
    )

    correlations = [
        {
            "model": model,
            "step_Z_collapse_corr": part["Z_t"].corr(
                part["collapse"].astype(float)
            ),
        }
        for model, part in steps.groupby("model")
    ]

    AGGREGATES.mkdir(parents=True, exist_ok=True)
    details.to_csv(AGGREGATES / "e5_generation_details.csv", index=False)
    summary.to_csv(AGGREGATES / "e5_summary.csv", index=False)
    model_summary.to_csv(AGGREGATES / "e5_model_summary.csv", index=False)
    pd.DataFrame(correlations).to_csv(
        AGGREGATES / "e5_correlations.csv",
        index=False,
    )
    print(f"wrote E5 tables to {AGGREGATES}")


if __name__ == "__main__":
    main()
