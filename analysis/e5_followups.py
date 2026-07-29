import sys
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.sweep import read_jsonl

RAW = Path("data/runs/e4.jsonl")
AGGREGATES = Path("data/aggregates")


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
        decoded = tokenizer.decode(row["token_ids"])
        reencoded = tokenizer.encode(decoded, add_special_tokens=False)
        rows.append(
            {
                **row,
                "token_count": len(row["token_ids"]),
                "reencoded_count": len(reencoded),
                "noncanonical": reencoded != row["token_ids"],
            }
        )

    details = pd.DataFrame(rows).drop(columns=["token_ids"])
    steps = pd.read_csv(AGGREGATES / "e4_step_summary.csv")
    steps = steps[(steps["condition"] == "constrained") & (~steps["forced"])]
    run_collapse = (
        steps.groupby("run_id")
        .agg(
            free_choice_steps=("collapse", "size"),
            collapse_rate=("collapse", "mean"),
        )
        .reset_index()
    )
    details = details.merge(run_collapse, on="run_id", how="left")

    summary = (
        details.groupby(["model", "schema"])
        .agg(
            generations=("run_id", "size"),
            noncanonical=("noncanonical", "sum"),
            noncanonical_rate=("noncanonical", "mean"),
            mean_collapse_rate=("collapse_rate", "mean"),
        )
        .reset_index()
    )

    correlations = []
    for model, part in steps.groupby("model"):
        joined = details[details["model"] == model]
        token_correlation = None
        if joined["noncanonical"].nunique() > 1:
            token_correlation = (
                joined["noncanonical"].astype(float).corr(joined["collapse_rate"])
            )
        correlations.append(
            {
                "model": model,
                "step_Z_collapse_corr": part["Z_t"].corr(
                    part["collapse"].astype(float)
                ),
                "generation_noncanonical_collapse_corr": token_correlation,
            }
        )

    AGGREGATES.mkdir(parents=True, exist_ok=True)
    details.to_csv(AGGREGATES / "e5_generation_details.csv", index=False)
    summary.to_csv(AGGREGATES / "e5_summary.csv", index=False)
    pd.DataFrame(correlations).to_csv(
        AGGREGATES / "e5_correlations.csv",
        index=False,
    )
    print(f"wrote E5 tables to {AGGREGATES}")


if __name__ == "__main__":
    main()
