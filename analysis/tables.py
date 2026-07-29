import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.sweep import generation_rows, grid_rows, topk_coverage_rows


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--prefix")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_path = Path(args.input)
    rows = pd.DataFrame(grid_rows(source_path))
    if rows.empty:
        raise SystemExit(f"no step records found in {source_path}")

    output_dir = Path("data/aggregates")
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.prefix is not None:
        prefix = args.prefix
    else:
        sources = set(rows["source"])
        if sources == {"smoke"}:
            prefix = "smoke_"
        elif sources == {"model-smoke"}:
            prefix = "cpu_smoke_"
        else:
            prefix = ""

    grouped = [
        "source",
        "model",
        "condition",
        "schema",
        "grammar_position",
        "temperature",
        "top_p",
        "forced",
    ]
    summary = (
        rows.groupby(grouped, dropna=False)
        .agg(
            steps=("collapse", "size"),
            collapsed_steps=("collapse", "sum"),
            collapse_rate=("collapse", "mean"),
            mean_Z_t=("Z_t", "mean"),
            mean_retention=("retention", "mean"),
            mean_k_cons=("k_cons", "mean"),
            mean_k_free=("k_free", "mean"),
        )
        .reset_index()
    )
    summary_path = output_dir / f"{prefix}e1_summary.csv"
    summary.to_csv(summary_path, index=False)

    hist = (
        rows.groupby(
            ["source", "condition", "temperature", "top_p", "k_cons", "k_free"],
            dropna=False,
        )
        .size()
        .rename("steps")
        .reset_index()
    )
    hist.to_csv(output_dir / f"{prefix}nucleus_histogram.csv", index=False)

    step_summary = rows[(rows["temperature"] == 0.7) & (rows["top_p"] == 0.9)].copy()
    step_summary.to_csv(output_dir / f"{prefix}step_summary.csv", index=False)

    coverage = pd.DataFrame(topk_coverage_rows(source_path))
    coverage.to_csv(output_dir / f"{prefix}topk_coverage.csv", index=False)

    generations = pd.DataFrame(generation_rows(source_path))
    generation_summary = (
        generations.groupby(
            ["source", "model", "condition", "schema"],
            dropna=False,
        )
        .agg(
            generations=("run_id", "size"),
            finished=("finished", "sum"),
            json_valid=("json_valid", "sum"),
            mean_output_tokens=("output_tokens", "mean"),
        )
        .reset_index()
    )
    generation_summary.to_csv(
        output_dir / f"{prefix}generation_summary.csv",
        index=False,
    )
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
