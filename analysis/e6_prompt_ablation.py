import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.sweep import grid_rows

RAW = Path("data/runs/e6_prompt_ablation.jsonl")
AGGREGATES = Path("data/aggregates")
FIGURES = Path("figures")


def generation_details(steps: pd.DataFrame) -> pd.DataFrame:
    data = steps.copy()
    data["prompt_condition"] = np.where(
        data["schema_in_prompt"],
        "schema shown",
        "schema withheld",
    )
    data["nucleus_changed"] = data["k_cons"] != data["k_free"]
    data["free_collapse"] = data["k_free"] == 1
    data["top_token_changed"] = ~data["same_top1"]
    return (
        data.groupby(
            [
                "prompt_condition",
                "run_id",
                "seed",
                "prompt_tokens",
            ]
        )
        .agg(
            free_choice_steps=("collapse", "size"),
            mean_Z_t=("Z_t", "mean"),
            nucleus_changed_steps=("nucleus_changed", "sum"),
            free_collapse_rate=("free_collapse", "mean"),
            constrained_collapse_rate=("collapse", "mean"),
            top_token_changed_steps=("top_token_changed", "sum"),
        )
        .reset_index()
    )


def condition_summary(
    steps: pd.DataFrame,
    generations: pd.DataFrame,
) -> pd.DataFrame:
    per_condition = (
        generations.groupby("prompt_condition")
        .agg(
            generations=("run_id", "size"),
            prompt_tokens=("prompt_tokens", "first"),
            free_choice_steps=("free_choice_steps", "sum"),
            mean_generation_Z_t=("mean_Z_t", "mean"),
            sd_generation_Z_t=("mean_Z_t", "std"),
            min_generation_Z_t=("mean_Z_t", "min"),
            max_generation_Z_t=("mean_Z_t", "max"),
            nucleus_changed_steps=("nucleus_changed_steps", "sum"),
            top_token_changed_steps=("top_token_changed_steps", "sum"),
        )
        .reset_index()
    )

    data = steps.copy()
    data["prompt_condition"] = np.where(
        data["schema_in_prompt"],
        "schema shown",
        "schema withheld",
    )
    data["nucleus_changed"] = data["k_cons"] != data["k_free"]
    data["free_collapse"] = data["k_free"] == 1
    pooled = (
        data.groupby("prompt_condition")
        .agg(
            pooled_mean_Z_t=("Z_t", "mean"),
            free_collapse_rate=("free_collapse", "mean"),
            constrained_collapse_rate=("collapse", "mean"),
            nucleus_changed_rate=("nucleus_changed", "mean"),
        )
        .reset_index()
    )
    summary = per_condition.merge(pooled, on="prompt_condition")
    summary["mask_added_collapse_points"] = 100 * (
        summary["constrained_collapse_rate"]
        - summary["free_collapse_rate"]
    )
    return summary


def plot(generations: pd.DataFrame, summary: pd.DataFrame) -> None:
    order = ["schema shown", "schema withheld"]
    colors = ["#3274a1", "#c66f1a"]
    figure, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))

    for index, condition in enumerate(order):
        values = generations.loc[
            generations["prompt_condition"] == condition,
            "mean_Z_t",
        ].to_numpy()
        offsets = np.linspace(-0.08, 0.08, len(values))
        axes[0].scatter(
            np.full(len(values), index) + offsets,
            values,
            color=colors[index],
            alpha=0.8,
        )
        axes[0].errorbar(
            index,
            values.mean(),
            yerr=values.std(ddof=1),
            color="black",
            capsize=4,
            marker="o",
        )
    axes[0].set_xticks(range(len(order)), order)
    axes[0].set_ylabel("mean legal probability mass per generation")
    axes[0].set_ylim(0, 1.05)

    summary = summary.set_index("prompt_condition").loc[order]
    positions = np.arange(len(order))
    width = 0.34
    axes[1].bar(
        positions - width / 2,
        summary["free_collapse_rate"],
        width,
        label="free counterfactual",
    )
    axes[1].bar(
        positions + width / 2,
        summary["constrained_collapse_rate"],
        width,
        label="constrained",
    )
    axes[1].set_xticks(positions, order)
    axes[1].set_ylabel("collapse rate among free-choice steps")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(frameon=False)

    figure.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        FIGURES / "07-schema-prompt-ablation.png",
        dpi=150,
        bbox_inches="tight",
    )
    figure.savefig(
        FIGURES / "07-schema-prompt-ablation.pdf",
        bbox_inches="tight",
    )
    plt.close(figure)


def main() -> None:
    rows = pd.DataFrame(grid_rows(RAW))
    if rows.empty:
        raise SystemExit(f"no step records found in {RAW}")
    steps = rows[
        (rows["temperature"] == 0.7)
        & (rows["top_p"] == 0.9)
        & (~rows["forced"])
    ].copy()
    generations = generation_details(steps)
    summary = condition_summary(steps, generations)

    AGGREGATES.mkdir(parents=True, exist_ok=True)
    generations.to_csv(
        AGGREGATES / "e6_prompt_ablation_generations.csv",
        index=False,
    )
    summary.to_csv(
        AGGREGATES / "e6_prompt_ablation.csv",
        index=False,
    )
    plot(generations, summary)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
