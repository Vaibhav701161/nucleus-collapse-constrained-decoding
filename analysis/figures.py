from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

AGGREGATES = Path("data/aggregates")
FIGURES = Path("figures")


def _data_file(name: str) -> Path | None:
    for prefix in ["", "cpu_smoke_", "smoke_"]:
        path = AGGREGATES / f"{prefix}{name}"
        if path.exists():
            return path
    return None


def _save(figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / f"{name}.png", dpi=150, bbox_inches="tight")
    figure.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)


def _mark_scope(figure, data: pd.DataFrame) -> None:
    if "source" not in data:
        return
    sources = set(data["source"])
    if sources == {"smoke"}:
        label = "synthetic smoke fixture"
    elif sources == {"model-smoke"}:
        label = "Qwen2.5-0.5B smoke, one schema"
    else:
        return
    figure.subplots_adjust(bottom=max(figure.subplotpars.bottom, 0.18))
    figure.text(
        0.99,
        0.02,
        label,
        ha="right",
        va="bottom",
        fontsize=8,
    )


def collapse_curve(summary: pd.DataFrame) -> None:
    data = summary[(summary["condition"] == "constrained") & (~summary["forced"])]
    grouped = (
        data.groupby(["temperature", "top_p"])
        .agg(steps=("steps", "sum"), collapsed=("collapsed_steps", "sum"))
        .reset_index()
    )
    grouped["rate"] = grouped["collapsed"] / grouped["steps"]

    figure, axis = plt.subplots(figsize=(6.4, 4.0))
    for temperature, part in grouped.groupby("temperature"):
        axis.plot(part["top_p"], part["rate"], marker="o", label=f"T={temperature:g}")
    axis.set_xlabel("top-p")
    axis.set_ylabel("collapse rate among free-choice steps")
    axis.set_ylim(-0.02, 1.02)
    axis.legend(ncol=2, frameon=False)
    _mark_scope(figure, summary)
    _save(figure, "01-collapse-rate")


def nucleus_histogram(steps: pd.DataFrame) -> None:
    data = steps[(steps["condition"] == "constrained") & (~steps["forced"])]
    maximum = max(2, int(data[["k_cons", "k_free"]].to_numpy().max()))
    bins = np.unique(np.geomspace(1, maximum + 1, 30).astype(int))
    if len(bins) < 3:
        bins = np.arange(1, maximum + 2)

    figure, axis = plt.subplots(figsize=(6.4, 4.0))
    axis.hist(data["k_free"], bins=bins, alpha=0.55, label="free")
    axis.hist(data["k_cons"], bins=bins, alpha=0.55, label="constrained")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("nucleus size at T=0.7, top-p=0.9")
    axis.set_ylabel("steps")
    axis.legend(frameon=False)
    _mark_scope(figure, steps)
    _save(figure, "02-nucleus-histogram")


def collapse_by_position(steps: pd.DataFrame) -> None:
    data = steps[(steps["condition"] == "constrained") & (~steps["forced"])]
    schemas = sorted(data["schema"].unique())
    columns = min(2, len(schemas))
    rows = int(np.ceil(len(schemas) / columns))
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(9.0, max(3.2, 2.8 * rows)),
        squeeze=False,
    )

    for axis, schema in zip(axes.flat, schemas):
        part = (
            data[data["schema"] == schema]
            .groupby("grammar_position")["collapse"]
            .mean()
            .sort_values()
        )
        axis.barh(part.index, part.values)
        axis.set_xlim(0, 1)
        axis.set_xlabel("collapse rate")
        axis.text(0.02, 0.95, schema, transform=axis.transAxes, va="top")
    for axis in axes.flat[len(schemas) :]:
        axis.set_visible(False)
    figure.tight_layout()
    _mark_scope(figure, steps)
    _save(figure, "03-collapse-by-position")


def diversity_curve() -> None:
    path = AGGREGATES / "e2_diversity.csv"
    if not path.exists():
        return
    data = pd.read_csv(path)
    figure, axis = plt.subplots(figsize=(6.4, 4.0))
    for (top_p, condition), part in data.groupby(["top_p", "condition"]):
        grouped = part.groupby("temperature")["distinct_fraction"].mean()
        axis.plot(
            grouped.index,
            grouped.values,
            marker="o",
            label=f"{condition}, p={top_p:g}",
        )
    axis.set_xlabel("temperature")
    axis.set_ylabel("distinct outputs / 64")
    axis.set_ylim(-0.02, 1.02)
    axis.legend(frameon=False)
    _save(figure, "04-output-diversity")


def pressure_scatter(steps: pd.DataFrame) -> None:
    data = steps[(steps["condition"] == "constrained") & (~steps["forced"])].copy()
    if data.empty:
        return

    figure = plt.figure(figsize=(6.4, 5.2))
    grid = figure.add_gridspec(
        2,
        2,
        width_ratios=(4, 1),
        height_ratios=(1, 4),
        hspace=0.05,
        wspace=0.05,
    )
    scatter = figure.add_subplot(grid[1, 0])
    top = figure.add_subplot(grid[0, 0], sharex=scatter)
    right = figure.add_subplot(grid[1, 1], sharey=scatter)

    pressure = -np.log(np.clip(data["Z_t"].to_numpy(), 1e-30, 1))
    collapsed = data["collapse"].astype(int).to_numpy()
    scatter.scatter(pressure, collapsed, s=14, alpha=0.45)
    correlation = data["Z_t"].corr(data["collapse"].astype(float))
    scatter.text(
        0.98,
        0.05,
        f"corr(Z_t, collapse) = {correlation:.3f}",
        transform=scatter.transAxes,
        ha="right",
    )
    top.hist(pressure, bins=24)
    right.hist(collapsed, bins=[-0.25, 0.25, 0.75, 1.25], orientation="horizontal")
    scatter.set_xlabel("constraint pressure, -log Z_t (nats)")
    scatter.set_ylabel("nucleus collapsed")
    scatter.set_yticks([0, 1])
    top.tick_params(labelbottom=False)
    right.tick_params(labelleft=False)
    _mark_scope(figure, steps)
    _save(figure, "05-pressure-vs-collapse")


def sensitivity_distribution(steps: pd.DataFrame) -> None:
    data = steps[(steps["condition"] == "constrained") & (~steps["forced"])]
    figure, axis = plt.subplots(figsize=(6.4, 4.0))
    axis.hist(data["sens_free"], bins=24, alpha=0.55, label="free")
    axis.hist(data["sens_cons"], bins=24, alpha=0.55, label="constrained")
    axis.set_xlabel("TV distance between T=0.7 and T=1.3")
    axis.set_ylabel("steps")
    axis.legend(frameon=False)
    _mark_scope(figure, steps)
    _save(figure, "06-sampler-sensitivity")


def main() -> None:
    summary_path = _data_file("e1_summary.csv")
    steps_path = _data_file("step_summary.csv")
    if summary_path is None or steps_path is None:
        raise SystemExit("run make smoke or make e1 before make figs")

    summary = pd.read_csv(summary_path)
    steps = pd.read_csv(steps_path)
    collapse_curve(summary)
    nucleus_histogram(steps)
    collapse_by_position(steps)
    diversity_curve()
    pressure_scatter(steps)
    sensitivity_distribution(steps)
    print(f"wrote figures to {FIGURES}")


if __name__ == "__main__":
    main()
