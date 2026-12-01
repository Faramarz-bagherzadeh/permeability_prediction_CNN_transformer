"""Plot directional log-permeability error distributions by model and scenario."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from prediction_plot_utils import filter_predictions_by_depth


ROOT = Path(__file__).resolve().parent
SCENARIOS = ("scenario-I", "scenario-II", "scenario-III")
MODELS = (
    "convit3d",
    "densenet3d",
    "resnet18_3d",
    "resnet34_3d",
    "swin3d",
    "vanilla_cnn3d",
)
DIRECTIONS = ("x", "y", "z")
SPLITS = ("train", "validation", "test")
SPLIT_LINESTYLES = {
    "train": "-",
    "validation": "--",
    "test": ":",
}
SPLIT_OFFSETS = (-0.3, 0.0, 0.3)
OUTPUT_PATH = ROOT / "figs" / "mean_directional_log10_mae_boxplots.png"
MODEL_COLORS = {
    model: plt.get_cmap("tab10")(index)
    for index, model in enumerate(MODELS)
}


def _read_errors_by_split(path: Path) -> dict[str, np.ndarray]:
    target_columns = [
        f"fem_permeability_{direction}_m2" for direction in DIRECTIONS
    ]
    prediction_columns = [
        f"predicted_fem_permeability_{direction}_m2"
        for direction in DIRECTIONS
    ]
    data = pd.read_excel(
        path,
        sheet_name="Predictions",
        usecols=[
            "dataset_split",
            "depth",
            *target_columns,
            *prediction_columns,
        ],
    )
    data = filter_predictions_by_depth(data, path)
    split_names = data["dataset_split"]
    if split_names.isna().any():
        raise ValueError(f"Missing dataset_split values in {path}.")
    data["dataset_split"] = split_names.astype(str).str.strip().str.casefold()
    present_splits = set(data["dataset_split"])
    missing_splits = sorted(set(SPLITS) - present_splits)
    unexpected_splits = sorted(present_splits - set(SPLITS))
    if missing_splits or unexpected_splits:
        raise ValueError(
            f"Invalid split labels in {path}; missing={missing_splits}, "
            f"unexpected={unexpected_splits}."
        )

    for column in (*target_columns, *prediction_columns):
        values = pd.to_numeric(data[column], errors="coerce")
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(
                f"Missing or non-finite values in column {column!r} in {path}."
            )
        data[column] = values

    targets = data.loc[:, target_columns].to_numpy(dtype=float)
    predictions = data.loc[:, prediction_columns].to_numpy(dtype=float)
    if (targets <= 0).any() or (predictions <= 0).any():
        raise ValueError(
            f"Permeability values must be positive to calculate log10 "
            f"errors in {path}."
        )
    errors = np.abs(np.log10(predictions) - np.log10(targets)).mean(axis=1)
    data = data.assign(mean_directional_log10_mae=errors)
    return {
        split: data.loc[
            data["dataset_split"] == split, "mean_directional_log10_mae"
        ].to_numpy(dtype=float)
        for split in SPLITS
    }


def _plot_scenario(axis, scenario: str, model_errors: dict) -> None:
    for model_index, model in enumerate(MODELS):
        for split_index, split in enumerate(SPLITS):
            errors = model_errors[model][split]
            if errors.size == 0:
                raise ValueError(f"No {split} errors found for {scenario}/{model}.")

            color = MODEL_COLORS[model]
            linestyle = SPLIT_LINESTYLES[split]
            axis.boxplot(
                [errors],
                positions=[model_index + SPLIT_OFFSETS[split_index]],
                widths=0.2,
                patch_artist=True,
                showfliers=False,
                manage_ticks=False,
                boxprops={
                    "facecolor": color,
                    "edgecolor": color,
                    "linestyle": linestyle,
                    "alpha": 0.45,
                },
                whiskerprops={"color": color, "linestyle": linestyle},
                capprops={"color": color, "linestyle": linestyle},
                medianprops={"color": color, "linestyle": linestyle, "linewidth": 1.5},
            )

    axis.set_title(scenario[0].upper() + scenario[1:])
    axis.set_xticks([])
    axis.set_xlim(-0.55, len(MODELS) - 0.45)
    axis.set_ylim(0, 1)
    axis.grid(axis="y", linestyle=":", alpha=0.6)
    axis.set_xlabel("Model")
    axis.spines[["top", "right"]].set_visible(False)


def main() -> None:
    fig, axes = plt.subplots(1, len(SCENARIOS), figsize=(14, 4), sharey=True)
    for axis, scenario in zip(axes, SCENARIOS):
        model_errors = {}
        for model in MODELS:
            path = (
                ROOT
                / "checkpoints"
                / scenario
                / model
                / f"{model}_predictions.xlsx"
            )
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing prediction workbook for {scenario}/{model}: {path}"
                )
            model_errors[model] = _read_errors_by_split(path)
        _plot_scenario(axis, scenario, model_errors)

    axes[0].set_ylabel("Mean directional MAE (log10 K)")
    #fig.suptitle("Per-sample directional permeability prediction errors", y=0.99)
    model_handles = [
        Patch(
            facecolor=MODEL_COLORS[model],
            edgecolor=MODEL_COLORS[model],
            alpha=0.45,
            label=model,
        )
        for model in MODELS
    ]
    fig.legend(
        handles=model_handles,
        title="",
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=len(MODELS),
        frameon=False,
    )
    split_handles = [
        Line2D(
            [0],
            [0],
            color="black",
            linestyle=SPLIT_LINESTYLES[split],
            linewidth=1.5,
            label=split.title(),
        )
        for split in SPLITS
    ]
    fig.legend(
        handles=split_handles,
        title="Dataset split",
        loc="upper right",
        bbox_to_anchor=(0.99, 0.76),
        ncol=len(SPLITS),
        frameon=True,
        edgecolor="black",
    )
    fig.tight_layout(rect=(0.01, 0.13, 0.99, 0.85))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
