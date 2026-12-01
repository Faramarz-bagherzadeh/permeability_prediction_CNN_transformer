"""Plot pairwise model disagreement for each scenario and data split."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
SPLITS = ("train", "test")
SAMPLE_COLUMN = "Image filename"
DIRECTIONS = ("x", "y", "z")
PREDICTION_COLUMNS = tuple(
    f"predicted_fem_permeability_{direction}_m2" for direction in DIRECTIONS
)
OUTPUT_PATH = ROOT / "figs" / "model_disagreement_heatmaps.png"


def _read_predictions(path: Path) -> dict[str, pd.DataFrame]:
    data = pd.read_excel(
        path,
        sheet_name="Predictions",
        usecols=[
            "dataset_split",
            SAMPLE_COLUMN,
            "depth",
            *PREDICTION_COLUMNS,
        ],
    )
    data = filter_predictions_by_depth(data, path)
    if data["dataset_split"].isna().any():
        raise ValueError(f"Missing dataset_split values in {path}.")
    data["dataset_split"] = (
        data["dataset_split"].astype(str).str.strip().str.casefold()
    )
    unexpected_splits = sorted(
        set(data["dataset_split"]) - {"train", "validation", "test"}
    )
    if unexpected_splits:
        raise ValueError(
            f"Unexpected dataset_split values in {path}: {unexpected_splits}."
        )

    sample_names = data[SAMPLE_COLUMN]
    if sample_names.isna().any():
        raise ValueError(f"Missing sample identifiers in {path}.")
    data["sample_id"] = sample_names.astype(str).str.strip().str.casefold()
    if data["sample_id"].eq("").any():
        raise ValueError(f"Empty sample identifiers in {path}.")
    if data.duplicated(["dataset_split", "sample_id"]).any():
        raise ValueError(f"Duplicate split/sample identifiers in {path}.")

    for column in PREDICTION_COLUMNS:
        values = pd.to_numeric(data[column], errors="coerce")
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(
                f"Missing or non-finite values in column {column!r} in {path}."
            )
        if (values <= 0).any():
            raise ValueError(
                f"Permeability predictions must be positive in {path} "
                f"to calculate log10 disagreement."
            )
        data[column] = values

    predictions_by_split = {}
    for split in SPLITS:
        split_data = data.loc[data["dataset_split"] == split].set_index(
            "sample_id"
        )
        if split_data.empty:
            raise ValueError(f"No {split} predictions found in {path}.")
        predictions_by_split[split] = split_data.loc[:, PREDICTION_COLUMNS]
    return predictions_by_split


def _pairwise_disagreement(
    predictions_by_model: dict[str, pd.DataFrame],
) -> np.ndarray:
    reference_ids = predictions_by_model[MODELS[0]].index
    for model in MODELS[1:]:
        if not predictions_by_model[model].index.equals(reference_ids):
            raise ValueError(
                "Models do not contain the same samples in the same split; "
                f"cannot compare {MODELS[0]} and {model}."
            )

    predictions = np.stack(
        [
            predictions_by_model[model]
            .loc[reference_ids, PREDICTION_COLUMNS]
            .to_numpy(dtype=float)
            for model in MODELS
        ]
    )
    log_predictions = np.log10(predictions)
    return np.abs(
        log_predictions[:, None, :, :] - log_predictions[None, :, :, :]
    ).mean(axis=(2, 3))


def _model_label(model: str) -> str:
    return model.replace("_", " ")


def _plot_heatmaps(
    disagreements: dict[tuple[str, str], np.ndarray],
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    maximum = max(float(matrix.max()) for matrix in disagreements.values())
    color_maximum = maximum if maximum > 0 else 1.0
    image = None

    for row_index, split in enumerate(SPLITS):
        for column_index, scenario in enumerate(SCENARIOS):
            axis = axes[row_index, column_index]
            matrix = disagreements[(split, scenario)]
            image = axis.imshow(
                matrix,
                cmap="Blues",
                vmin=0,
                vmax=color_maximum,
                interpolation="nearest",
            )
            panel_label = chr(
                ord("a") + row_index * len(SCENARIOS) + column_index
            )
            axis.set_title(
                f"({panel_label}) {split.title()} set - "
                f"{scenario[0].upper() + scenario[1:]}"
            )
            axis.set_xticks(range(len(MODELS)), [_model_label(m) for m in MODELS])
            axis.set_yticks(range(len(MODELS)), [_model_label(m) for m in MODELS])
            axis.tick_params(axis="x", labelrotation=45, labelsize=8)
            axis.tick_params(axis="y", labelsize=8)
            #axis.set_xlabel("Model")
            #axis.set_ylabel("Model")

            for row, column in np.ndindex(matrix.shape):
                value = matrix[row, column]
                text_color = "white" if value > color_maximum * 0.55 else "black"
                axis.text(
                    column,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=7,
                )

    if image is None:
        raise RuntimeError("No disagreement heatmaps were generated.")
    fig.colorbar(
        image,
        ax=axes,
        label="Mean absolute difference in log10 permeability predictions",
        shrink=0.9,
        pad=0.03,
    )
    #fig.suptitle("Pairwise model disagreement", y=1.04)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to {OUTPUT_PATH}")


def main() -> None:
    disagreements = {}
    for scenario in SCENARIOS:
        scenario_predictions = {}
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
            scenario_predictions[model] = _read_predictions(path)

        for split in SPLITS:
            disagreements[(split, scenario)] = _pairwise_disagreement(
                {
                    model: scenario_predictions[model][split]
                    for model in MODELS
                }
            )

    _plot_heatmaps(disagreements)


if __name__ == "__main__":
    main()