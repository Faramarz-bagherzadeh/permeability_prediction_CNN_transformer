"""Plot ConViT/ResNet34 prediction disagreement against porosity and features."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prediction_plot_utils import filter_predictions_by_depth


ROOT = Path(__file__).resolve().parent
SCENARIOS = ("scenario-I", "scenario-II", "scenario-III")
SCENARIO_LABELS = ("Scenario I", "Scenario II", "Scenario III")
MODELS = ("convit3d", "resnet34_3d")
SPLIT = "test"
SAMPLE_COLUMN = "Image filename"
DIRECTIONS = ("x", "y", "z")
PREDICTION_COLUMNS = {
    model: tuple(
        f"predicted_fem_permeability_{direction}_m2"
        for direction in DIRECTIONS
    )
    for model in MODELS
}
FEATURE_PANELS = (
    ("euler_density_per_cm3", "Euler density (cm$^{-3}$)"),
    ("air_PNM_coordination_number", "Air PNM coordination number"),
    ("specific_surface_area_m2_per_m3", "Specific surface area (m$^2$/m$^3$)"),
)
OUTPUT_PATH = ROOT / "figs" / "convit_resnet34_prediction_disagreement.png"
FIGSIZE = (16, 11)
POINT_SIZE = 22
POINT_ALPHA = 0.9


def _read_test_predictions(path: Path, model: str) -> pd.DataFrame:
    columns = [
        "dataset_split",
        SAMPLE_COLUMN,
        "porosity",
        "depth",
        *(feature for feature, _ in FEATURE_PANELS),
        *PREDICTION_COLUMNS[model],
    ]
    data = pd.read_excel(path, sheet_name="Predictions", usecols=columns)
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

    data = data.loc[data["dataset_split"] == SPLIT].copy()
    if data.empty:
        raise ValueError(f"No {SPLIT} predictions found in {path}.")
    if data["sample_id"].duplicated().any():
        raise ValueError(f"Duplicate {SPLIT} sample identifiers in {path}.")

    value_columns = [
        "porosity",
        *(feature for feature, _ in FEATURE_PANELS),
        *PREDICTION_COLUMNS[model],
    ]
    for column in value_columns:
        values = pd.to_numeric(data[column], errors="coerce")
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(
                f"Missing or non-finite values in column {column!r} in {path}."
            )
        data[column] = values

    permeability_columns = PREDICTION_COLUMNS[model]
    if (data.loc[:, permeability_columns] <= 0).any().any():
        raise ValueError(
            f"Permeability values must be positive to calculate log10 "
            f"errors in {path}."
        )
    return data.set_index("sample_id")


def _scenario_prediction_difference(scenario: str) -> pd.DataFrame:
    model_data = {}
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
        model_data[model] = _read_test_predictions(path, model)

    convit = model_data["convit3d"]
    resnet = model_data["resnet34_3d"]
    if not convit.index.difference(resnet.index).empty or not resnet.index.difference(
        convit.index
    ).empty:
        raise ValueError(
            f"{scenario} models do not contain the same {SPLIT} samples."
        )
    resnet = resnet.loc[convit.index]

    shared_columns = [
        "depth",
        "porosity",
        *(feature for feature, _ in FEATURE_PANELS),
    ]
    for column in shared_columns:
        if not np.allclose(
            convit[column].to_numpy(dtype=float),
            resnet[column].to_numpy(dtype=float),
            rtol=1e-12,
            atol=0,
        ):
            raise ValueError(
                f"{scenario} model workbooks disagree on {column!r} values."
            )

    convit_predictions = convit.loc[
        :, PREDICTION_COLUMNS["convit3d"]
    ].to_numpy(dtype=float)
    resnet_predictions = resnet.loc[
        :, PREDICTION_COLUMNS["resnet34_3d"]
    ].to_numpy(dtype=float)
    prediction_difference = np.abs(
        np.log10(convit_predictions) - np.log10(resnet_predictions)
    ).mean(axis=1)
    return convit.assign(
        prediction_difference=prediction_difference
    )


def _plot(prediction_differences: dict[str, pd.DataFrame]) -> None:
    fig = plt.figure(figsize=FIGSIZE, constrained_layout=True)
    grid = fig.add_gridspec(
        nrows=len(FEATURE_PANELS),
        ncols=2 * len(SCENARIOS),
        width_ratios=[1, 0.045] * len(SCENARIOS),
    )

    for scenario_index, scenario in enumerate(SCENARIOS):
        data = prediction_differences[scenario]
        color_values = data["prediction_difference"].to_numpy(dtype=float)
        color_min, color_max = np.quantile(color_values, (0.05, 0.95))
        if color_min == color_max:
            color_max = color_min + max(abs(color_min), 1.0) * 1e-12
        norm = matplotlib.colors.Normalize(
            vmin=float(color_min), vmax=float(color_max), clip=True
        )

        for feature_index, (feature, ylabel) in enumerate(FEATURE_PANELS):
            axis = fig.add_subplot(grid[feature_index, 2 * scenario_index])
            scatter = axis.scatter(
                data["porosity"],
                data[feature],
                c=data["prediction_difference"],
                cmap="jet",
                norm=norm,
                s=POINT_SIZE,
                alpha=POINT_ALPHA,
                edgecolors="none",
                rasterized=True,
            )
            axis.set_ylabel(ylabel)
            axis.grid(linestyle=":", alpha=0.4)
            axis.spines[["top", "right"]].set_visible(False)
            panel_label = chr(
                ord("a") + feature_index * len(SCENARIOS) + scenario_index
            )
            axis.set_title(
                f"({panel_label}) {SCENARIO_LABELS[scenario_index]}"
            )
            if feature_index == len(FEATURE_PANELS) - 1:
                axis.set_xlabel("Porosity")

        colorbar_axis = fig.add_subplot(grid[:, 2 * scenario_index + 1])
        colorbar = fig.colorbar(scatter, cax=colorbar_axis)
        colorbar.set_label(
            "Mean directional |Δ log$_{10} K$| "
            "(5th–95th percentile scale)"
        )

    fig.suptitle(
        "Test-set disagreement between ConViT and ResNet-34 predictions",
        fontsize=14,
    )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to {OUTPUT_PATH}")


def main() -> None:
    prediction_differences = {
        scenario: _scenario_prediction_difference(scenario)
        for scenario in SCENARIOS
    }
    _plot(prediction_differences)


if __name__ == "__main__":
    main()