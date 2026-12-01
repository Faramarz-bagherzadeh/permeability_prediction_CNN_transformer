"""Plot binned test-set log-permeability errors by microstructure feature."""

from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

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
PLOT_SPLITS = ("train", "validation", "test")
SPLIT_MARKERS = {"train": "s", "validation": "^", "test": "o"}
BIN_COUNT = 30
OUTPUT_DIR = ROOT / "figs" / "results_analysis_figs"
MODEL_COLORS = {
    model: plt.get_cmap("tab10")(index)
    for index, model in enumerate(MODELS)
}

NON_FEATURE_COLUMNS = {
    "dataset_split",
    "vti_file_name",
    "image filename",
    "depth",
    "resolution_microns",
    "resolution_m",
    "image_shape",
    "processing_date",
    "overall_status",
}
NON_FEATURE_PREFIXES = (
    "status_",
    "iterations_",
    "residual_",
    "lbm_",
    "pnm_permeability_",
    "fem_permeability_",
    "predicted_",
)


def _feature_units(column: str) -> tuple[str, float]:
    name = column.casefold()
    if any(
        pnm_length in name
        for pnm_length in (
            "_pnm_avg_pore_diameter",
            "_pnm_avg_throat_diameter",
            "_pnm_avg_throat_length",
        )
    ):
        return "mm", 1000.0
    if name.startswith("mil_") and "_mm_" in name:
        return "mm", 1.0
    if name.endswith("_m2_per_m3"):
        return "m²/m³", 1.0
    if name.endswith("_per_cm3"):
        return "cm⁻³", 1.0
    if name.endswith("_g_per_cm3"):
        return "g/cm³", 1.0
    if name.endswith("_cm3"):
        return "cm³", 1.0
    if name.endswith("_avg_pore_volume"):
        return "m³", 1.0
    if name.endswith("_avg_pore_surface_area") or name.endswith(
        "_avg_throat_area"
    ):
        return "m²", 1.0
    if name in {"total_voxels", "solid_voxels"} or name.startswith(
        "spherical_ice_cluster_pix_"
    ):
        return "voxels", 1.0
    if any(
        token in name
        for token in (
            "_num_pores",
            "_num_throats",
            "_num_cluster",
            "_connections",
            "_cluster_size",
        )
    ):
        return "count", 1.0
    return "–", 1.0


def _feature_name(column: str) -> str:
    name = column
    for suffix in (
        "_m2_per_m3",
        "_per_cm3",
        "_g_per_cm3",
        "_cm3",
    ):
        if name.casefold().endswith(suffix):
            name = name[: -len(suffix)]
            break
    name = name.replace("_mm_", "_").replace("_", " ")
    name = re.sub(r"\bice\b", "solid", name, flags=re.IGNORECASE)
    name = re.sub(r"\bair\b", "void", name, flags=re.IGNORECASE)
    return name[0].upper() + name[1:]


def _discover_features(path: Path) -> tuple[dict[str, object], ...]:
    columns = pd.read_excel(
        path, sheet_name="Predictions", nrows=0
    ).columns
    features = []
    for column in columns:
        normalized = str(column).casefold()
        if normalized in NON_FEATURE_COLUMNS or normalized.startswith(
            NON_FEATURE_PREFIXES
        ):
            continue
        unit, scale = _feature_units(str(column))
        features.append(
            {
                "key": re.sub(r"[^a-z0-9]+", "_", normalized).strip("_"),
                "label": f"[{unit}] {_feature_name(str(column))}",
                "columns": (column,),
                "scale": scale,
            }
        )
    if not features:
        raise ValueError(f"No microstructure features found in {path}.")
    return tuple(features)


def _read_predictions(
    path: Path, feature_columns: list[str], scenario: str
) -> pd.DataFrame:
    permeability_columns = [
        column
        for direction in DIRECTIONS
        for column in (
            f"fem_permeability_{direction}_m2",
            f"predicted_fem_permeability_{direction}_m2",
        )
    ]
    required_columns = [
        "dataset_split",
        "depth",
        *feature_columns,
        *permeability_columns,
    ]
    data = pd.read_excel(
        path, sheet_name="Predictions", usecols=required_columns
    )
    data = filter_predictions_by_depth(data, path)
    split_names = data["dataset_split"]
    if split_names.isna().any():
        raise ValueError(f"Missing dataset_split values in {path}.")
    data["dataset_split"] = split_names.astype(str).str.strip().str.casefold()
    splits = ("test",) if scenario == "scenario-I" else PLOT_SPLITS
    present_splits = set(data["dataset_split"])
    missing_splits = sorted(set(splits) - present_splits)
    unexpected_splits = sorted(present_splits - set(PLOT_SPLITS))
    if missing_splits or unexpected_splits:
        raise ValueError(
            f"Invalid split labels in {path}; missing={missing_splits}, "
            f"unexpected={unexpected_splits}."
        )
    data = data.loc[data["dataset_split"].isin(splits)].copy()
    if data.empty:
        raise ValueError(f"No rows for splits {splits} found in {path}.")

    for column in feature_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    for column in permeability_columns:
        values = pd.to_numeric(data[column], errors="coerce")
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(
                f"Missing or non-finite values in column {column!r} in {path}."
            )
        data[column] = values
    return data


def _feature_values(
    data: pd.DataFrame, feature: dict[str, object]
) -> np.ndarray:
    columns = feature["columns"]
    values = data.loc[:, columns].to_numpy(dtype=float)
    if len(columns) == 1:
        return values[:, 0] * feature["scale"]
    valid_rows = np.isfinite(values).all(axis=1)
    means = np.full(len(data), np.nan)
    means[valid_rows] = values[valid_rows].mean(axis=1)
    return means * feature["scale"]


def _mean_error_per_bin(
    feature_values: np.ndarray,
    errors: np.ndarray,
    bin_edges: np.ndarray,
) -> np.ndarray:
    bin_indices = np.searchsorted(bin_edges, feature_values, side="right") - 1
    bin_indices[feature_values == bin_edges[-1]] = BIN_COUNT - 1
    valid = (bin_indices >= 0) & (bin_indices < BIN_COUNT)
    counts = np.bincount(bin_indices[valid], minlength=BIN_COUNT)
    error_sums = np.bincount(
        bin_indices[valid], weights=errors[valid], minlength=BIN_COUNT
    )
    means = np.full(BIN_COUNT, np.nan)
    np.divide(error_sums, counts, out=means, where=counts > 0)
    return means


def _majority_split_per_bin(
    feature_values: np.ndarray,
    split_labels: np.ndarray,
    bin_edges: np.ndarray,
) -> np.ndarray:
    split_counts = np.vstack(
        [
            np.histogram(
                feature_values[split_labels == split], bins=bin_edges
            )[0]
            for split in PLOT_SPLITS
        ]
    )
    return np.argmax(split_counts, axis=0)


def _mean_directional_log_error(data: pd.DataFrame) -> np.ndarray:
    target_columns = [
        f"fem_permeability_{direction}_m2" for direction in DIRECTIONS
    ]
    prediction_columns = [
        f"predicted_fem_permeability_{direction}_m2"
        for direction in DIRECTIONS
    ]
    targets = data.loc[:, target_columns].to_numpy(dtype=float)
    predictions = data.loc[:, prediction_columns].to_numpy(dtype=float)
    if (targets <= 0).any() or (predictions <= 0).any():
        raise ValueError(
            "Ground-truth and predicted permeability values must be positive "
            "to calculate log10 errors."
        )
    return np.abs(np.log10(predictions) - np.log10(targets)).mean(axis=1)


def _plot_feature(
    scenario: str,
    feature: dict[str, object],
    model_data: dict[str, pd.DataFrame],
) -> None:
    model_feature_values = {
        model: _feature_values(data, feature)
        for model, data in model_data.items()
    }
    all_feature_values = np.concatenate(
        [
            values[np.isfinite(values)]
            for values in model_feature_values.values()
        ]
    )
    if all_feature_values.size == 0:
        raise ValueError(
            f"No finite values for feature {feature['key']!r} in {scenario}."
        )
    minimum = float(all_feature_values.min())
    maximum = float(all_feature_values.max())
    if minimum == maximum:
        padding = max(abs(minimum) * 0.01, 0.5)
        bin_edges = np.linspace(
            minimum - padding, maximum + padding, BIN_COUNT + 1
        )
    else:
        bin_edges = np.linspace(minimum, maximum, BIN_COUNT + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    fig, axis = plt.subplots(figsize=(10, 6))
    for model in MODELS:
        data = model_data[model]
        all_x_values = model_feature_values[model]
        valid_rows = np.isfinite(all_x_values)
        if not valid_rows.any():
            print(
                f"No finite {feature['key']} values for "
                f"{scenario}/{model}; skipping this curve."
            )
            continue
        if not valid_rows.all():
            print(
                f"Excluded {int((~valid_rows).sum())} rows with invalid "
                f"{feature['key']} values for {scenario}/{model}."
            )
        x_values = all_x_values[valid_rows]
        errors = _mean_directional_log_error(data.loc[valid_rows])
        mean_errors = _mean_error_per_bin(x_values, errors, bin_edges)
        occupied_bins = np.isfinite(mean_errors)

        axis.plot(
            bin_centers[occupied_bins],
            mean_errors[occupied_bins],
            color=MODEL_COLORS[model],
            marker="o" if scenario == "scenario-I" else None,
            markersize=3,
            linewidth=1.4,
        )

        if scenario != "scenario-I":
            valid_splits = data["dataset_split"].to_numpy()[valid_rows]
            dominant_splits = _majority_split_per_bin(
                x_values, valid_splits, bin_edges
            )
            dominant_splits = dominant_splits[occupied_bins]
            occupied_centers = bin_centers[occupied_bins]
            occupied_means = mean_errors[occupied_bins]
            for split_index, split in enumerate(PLOT_SPLITS):
                dominant_bins = dominant_splits == split_index
                axis.scatter(
                    occupied_centers[dominant_bins],
                    occupied_means[dominant_bins],
                    color=MODEL_COLORS[model],
                    marker=SPLIT_MARKERS[split],
                    s=24,
                    zorder=3,
                )

    axis.set_xlabel(feature["label"])
    axis.set_ylabel("Directional Mean MAE Log10(K)")
    split_title = (
        "Test set"
        if scenario == "scenario-I"
        else "Train, validation, and test sets"
    )
    feature_title = str(feature["label"]).split("] ", maxsplit=1)[-1]
    scenario_title = scenario[0].upper() + scenario[1:]
    axis.set_title(
        f"{scenario_title} — {feature_title} ({split_title})"
    )
    axis.grid(linestyle="--", alpha=0.3)
    axis.spines[["top", "right"]].set_visible(False)
    model_handles = [
        Line2D([0], [0], color=MODEL_COLORS[model], linewidth=2, label=model)
        for model in MODELS
    ]
    fig.legend(
        handles=model_handles,
        title="Model",
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=len(MODELS),
        frameon=False,
    )
    if scenario != "scenario-I":
        split_handles = [
            Line2D(
                [0],
                [0],
                color="black",
                marker=SPLIT_MARKERS[split],
                markerfacecolor="black",
                markeredgecolor="black",
                linewidth=1.5,
                label=split.title(),
            )
            for split in PLOT_SPLITS
        ]
        fig.legend(
            handles=split_handles,
            title="Majority split per bin",
            loc="lower center",
            bbox_to_anchor=(0.5, 0.01),
            ncol=len(PLOT_SPLITS),
            frameon=True,
            framealpha=1.0,
            edgecolor="black",
        )
        fig.tight_layout(rect=(0, 0.1, 1, 0.9))
    else:
        fig.tight_layout(rect=(0, 0, 1, 0.9))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = (
        OUTPUT_DIR
        / f"{scenario}_{feature['key']}_mean_xyz_log10_error.png"
    )
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to {output_path}")


def main() -> None:
    first_path = (
        ROOT
        / "checkpoints"
        / SCENARIOS[0]
        / MODELS[0]
        / f"{MODELS[0]}_predictions.xlsx"
    )
    if not first_path.is_file():
        raise FileNotFoundError(f"Missing prediction workbook: {first_path}")
    features = _discover_features(first_path)
    feature_columns = [feature["columns"][0] for feature in features]
    print(f"Plotting {len(features)} microstructure features.")

    for scenario in SCENARIOS:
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
            model_data[model] = _read_predictions(
                path, feature_columns, scenario
            )

        for feature in features:
            _plot_feature(scenario, feature, model_data)


if __name__ == "__main__":
    main()