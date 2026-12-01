"""Plot binned test-set log-permeability errors by microstructure feature."""

from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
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
BIN_COUNT = 30
OUTPUT_DIR = ROOT / "figs" / "results_test_only"
SUMMARY_OUTPUT_DIR = ROOT / "figs" / "results_test_only_summary"
SUMMARY_FEATURE_GROUPS = (
    (
        "void_pnm_features",
        "Void PNM Features",
        (
            "air_pnm_avg_throat_length",
            "air_pnm_coordination_number",
            "air_pnm_max_cluster_size",
        ),
    ),
    (
        "porosity_euler_ssa",
        "Porosity, Euler Density, and SSA",
        (
            "porosity",
            "euler_density_per_cm3",
            "specific_surface_area_m2_per_m3",
        ),
    ),
)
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
    path: Path, feature_columns: list[str]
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
    present_splits = set(data["dataset_split"])
    unexpected_splits = sorted(
        present_splits - {"train", "validation", "test"}
    )
    if unexpected_splits:
        raise ValueError(
            f"Unexpected split labels in {path}: {unexpected_splits}."
        )
    data = data.loc[data["dataset_split"] == "test"].copy()
    if data.empty:
        raise ValueError(f"No test-set rows found in {path}.")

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


def _plot_feature_curves(
    axis: Axes,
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
            marker="o",
            markersize=3,
            linewidth=1.4,
        )


def _plot_feature(
    scenario: str,
    feature: dict[str, object],
    model_data: dict[str, pd.DataFrame],
) -> None:
    fig, axis = plt.subplots(figsize=(10, 6))
    _plot_feature_curves(axis, scenario, feature, model_data)
    axis.set_xlabel(feature["label"])
    axis.set_ylabel("Directional Mean MAE Log10(K)")
    split_title = "Test set"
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
    fig.tight_layout(rect=(0, 0, 1, 0.9))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = (
        OUTPUT_DIR
        / f"{scenario}_{feature['key']}_mean_xyz_log10_error.png"
    )
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to {output_path}")


def _plot_summary_figures(
    feature_by_key: dict[str, dict[str, object]],
    model_data_by_scenario: dict[str, dict[str, pd.DataFrame]],
) -> None:
    model_handles = [
        Line2D([0], [0], color=MODEL_COLORS[model], linewidth=2, label=model)
        for model in MODELS
    ]
    for output_name, title, feature_keys in SUMMARY_FEATURE_GROUPS:
        missing_features = [
            key for key in feature_keys if key not in feature_by_key
        ]
        if missing_features:
            raise ValueError(
                f"Missing features for summary {output_name}: {missing_features}."
            )

        fig, axes = plt.subplots(3, 3, figsize=(18, 12))
        for row_index, feature_key in enumerate(feature_keys):
            feature = feature_by_key[feature_key]
            for scenario_index, scenario in enumerate(SCENARIOS):
                axis = axes[row_index, scenario_index]
                _plot_feature_curves(
                    axis, scenario, feature, model_data_by_scenario[scenario]
                )
                axis.set_xlabel(feature["label"])
                axis.set_ylabel("Directional Mean MAE Log10(K)")
                scenario_title = scenario[0].upper() + scenario[1:]
                panel_label = chr(
                    ord("a") + row_index * len(SCENARIOS) + scenario_index
                )
                axis.set_title(f"{scenario_title} ({panel_label})")
                axis.grid(linestyle="--", alpha=0.3)
                axis.spines[["top", "right"]].set_visible(False)

        fig.suptitle(title, y=0.99)
        fig.legend(
            handles=model_handles,
            title="Model",
            loc="upper center",
            bbox_to_anchor=(0.5, 0.955),
            ncol=len(MODELS),
            frameon=False,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.9))

        SUMMARY_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_path = SUMMARY_OUTPUT_DIR / f"{output_name}_by_scenario.png"
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved summary figure to {output_path}")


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
    feature_by_key = {feature["key"]: feature for feature in features}
    feature_columns = [feature["columns"][0] for feature in features]
    print(f"Plotting {len(features)} microstructure features.")

    model_data_by_scenario = {}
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
            model_data[model] = _read_predictions(path, feature_columns)

        model_data_by_scenario[scenario] = model_data
        for feature in features:
            _plot_feature(scenario, feature, model_data)

    _plot_summary_figures(feature_by_key, model_data_by_scenario)


if __name__ == "__main__":
    main()