"""Plot microstructure-feature UMAPs and test-set permeability errors."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib.colors import Normalize
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prediction_plot_utils import filter_predictions_by_depth


ROOT = Path(__file__).resolve().parent
SCENARIOS = ("scenario-I", "scenario-II", "scenario-III")
SPLITS = ("train", "validation", "test")
SPLIT_LABELS = ("Train", "Validation", "Test")
SPLIT_COLORS = ("#4C78A8", "#F2CF5B", "#E45756")
PREDICTION_MODEL = "convit3d"

FEM_PERMEABILITY_COLUMNS = (
    "fem_permeability_x_m2",
    "fem_permeability_y_m2",
    "fem_permeability_z_m2",
)

UMAP_SCENARIO = "scenario-I"
UMAP_FEATURES = (
    ("air_PNM_avg_throat_length", "Mean air-PNM throat length"),
    ("air_PNM_coordination_number", "Air-PNM coordination number"),
    ("air_PNM_max_cluster_size", "Air-PNM maximum cluster size"),
    ("euler_density_per_cm3", "Euler density"),
    ("specific_surface_area_m2_per_m3", "Specific surface area"),
    ("porosity", "Porosity"),
    ("mil_mean_mm_ice", "Mean ice-phase MIL"),
)
UMAP_RANDOM_STATE = 42
UMAP_OUTPUT_FILENAME = "umap_microstructural_features_scenario-I.png"
UMAP_TEST_ERROR_OUTPUT_FILENAME = "umap_test_errors_scenario-II_III.png"
UMAP_PANEL_TITLES = (
    "(a) Ground truth",
    "(b) Scenario II",
    "(c) Scenario III",
)
UMAP_TEST_ERROR_SCENARIOS = ("scenario-II", "scenario-III")
UMAP_TEST_ERROR_MODELS = (
    ("convit3d", "ConViT"),
    ("resnet34_3d", "ResNet-34"),
)
DIRECTIONS = ("x", "y", "z")
UMAP_COLOR_LIMIT_PERCENTILES = (5, 95)


def _prediction_file(scenario: str) -> Path:
    scenario_dir = ROOT / "checkpoints" / scenario
    files = sorted(scenario_dir.rglob("*_predictions.xlsx"))
    if not files:
        raise FileNotFoundError(
            f"No *_predictions.xlsx workbook found under {scenario_dir}."
        )
    selected_file = (
        scenario_dir
        / PREDICTION_MODEL
        / f"{PREDICTION_MODEL}_predictions.xlsx"
    )
    if selected_file.is_file():
        return selected_file
    if len(files) == 1:
        return files[0]
    raise ValueError(
        f"Found multiple prediction workbooks for {scenario}, but "
        f"{selected_file} is missing: "
        f"{', '.join(str(path) for path in files)}"
    )


def _read_umap_data(path: Path) -> pd.DataFrame:
    feature_columns = [column for column, _ in UMAP_FEATURES]
    data = pd.read_excel(
        path,
        sheet_name="Predictions",
        usecols=[
            "vti_file_name",
            "dataset_split",
            "depth",
            *feature_columns,
            *FEM_PERMEABILITY_COLUMNS,
        ],
    )
    data = filter_predictions_by_depth(data, path)
    sample_names = data["vti_file_name"]
    if sample_names.isna().any():
        raise ValueError(f"Missing vti_file_name values in {path}.")
    data["vti_file_name"] = sample_names.astype(str).str.strip()
    if data["vti_file_name"].eq("").any() or data["vti_file_name"].duplicated().any():
        raise ValueError(
            f"vti_file_name values must be non-empty and unique in {path}."
        )
    feature_values = data.loc[:, feature_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    if not np.isfinite(feature_values.to_numpy(dtype=float)).all():
        raise ValueError(
            f"Missing or non-finite UMAP feature values in {path}."
        )
    permeability_values = data.loc[:, FEM_PERMEABILITY_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    )
    permeability_array = permeability_values.to_numpy(dtype=float)
    if not np.isfinite(permeability_array).all() or (
        permeability_array <= 0
    ).any():
        raise ValueError(
            f"FEM permeability values must be finite and positive in {path}."
        )
    split_names = data["dataset_split"]
    if split_names.isna().any():
        raise ValueError(f"Missing dataset_split values in {path}.")
    data["dataset_split"] = (
        split_names.astype(str).str.strip().str.casefold()
    )
    present_splits = set(data["dataset_split"])
    unexpected_splits = sorted(present_splits - set(SPLITS))
    missing_splits = sorted(set(SPLITS) - present_splits)
    if unexpected_splits or missing_splits:
        raise ValueError(
            f"Invalid split labels in {path}; "
            f"missing={missing_splits}, unexpected={unexpected_splits}."
        )
    data.loc[:, feature_columns] = feature_values
    data.loc[:, FEM_PERMEABILITY_COLUMNS] = permeability_values
    return data


def _align_umap_data_to_reference(
    data: pd.DataFrame, reference_sample_names: np.ndarray, scenario: str
) -> pd.DataFrame:
    indexed_data = data.set_index("vti_file_name")
    if not indexed_data.index.is_unique:
        raise ValueError(f"Sample IDs in {scenario} must be unique.")
    sample_names = indexed_data.index
    reference_names = set(reference_sample_names)
    scenario_names = set(sample_names)
    if reference_names != scenario_names:
        missing_names = sorted(reference_names - scenario_names)
        extra_names = sorted(scenario_names - reference_names)
        raise ValueError(
            f"Sample IDs in {scenario} do not match the reference scenario; "
            f"missing={missing_names[:5]}, extra={extra_names[:5]}."
        )
    return indexed_data.loc[reference_sample_names].reset_index()


def _mean_directional_log_permeability(data: pd.DataFrame) -> np.ndarray:
    permeability_values = data.loc[
        :, FEM_PERMEABILITY_COLUMNS
    ].to_numpy(dtype=float)
    if not np.isfinite(permeability_values).all() or (
        permeability_values <= 0
    ).any():
        raise ValueError("FEM permeability values must be finite and positive.")
    return np.log10(permeability_values).mean(axis=1)


def _mean_directional_log_mae(
    data: pd.DataFrame, prediction_columns: tuple[str, ...]
) -> np.ndarray:
    target_values = data.loc[:, FEM_PERMEABILITY_COLUMNS].to_numpy(dtype=float)
    prediction_values = data.loc[:, prediction_columns].to_numpy(dtype=float)
    if (
        not np.isfinite(target_values).all()
        or not np.isfinite(prediction_values).all()
        or (target_values <= 0).any()
        or (prediction_values <= 0).any()
    ):
        raise ValueError(
            "Ground-truth and predicted permeability values must be finite "
            "and positive to calculate log10 errors."
        )
    return np.abs(
        np.log10(prediction_values) - np.log10(target_values)
    ).mean(axis=1)


def _robust_color_limits(values: np.ndarray) -> tuple[float, float]:
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Color values must be non-empty and finite.")
    lower, upper = np.percentile(values, UMAP_COLOR_LIMIT_PERCENTILES)
    if lower == upper:
        lower = float(values.min())
        upper = float(values.max())
    if lower == upper:
        padding = max(abs(float(lower)), 1.0) * np.finfo(float).eps
        lower -= padding
        upper += padding
    return float(lower), float(upper)


def _prediction_error_color_limits(
    scenario_predictions: dict[str, np.ndarray],
) -> tuple[float, float]:
    error_values = np.concatenate(
        [
            scenario_predictions[model]
            for model, _ in UMAP_TEST_ERROR_MODELS
        ]
    )
    return _robust_color_limits(error_values)


def _select_convit_error_annotation_indices(
    coordinates: np.ndarray, errors: np.ndarray
) -> tuple[int, int]:
    below_threshold = np.flatnonzero(
        (coordinates[:, 1] <2.5) & (coordinates[:, 0] > 13) & (errors < 0.1)
    )
    above_threshold = np.flatnonzero(
        (coordinates[:, 1] < -4) & (errors > 0.45)
    )
    if below_threshold.size == 0 or above_threshold.size == 0:
        raise ValueError(
            "Scenario-II ConViT test data must include points with UMAP 2 "
            "< -2 and directional mean MAE log10(k) below 0.5 and above 0.4."
        )
    low_error_index = below_threshold[
        np.argmax(coordinates[below_threshold, 1])
    ]
    high_error_index = above_threshold[
        np.argmax(coordinates[above_threshold, 1])
    ]
    return int(low_error_index), int(high_error_index)


def _select_resnet_error_annotation_indices(
    coordinates: np.ndarray, errors: np.ndarray
) -> tuple[int, int]:
    below_threshold = np.flatnonzero(
        (coordinates[:, 1] < 2) & (errors < 0.2)
    )
    above_threshold = np.flatnonzero(
        (coordinates[:, 1] < -2) & (errors > 0.5)
    )
    if below_threshold.size == 0 or above_threshold.size == 0:
        raise ValueError(
            "Scenario-III ResNet-34 test data must include points with UMAP 1 "
            "< -8 with MAE below 0.3, and UMAP 1 < -7 with MAE above 0.5."
        )
    low_error_index = below_threshold[
        np.argmax(coordinates[below_threshold, 0])
    ]
    high_error_index = above_threshold[
        np.argmax(coordinates[above_threshold, 0])
    ]
    return int(low_error_index), int(high_error_index)


def _read_test_umap_predictions(scenario: str, model: str) -> pd.DataFrame:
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
    prediction_columns = tuple(
        f"predicted_fem_permeability_{direction}_m2"
        for direction in DIRECTIONS
    )
    data = pd.read_excel(
        path,
        sheet_name="Predictions",
        usecols=[
            "vti_file_name",
            "dataset_split",
            "depth",
            *FEM_PERMEABILITY_COLUMNS,
            *prediction_columns,
        ],
    )
    data = filter_predictions_by_depth(data, path)
    sample_names = data["vti_file_name"]
    if sample_names.isna().any():
        raise ValueError(f"Missing vti_file_name values in {path}.")
    data["vti_file_name"] = sample_names.astype(str).str.strip()
    if (
        data["vti_file_name"].eq("").any()
        or data["vti_file_name"].duplicated().any()
    ):
        raise ValueError(
            f"vti_file_name values must be non-empty and unique in {path}."
        )
    split_names = data["dataset_split"]
    if split_names.isna().any():
        raise ValueError(f"Missing dataset_split values in {path}.")
    data["dataset_split"] = (
        split_names.astype(str).str.strip().str.casefold()
    )
    unexpected_splits = sorted(set(data["dataset_split"]) - set(SPLITS))
    if unexpected_splits:
        raise ValueError(
            f"Unexpected dataset_split values in {path}: {unexpected_splits}."
        )
    data = data.loc[data["dataset_split"] == "test"].copy()
    if data.empty:
        raise ValueError(f"No test predictions found in {path}.")

    permeability_columns = (*FEM_PERMEABILITY_COLUMNS, *prediction_columns)
    for column in permeability_columns:
        values = pd.to_numeric(data[column], errors="coerce")
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(
                f"Missing or non-finite values in column {column!r} in {path}."
            )
        data[column] = values
    return data.set_index("vti_file_name")


def _plot_feature_umap(
    scenario_data: dict[str, pd.DataFrame],
) -> tuple[np.ndarray, np.ndarray]:
    try:
        import umap
        from sklearn.preprocessing import StandardScaler
    except ImportError as error:
        raise ImportError(
            "Creating the UMAP requires umap-learn. Install it with "
            "'python -m pip install -r requirements-fig_umap.txt'."
        ) from error

    feature_columns = [column for column, _ in UMAP_FEATURES]
    reference_data = scenario_data[UMAP_SCENARIO]
    if len(reference_data) < 3:
        raise ValueError(
            f"At least three samples are required for {UMAP_SCENARIO} UMAP."
        )
    reference_sample_names = reference_data["vti_file_name"].to_numpy()
    feature_values = reference_data.loc[:, feature_columns].to_numpy(dtype=float)
    scaled_features = StandardScaler().fit_transform(feature_values)
    embedding = umap.UMAP(
        n_components=2,
        n_neighbors=min(15, len(reference_data) - 1),
        min_dist=0.1,
        random_state=UMAP_RANDOM_STATE,
    ).fit_transform(scaled_features)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.subplots_adjust(top=0.78)
    first_axis_position = axes[0].get_position()
    colorbar_axis = fig.add_axes(
        [
            first_axis_position.x0,
            first_axis_position.y1 + 0.17,
            first_axis_position.width,
            0.025,
        ]
    )
    for axis, scenario, title in zip(axes, SCENARIOS, UMAP_PANEL_TITLES):
        data = _align_umap_data_to_reference(
            scenario_data[scenario], reference_sample_names, scenario
        )
        if scenario == UMAP_SCENARIO:
            points = axis.scatter(
                embedding[:, 0],
                embedding[:, 1],
                c=_mean_directional_log_permeability(data),
                cmap="viridis",
                s=14,
                alpha=0.85,
                linewidths=0,
            )
            colorbar = fig.colorbar(
                points,
                cax=colorbar_axis,
                orientation="horizontal",
            )
            colorbar.ax.xaxis.set_label_position("top")
            colorbar.set_label("Mean directional log10(k)")
        else:
            for split, label, color in zip(
                SPLITS, SPLIT_LABELS, SPLIT_COLORS
            ):
                split_rows = data["dataset_split"].to_numpy() == split
                axis.scatter(
                    embedding[split_rows, 0],
                    embedding[split_rows, 1],
                    color=color,
                    label=label,
                    s=14,
                    alpha=0.85,
                    linewidths=1,
                )
        axis.set_xlabel("UMAP 1")
        axis.set_ylabel("UMAP 2")
        axis.set_title(title)
        axis.grid(linestyle="--", alpha=0.5, color="black")
        axis.spines[["top", "right"]].set_visible(False)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        title="Dataset split",
        loc="upper center",
        ncol=len(SPLITS),
        frameon=True,
        bbox_to_anchor=(0.6, 1)
    )
    #fig.suptitle("Microstructural feature UMAPs", y=0.99)
    #fig.tight_layout()

    output_path = ROOT / "figs" / UMAP_OUTPUT_FILENAME
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved UMAP to {output_path}")
    return reference_sample_names, embedding


def _plot_test_error_umap(
    scenario_data: dict[str, pd.DataFrame],
    reference_sample_names: np.ndarray,
    embedding: np.ndarray,
) -> None:
    aligned_scenarios = {
        scenario: _align_umap_data_to_reference(
            scenario_data[scenario], reference_sample_names, scenario
        )
        for scenario in UMAP_TEST_ERROR_SCENARIOS
    }
    test_data = {}
    prediction_columns = {
        model: tuple(
            f"predicted_fem_permeability_{direction}_m2"
            for direction in DIRECTIONS
        )
        for model, _ in UMAP_TEST_ERROR_MODELS
    }

    for scenario, aligned_data in aligned_scenarios.items():
        test_rows = aligned_data["dataset_split"].to_numpy() == "test"
        scenario_test_data = aligned_data.loc[test_rows].copy()
        if scenario_test_data.empty:
            raise ValueError(f"No test samples found for {scenario}.")
        sample_names = scenario_test_data["vti_file_name"].to_numpy()
        scenario_predictions = {}
        for model, _ in UMAP_TEST_ERROR_MODELS:
            predictions = _read_test_umap_predictions(scenario, model)
            if not predictions.index.difference(sample_names).empty or not pd.Index(
                sample_names
            ).difference(predictions.index).empty:
                raise ValueError(
                    f"{scenario}/{model} predictions do not match the "
                    "UMAP test samples."
                )
            predictions = predictions.loc[sample_names]
            if not np.allclose(
                predictions.loc[:, FEM_PERMEABILITY_COLUMNS].to_numpy(
                    dtype=float
                ),
                scenario_test_data.loc[
                    :, FEM_PERMEABILITY_COLUMNS
                ].to_numpy(dtype=float),
                rtol=1e-12,
                atol=0,
            ):
                raise ValueError(
                    f"FEM permeability values in {scenario}/{model} do not "
                    "match the UMAP reference data."
                )
            errors = _mean_directional_log_mae(
                predictions, prediction_columns[model]
            )
            scenario_predictions[model] = errors
        test_data[scenario] = (
            sample_names,
            scenario_test_data,
            scenario_predictions,
        )

    fig, axes = plt.subplots(
        2,
        6,
        figsize=(14, 8),
        gridspec_kw={"width_ratios": (1, 0.05, 1, 0.05, 1, 0.05)},
    )
    fig.subplots_adjust(
        left=0.07, right=0.98, top=0.89, bottom=0.09, wspace=0.35, hspace=0.32
    )
    panel_index = 0
    for row_index, (scenario, scenario_label) in enumerate(
        zip(UMAP_TEST_ERROR_SCENARIOS, ("Scenario II", "Scenario III"))
    ):
        sample_names, scenario_test_data, scenario_predictions = test_data[
            scenario
        ]
        reference_positions = pd.Index(reference_sample_names).get_indexer(
            sample_names
        )
        if (reference_positions < 0).any():
            raise ValueError(
                f"Test samples in {scenario} are missing from the UMAP "
                "reference embedding."
            )
        coordinates = embedding[reference_positions]
        ground_truth = _mean_directional_log_permeability(scenario_test_data)
        convit_model, convit_label = UMAP_TEST_ERROR_MODELS[0]
        resnet_model, resnet_label = UMAP_TEST_ERROR_MODELS[1]
        panels = (
            ("FEM (ground truth)", ground_truth, "viridis"),
            (
                f"{convit_label} directional mean MAE log10(k)",
                scenario_predictions[convit_model],
                "magma",
            ),
            (
                f"{resnet_label} directional mean MAE log10(k)",
                scenario_predictions[resnet_model],
                "magma",
            ),
        )
        prediction_error_limits = _prediction_error_color_limits(
            scenario_predictions
        )
        annotation_indices = None
        if row_index == 0:
            annotation_indices = _select_convit_error_annotation_indices(
                coordinates, scenario_predictions[convit_model]
            )
        elif row_index == 1:
            annotation_indices = _select_resnet_error_annotation_indices(
                coordinates, scenario_predictions[resnet_model]
            )
        if annotation_indices is not None:
            convit_errors = scenario_predictions[convit_model]
            for point_index, color in zip(annotation_indices, ("blue", "red")):
                print(
                    f"{scenario_label} {color} arrow: "
                    f"image={sample_names[point_index]}, "
                    f"ConViT directional mean MAE log10(k)="
                    f"{convit_errors[point_index]:.4f}"
                )
        for column_index, (title, values, colormap) in enumerate(panels):
            axis = axes[row_index, column_index * 2]
            colorbar_axis = axes[row_index, column_index * 2 + 1]
            colorbar_position = colorbar_axis.get_position()
            colorbar_axis.set_position(
                (
                    colorbar_position.x0 - 0.016,
                    colorbar_position.y0,
                    colorbar_position.width,
                    colorbar_position.height,
                )
            )
            if column_index == 0:
                vmin, vmax = _robust_color_limits(values)
            else:
                vmin, vmax = prediction_error_limits
            points = axis.scatter(
                coordinates[:, 0],
                coordinates[:, 1],
                c=values,
                cmap=colormap,
                norm=Normalize(vmin=vmin, vmax=vmax, clip=True),
                s=14,
                alpha=0.85,
                linewidths=0,
            )
            fig.colorbar(points, cax=colorbar_axis)
            if annotation_indices is not None and column_index in (1, 2):
                for point_index, color, text_offset in (
                    (annotation_indices[0], "blue", (40, 30)),
                    (annotation_indices[1], "red", (40, 10)),
                ):
                    axis.annotate(
                        f"MAE = {values[point_index]:.4f}",
                        xy=coordinates[point_index],
                        xytext=text_offset,
                        textcoords="offset points",
                        color=color,
                        fontsize=8,
                        fontweight="bold",
                        arrowprops={
                            "arrowstyle": "->",
                            "color": color,
                            "linewidth": 1.5,
                        },
                        bbox={
                            "boxstyle": "round,pad=0.2",
                            "facecolor": "white",
                            "edgecolor": color,
                            "alpha": 0.85,
                        },
                    )
            axis.set_title(f"({chr(ord('a') + panel_index)}) {title}")
            axis.set_xlabel("UMAP 1")
            axis.set_ylabel(
                f"{scenario_label} test set\nUMAP 2"
                if column_index == 0
                else ""
            )
            axis.grid(linestyle="--", alpha=0.5, color="black")
            axis.spines[["top", "right"]].set_visible(False)
            panel_index += 1

    fig.suptitle(
        "Scenario II and III test-set permeability on the shared feature UMAP"
    )
    output_path = ROOT / "figs" / UMAP_TEST_ERROR_OUTPUT_FILENAME
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved UMAP test-error figure to {output_path}")


def main() -> None:
    umap_data_by_scenario = {
        scenario: _read_umap_data(_prediction_file(scenario))
        for scenario in SCENARIOS
    }
    reference_sample_names, embedding = _plot_feature_umap(
        umap_data_by_scenario
    )
    _plot_test_error_umap(
        umap_data_by_scenario, reference_sample_names, embedding
    )


if __name__ == "__main__":
    main()