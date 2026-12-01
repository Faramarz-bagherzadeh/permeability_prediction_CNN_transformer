"""Add feature-based UMAP coordinates to the scenario III ConViT predictions."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
PREDICTION_FILE = (
    ROOT
    / "checkpoints"
    / "scenario-III"
    / "convit3d"
    / "convit3d_predictions.xlsx"
)
OUTPUT_FILE = (
    ROOT
    / "checkpoints"
    / "scenario-III"
    / "convit3d"
    / "convit3d_predictions_umap.xlsx"
)
PREDICTIONS_SHEET = "Predictions"
UMAP_FEATURES = (
    "air_PNM_avg_throat_length",
    "air_PNM_coordination_number",
    "air_PNM_max_cluster_size",
    "euler_density_per_cm3",
    "specific_surface_area_m2_per_m3",
    "porosity",
    "mil_mean_mm_ice",
)
UMAP_COLUMNS = ("umap_1", "umap_2")
UMAP_RANDOM_STATE = 42


def _compute_umap_coordinates(data: pd.DataFrame) -> np.ndarray:
    missing_columns = sorted(set(UMAP_FEATURES) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Missing UMAP feature columns: {missing_columns}.")

    feature_values = data.loc[:, UMAP_FEATURES].apply(
        pd.to_numeric, errors="coerce"
    )
    feature_array = feature_values.to_numpy(dtype=float)
    if not np.isfinite(feature_array).all():
        raise ValueError("UMAP features must be finite numeric values.")
    if len(feature_array) < 3:
        raise ValueError("At least three samples are required to compute UMAP.")

    try:
        import umap
        from sklearn.preprocessing import StandardScaler
    except ImportError as error:
        raise ImportError(
            "Computing UMAP requires umap-learn. Install it with "
            "'python -m pip install -r requirements-fig_umap.txt'."
        ) from error

    scaled_features = StandardScaler().fit_transform(feature_array)
    return umap.UMAP(
        n_components=2,
        n_neighbors=min(15, len(feature_array) - 1),
        min_dist=0.1,
        random_state=UMAP_RANDOM_STATE,
    ).fit_transform(scaled_features)


def _write_umap_columns(
    source_path: Path, output_path: Path, coordinates: np.ndarray
) -> None:
    if source_path.resolve() == output_path.resolve():
        raise ValueError("The UMAP output must not overwrite the source workbook.")
    if coordinates.ndim != 2 or coordinates.shape[1] != len(UMAP_COLUMNS):
        raise ValueError(
            f"UMAP coordinates must have shape (n_samples, {len(UMAP_COLUMNS)})."
        )
    if not np.isfinite(coordinates).all():
        raise ValueError("UMAP coordinates must be finite.")

    try:
        from openpyxl import load_workbook
    except ImportError as error:
        raise ImportError(
            "Writing UMAP results requires openpyxl. Install it with "
            "'python -m pip install openpyxl'."
        ) from error

    workbook = load_workbook(source_path)
    try:
        if PREDICTIONS_SHEET not in workbook.sheetnames:
            raise ValueError(
                f"Workbook {source_path} has no {PREDICTIONS_SHEET!r} sheet."
            )
        sheet = workbook[PREDICTIONS_SHEET]
        if sheet.max_row - 1 != len(coordinates):
            raise ValueError(
                f"Prediction row count in {source_path} does not match the "
                f"{len(coordinates)} UMAP coordinate rows."
            )

        headers = [cell.value for cell in sheet[1]]
        for column_name in UMAP_COLUMNS:
            if headers.count(column_name) > 1:
                raise ValueError(
                    f"Duplicate {column_name!r} columns in {PREDICTIONS_SHEET}."
                )
        column_positions = {}
        for column_name in UMAP_COLUMNS:
            if column_name in headers:
                column_positions[column_name] = headers.index(column_name) + 1
            else:
                column_positions[column_name] = sheet.max_column + 1
                sheet.cell(row=1, column=column_positions[column_name]).value = (
                    column_name
                )
                headers.append(column_name)

        for row_index, row_coordinates in enumerate(coordinates, start=2):
            for column_name, value in zip(UMAP_COLUMNS, row_coordinates):
                sheet.cell(
                    row=row_index, column=column_positions[column_name]
                ).value = float(value)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        workbook.save(output_path)
    finally:
        workbook.close()


def main() -> None:
    if not PREDICTION_FILE.is_file():
        raise FileNotFoundError(
            f"Missing scenario III ConViT prediction workbook: {PREDICTION_FILE}"
        )
    predictions = pd.read_excel(
        PREDICTION_FILE, sheet_name=PREDICTIONS_SHEET
    )
    coordinates = _compute_umap_coordinates(predictions)
    _write_umap_columns(PREDICTION_FILE, OUTPUT_FILE, coordinates)
    print(f"Saved scenario III ConViT UMAP predictions to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()