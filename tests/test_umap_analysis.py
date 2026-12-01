import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook

from umap_analysis import (
    UMAP_COLUMNS,
    UMAP_FEATURES,
    _compute_umap_coordinates,
    _write_umap_columns,
)


class UmapCoordinateTests(unittest.TestCase):
    def test_computes_two_coordinates_from_requested_features(self):
        data = pd.DataFrame(
            {
                feature: [1.0, 3.0, 5.0]
                for feature in UMAP_FEATURES
            }
        )
        expected = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])

        class FakeUmap:
            def __init__(self, **kwargs):
                self.options = kwargs

            def fit_transform(self, values):
                self.values = values
                return expected

        with patch.dict(
            sys.modules, {"umap": SimpleNamespace(UMAP=FakeUmap)}
        ):
            result = _compute_umap_coordinates(data)

        np.testing.assert_array_equal(result, expected)

    def test_rejects_non_finite_feature_values(self):
        data = pd.DataFrame(
            {feature: [1.0, np.nan, 3.0] for feature in UMAP_FEATURES}
        )

        with self.assertRaisesRegex(ValueError, "finite numeric"):
            _compute_umap_coordinates(data)


class UmapWorkbookTests(unittest.TestCase):
    def test_adds_coordinates_and_preserves_other_sheet(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            source_path = Path(temporary_directory) / "source.xlsx"
            output_path = Path(temporary_directory) / "output.xlsx"
            workbook = Workbook()
            predictions = workbook.active
            predictions.title = "Predictions"
            predictions.append(["sample", "value"])
            predictions.append(["one", 10])
            predictions.append(["two", 20])
            metrics = workbook.create_sheet("Metrics")
            metrics.append(["metric", "value"])
            metrics.append(["mae", 0.1])
            workbook.save(source_path)
            workbook.close()

            coordinates = np.array([[0.25, 1.5], [2.5, 3.75]])
            _write_umap_columns(source_path, output_path, coordinates)

            saved_workbook = load_workbook(output_path, data_only=True)
            saved_predictions = saved_workbook["Predictions"]
            self.assertEqual(
                [saved_predictions.cell(1, column).value for column in range(3, 5)],
                list(UMAP_COLUMNS),
            )
            np.testing.assert_allclose(
                [
                    [saved_predictions.cell(row, column).value for column in range(3, 5)]
                    for row in (2, 3)
                ],
                coordinates,
            )
            self.assertEqual(saved_workbook["Metrics"]["B2"].value, 0.1)
            saved_workbook.close()

    def test_rejects_coordinate_count_mismatch(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            source_path = Path(temporary_directory) / "source.xlsx"
            workbook = Workbook()
            workbook.active.title = "Predictions"
            workbook.active.append(["sample"])
            workbook.active.append(["one"])
            workbook.save(source_path)
            workbook.close()

            with self.assertRaisesRegex(ValueError, "row count"):
                _write_umap_columns(
                    source_path, Path(temporary_directory) / "output.xlsx",
                    np.zeros((2, 2)),
                )


if __name__ == "__main__":
    unittest.main()
