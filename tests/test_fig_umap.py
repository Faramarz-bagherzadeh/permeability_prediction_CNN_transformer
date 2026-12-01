import unittest

import numpy as np
import pandas as pd

from fig_umap import (
    FEM_PERMEABILITY_COLUMNS,
    _align_umap_data_to_reference,
    _mean_directional_log_mae,
    _mean_directional_log_permeability,
    _prediction_error_color_limits,
    _robust_color_limits,
    _select_convit_error_annotation_indices,
    _select_resnet_error_annotation_indices,
)


class MeanDirectionalLogPermeabilityTests(unittest.TestCase):
    def test_averages_log10_of_each_direction(self):
        data = pd.DataFrame(
            {
                FEM_PERMEABILITY_COLUMNS[0]: [1e-6],
                FEM_PERMEABILITY_COLUMNS[1]: [1e-8],
                FEM_PERMEABILITY_COLUMNS[2]: [1e-10],
            }
        )

        result = _mean_directional_log_permeability(data)

        np.testing.assert_allclose(result, [-8.0])

    def test_rejects_non_positive_permeability(self):
        data = pd.DataFrame(
            {
                FEM_PERMEABILITY_COLUMNS[0]: [1e-6],
                FEM_PERMEABILITY_COLUMNS[1]: [0.0],
                FEM_PERMEABILITY_COLUMNS[2]: [1e-10],
            }
        )

        with self.assertRaisesRegex(ValueError, "finite and positive"):
            _mean_directional_log_permeability(data)


class MeanDirectionalLogMaeTests(unittest.TestCase):
    def test_averages_absolute_log10_error_across_directions(self):
        prediction_columns = (
            "predicted_fem_permeability_x_m2",
            "predicted_fem_permeability_y_m2",
            "predicted_fem_permeability_z_m2",
        )
        data = pd.DataFrame(
            {
                FEM_PERMEABILITY_COLUMNS[0]: [1e-6],
                FEM_PERMEABILITY_COLUMNS[1]: [1e-8],
                FEM_PERMEABILITY_COLUMNS[2]: [1e-10],
                prediction_columns[0]: [1e-5],
                prediction_columns[1]: [1e-10],
                prediction_columns[2]: [1e-10],
            }
        )

        result = _mean_directional_log_mae(data, prediction_columns)

        np.testing.assert_allclose(result, [1.0])

    def test_rejects_non_positive_prediction_values(self):
        prediction_columns = (
            "predicted_fem_permeability_x_m2",
            "predicted_fem_permeability_y_m2",
            "predicted_fem_permeability_z_m2",
        )
        data = pd.DataFrame(
            {
                FEM_PERMEABILITY_COLUMNS[0]: [1e-6],
                FEM_PERMEABILITY_COLUMNS[1]: [1e-8],
                FEM_PERMEABILITY_COLUMNS[2]: [1e-10],
                prediction_columns[0]: [1e-5],
                prediction_columns[1]: [0.0],
                prediction_columns[2]: [1e-10],
            }
        )

        with self.assertRaisesRegex(ValueError, "finite and positive"):
            _mean_directional_log_mae(data, prediction_columns)


class RobustColorLimitTests(unittest.TestCase):
    def test_uses_fifth_and_ninety_fifth_percentiles(self):
        values = np.arange(100, dtype=float)

        limits = _robust_color_limits(values)

        np.testing.assert_allclose(limits, np.percentile(values, [5, 95]))

    def test_rejects_non_finite_color_values(self):
        with self.assertRaisesRegex(ValueError, "non-empty and finite"):
            _robust_color_limits(np.array([1.0, np.nan]))


class PredictionErrorColorLimitTests(unittest.TestCase):
    def test_shares_error_color_limits_across_models_within_scenario(self):
        scenario_predictions = {
            "convit3d": np.array([0.0, 1.0, 2.0]),
            "resnet34_3d": np.array([3.0, 4.0, 5.0]),
        }

        limits = _prediction_error_color_limits(scenario_predictions)
        expected = _robust_color_limits(np.array([0, 1, 2, 3, 4, 5]))

        self.assertEqual(limits, expected)


class ConvitErrorAnnotationTests(unittest.TestCase):
    def test_selects_scenario_ii_points_matching_both_thresholds(self):
        coordinates = np.array(
            [[1.0, -5.5], [2.0, -5.1], [3.0, -5.8], [4.0, -4.9]]
        )
        errors = np.array([0.1, 0.12, 0.45, 0.4])

        low_error_index, high_error_index = (
            _select_convit_error_annotation_indices(coordinates, errors)
        )

        self.assertEqual(low_error_index, 1)
        self.assertEqual(high_error_index, 2)

    def test_rejects_missing_threshold_candidates(self):
        coordinates = np.array([[1.0, -5.5], [2.0, -4.9]])
        errors = np.array([0.1, 0.4])

        with self.assertRaisesRegex(ValueError, "must include points"):
            _select_convit_error_annotation_indices(coordinates, errors)


class ResnetErrorAnnotationTests(unittest.TestCase):
    def test_selects_scenario_iii_points_matching_both_thresholds(self):
        coordinates = np.array(
            [[-8.5, 0.0], [-8.1, 1.0], [-8.8, 2.0], [-7.9, 3.0]]
        )
        errors = np.array([0.2, 0.25, 0.6, 0.7])

        low_error_index, high_error_index = (
            _select_resnet_error_annotation_indices(coordinates, errors)
        )

        self.assertEqual(low_error_index, 1)
        self.assertEqual(high_error_index, 3)

    def test_rejects_missing_threshold_candidates(self):
        coordinates = np.array([[-8.5, 0.0], [-6.9, 3.0]])
        errors = np.array([0.2, 0.6])

        with self.assertRaisesRegex(ValueError, "must include points"):
            _select_resnet_error_annotation_indices(coordinates, errors)


class UmapScenarioAlignmentTests(unittest.TestCase):
    def test_aligns_scenario_colors_to_reference_sample_order(self):
        data = pd.DataFrame(
            {
                "vti_file_name": ["sample-b", "sample-a"],
                "dataset_split": ["test", "train"],
            }
        )

        aligned = _align_umap_data_to_reference(
            data, np.array(["sample-a", "sample-b"]), "scenario-II"
        )

        self.assertEqual(
            aligned["dataset_split"].tolist(), ["train", "test"]
        )

    def test_rejects_mismatched_sample_ids(self):
        data = pd.DataFrame(
            {
                "vti_file_name": ["sample-b"],
                "dataset_split": ["test"],
            }
        )

        with self.assertRaisesRegex(ValueError, "do not match"):
            _align_umap_data_to_reference(
                data, np.array(["sample-a"]), "scenario-II"
            )


if __name__ == "__main__":
    unittest.main()
