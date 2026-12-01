import unittest
from pathlib import Path

import pandas as pd

from prediction_plot_utils import filter_predictions_by_depth


class PredictionDepthFilterTests(unittest.TestCase):
    def test_keeps_only_rows_with_depth_strictly_below_90(self):
        data = pd.DataFrame(
            {"depth": [89.9, 90, 90.1], "sample": ["included", "boundary", "deep"]}
        )

        filtered = filter_predictions_by_depth(data, Path("predictions.xlsx"))

        self.assertEqual(filtered["sample"].tolist(), ["included"])
        self.assertEqual(filtered["depth"].tolist(), [89.9])

    def test_rejects_missing_or_non_finite_depths(self):
        data = pd.DataFrame({"depth": [10, None]})

        with self.assertRaisesRegex(ValueError, "depth values"):
            filter_predictions_by_depth(data, Path("predictions.xlsx"))

    def test_rejects_workbooks_with_no_rows_in_range(self):
        data = pd.DataFrame({"depth": [90, 100]})

        with self.assertRaisesRegex(ValueError, "depth < 90"):
            filter_predictions_by_depth(data, Path("predictions.xlsx"))


if __name__ == "__main__":
    unittest.main()
