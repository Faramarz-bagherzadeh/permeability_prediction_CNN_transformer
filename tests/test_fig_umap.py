import unittest

import numpy as np
import pandas as pd

from fig_umap import (
    FEM_PERMEABILITY_COLUMNS,
    _mean_directional_log_permeability,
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


if __name__ == "__main__":
    unittest.main()
