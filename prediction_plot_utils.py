"""Shared helpers for filtering prediction data used by figure scripts."""

from pathlib import Path

import numpy as np
import pandas as pd


DEPTH_LIMIT = 90


def filter_predictions_by_depth(data: pd.DataFrame, path: Path) -> pd.DataFrame:
    if "depth" not in data.columns:
        raise ValueError(f"Missing depth column in {path}.")

    depths = pd.to_numeric(data["depth"], errors="coerce")
    depth_values = depths.to_numpy(dtype=float)
    if not np.isfinite(depth_values).all():
        raise ValueError(f"Missing or non-finite depth values in {path}.")

    in_range = depth_values < DEPTH_LIMIT
    filtered = data.loc[in_range].copy()
    filtered["depth"] = depth_values[in_range]
    if filtered.empty:
        raise ValueError(
            f"No prediction rows with depth < {DEPTH_LIMIT} in {path}."
        )
    return filtered
