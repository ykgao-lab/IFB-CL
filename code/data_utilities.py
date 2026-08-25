"""Load the compact pickle format used by the TIM experiments."""

import pickle
from pathlib import Path


def load_compact_pkl_dataset(dataset_path: str | Path, dataset_name: str) -> dict:
    """Load ``<dataset_path>/<dataset_name>.pkl``."""
    path = Path(dataset_path) / f"{dataset_name}.pkl"
    with path.open("rb") as handle:
        return pickle.load(handle)
