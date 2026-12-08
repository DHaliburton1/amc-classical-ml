"""Feature cache: engineered features are computed once and stored as parquet."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Dataset
from .features import FEATURE_SETS, GROUP_PREFIX, extract_engineered, raw_iq, raw_polar
from .utils import LOG, cache_dir


def engineered_path(cfg: dict, ds: Dataset):
    return cache_dir(cfg) / f"features_{cfg['name']}_n{len(ds.y)}.parquet"


def get_engineered(cfg: dict, ds: Dataset) -> pd.DataFrame:
    path = engineered_path(cfg, ds)
    if path.exists():
        return pd.read_parquet(path)
    fc = cfg["features"]
    df = extract_engineered(ds.X, amp_threshold=fc.get("amp_threshold", 1.0),
                            chunk_size=fc.get("chunk_size", 20000))
    df.to_parquet(path)
    LOG.info("Saved %d engineered features to %s", df.shape[1], path.name)
    return df


def get_matrix(cfg: dict, ds: Dataset, set_name: str) -> tuple[np.ndarray, list, bool]:
    """Return (X, feature_names, use_pca) for a feature set from features.FEATURE_SETS."""
    spec = FEATURE_SETS[set_name]
    blocks, names = [], []
    eng = None
    for g in spec["groups"]:
        if g == "raw_iq":
            blocks.append(raw_iq(ds.X))
            names += [f"I{i}" for i in range(128)] + [f"Q{i}" for i in range(128)]
        elif g == "raw_polar":
            blocks.append(raw_polar(ds.X))
            names += [f"a{i}" for i in range(128)] + [f"dphi{i}" for i in range(127)]
        else:
            if eng is None:
                eng = get_engineered(cfg, ds)
            cols = [c for c in eng.columns if c.startswith(GROUP_PREFIX[g])]
            blocks.append(eng[cols].to_numpy(np.float32))
            names += cols
    return np.hstack(blocks), names, bool(spec.get("pca", False))


def feature_group(name: str) -> str:
    for g, p in GROUP_PREFIX.items():
        if name.startswith(p):
            return g
    return "raw"
