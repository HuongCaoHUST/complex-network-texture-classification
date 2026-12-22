from __future__ import annotations

import numpy as np
from PIL import Image
from tqdm import tqdm

from .graph import degree_maps

DEFAULT_FEATURES = ("mean", "contrast", "energy", "entropy")


def layer_features(
    deg_map,
    features=DEFAULT_FEATURES,
) -> np.ndarray:
    """Compute descriptors from a degree distribution for one threshold layer.

    Supported features: ``mean``, ``contrast``, ``energy``, ``entropy``.
    """
    deg_map = np.asarray(deg_map)
    h = np.bincount(deg_map.ravel())
    p = h / h.sum()
    i = np.arange(len(p))
    nonzero = p > 0

    values = {
        "mean": np.sum(i * p),
        "contrast": np.sum(i**2 * p),
        "energy": np.sum(p**2),
        "entropy": -np.sum(p[nonzero] * np.log2(p[nonzero])),
    }
    missing = [f for f in features if f not in values]
    if missing:
        raise ValueError(
            f"Unknown feature(s): {missing}. "
            f"Choose from {tuple(values.keys())}."
        )
    return np.array([values[f] for f in features], dtype=float)


def multilayer_features(
    img,
    t_init: float = 0.005,
    t_incr: float = 0.015,
    t_final: float = 0.530,
    r: int = 3,
    L: float = 255,
    features=DEFAULT_FEATURES,
) -> np.ndarray:
    """Compute layer descriptors over a threshold sweep.

    Returns an array of shape ``(n_thresholds, len(features))``.
    """
    n = round((t_final - t_init) / t_incr) + 1
    thresholds = t_init + t_incr * np.arange(n)
    deg = degree_maps(img, r=r, thresholds=thresholds, L=L)
    return np.array([layer_features(deg[k], features) for k in range(n)])


def network_signature(
    img,
    t_init: float = 0.005,
    t_incr: float = 0.015,
    t_final: float = 0.530,
    r: int = 3,
    L: float = 255,
    features=DEFAULT_FEATURES,
) -> np.ndarray:
    """Flatten multilayer features into one 1D texture signature."""
    return multilayer_features(
        img,
        t_init=t_init,
        t_incr=t_incr,
        t_final=t_final,
        r=r,
        L=L,
        features=features,
    ).T.ravel()


def build_dataset(
    df,
    root,
    r: int = 3,
    t_init: float = 0.005,
    t_incr: float = 0.015,
    t_final: float = 0.530,
    L: float = 255,
    features=DEFAULT_FEATURES,
):
    """Build feature matrix ``X`` and labels ``y`` from a DataFrame.

    ``df`` must have columns ``path`` (relative to ``root``) and ``class``.
    """
    X = np.array(
        [
            network_signature(
                np.array(Image.open(root / p).convert("L")),
                t_init=t_init,
                t_incr=t_incr,
                t_final=t_final,
                r=r,
                L=L,
                features=features,
            )
            for p in tqdm(df["path"])
        ]
    )
    return X, df["class"].to_numpy()
