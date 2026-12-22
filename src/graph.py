from __future__ import annotations

import networkx as nx
import numpy as np


def build_graph(img, t: float, r: int = 3, L: float = 255) -> nx.Graph:
    """Build a pixel graph from a grayscale texture image.

    Every pixel is a node. Two pixels (y, x) and (y + dy, x + dx) inside
    radius ``r`` are connected when their edge weight is <= ``t``:

        w = (d^2 + r^2 * |I(p) - I(q)| / L) / (2 * r^2)

    Parameters
    ----------
    img : array-like of shape (H, W)
        Grayscale image.
    t : float
        Edge-weight threshold.
    r : int, default=3
        Neighborhood radius.
    L : float, default=255
        Maximum intensity range.

    Returns
    -------
    networkx.Graph
        Graph whose nodes are ``(y, x)`` tuples and edges carry ``weight``.
    """
    img = np.asarray(img, dtype=float)
    H, W = img.shape
    G = nx.Graph()
    G.add_nodes_from((y, x) for y in range(H) for x in range(W))

    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            d2 = dy * dy + dx * dx
            if d2 == 0 or d2 > r * r:
                continue
            y0, y1 = max(0, -dy), H - max(0, dy)
            x0, x1 = max(0, -dx), W - max(0, dx)
            a = img[y0:y1, x0:x1]
            b = img[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            w = (d2 + r * r * np.abs(a - b) / L) / (2 * r * r)
            for y, x in zip(*np.where(w <= t)):
                G.add_edge(
                    (y0 + y, x0 + x),
                    (y0 + y + dy, x0 + x + dx),
                    weight=float(w[y, x]),
                )
    return G


def degree_map(G: nx.Graph, shape: tuple[int, int]) -> np.ndarray:
    """Map node degrees of ``G`` back to image coordinates."""
    D = np.zeros(shape, dtype=np.int32)
    nodes = list(G.nodes())
    if not nodes:
        return D
    ys, xs = np.array(nodes).T
    D[ys, xs] = [d for _, d in G.degree()]
    return D


def disk_offsets(r: int = 3) -> list[tuple[int, int]]:
    """Return offsets (dy, dx) within a disk of radius ``r`` (excluding 0, 0)."""
    return [
        (dy, dx)
        for dy in range(-r, r + 1)
        for dx in range(-r, r + 1)
        if (dy, dx) != (0, 0) and dy * dy + dx * dx <= r * r
    ]


def degree_maps(
    img,
    r: int = 3,
    thresholds=(0.1,),
    L: float = 255,
) -> np.ndarray:
    """Vectorized node-degree maps for multiple thresholds.

    Parameters
    ----------
    img : array-like of shape (H, W)
        Grayscale image.
    r : int, default=3
        Neighborhood radius.
    thresholds : sequence of float, default=(0.1,)
        Edge-weight thresholds.
    L : float, default=255
        Maximum intensity range.

    Returns
    -------
    np.ndarray of shape (n_thresholds, H, W), dtype int32
        Degree map for each threshold.
    """
    img = np.asarray(img, dtype=float)
    if img.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image, got shape {img.shape}")
    H, W = img.shape
    ths = np.asarray(thresholds, dtype=float)
    deg = np.zeros((len(ths), H, W), dtype=np.int32)

    for dy, dx in disk_offsets(r):
        d2 = dy * dy + dx * dx
        y0, y1 = max(0, -dy), H - max(0, dy)
        x0, x1 = max(0, -dx), W - max(0, dx)
        a = img[y0:y1, x0:x1]
        b = img[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        w = (d2 + r * r * np.abs(a - b) / L) / (2 * r * r)
        deg[:, y0:y1, x0:x1] += w[None] <= ths[:, None, None]

    return deg
