from __future__ import annotations

import networkx as nx
import numpy as np


def component_map(G: nx.Graph, shape: tuple[int, int]):
    """Map connected components to image coordinates.

    Returns
    -------
    C : np.ndarray of shape ``shape``
        Component index of each pixel (-1 for background; all pixels present).
    n_components : int
        Number of connected components.
    """
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    C = np.full(shape, -1, dtype=int)
    for j, comp in enumerate(comps):
        ys, xs = np.array(list(comp)).T
        C[ys, xs] = j
    return C, len(comps)


def clique_map(G: nx.Graph, shape: tuple[int, int]) -> np.ndarray:
    """Map clique number of each node (NetworkX ``node_clique_number``)."""
    values = nx.node_clique_number(G)

    D = np.zeros(shape, dtype=np.int32)
    nodes = list(G.nodes())
    ys, xs = np.array(nodes).T
    D[ys, xs] = [values[node] for node in nodes]
    return D


def pagerank_map(G: nx.Graph, shape: tuple[int, int]) -> np.ndarray:
    """Map PageRank centrality of each node."""
    D = np.zeros(shape, dtype=float)
    nodes = list(G.nodes())
    ys, xs = np.array(nodes).T

    pr = nx.pagerank(G)
    D[ys, xs] = [pr[node] for node in nodes]
    return D


def approximate_closeness(
    G: nx.Graph,
    n_samples: int = 50,
    seed: int = 0,
) -> dict:
    """Approximate closeness centrality on the largest component.

    Small components often have closeness close to 1 and skew the color
    scale, so closeness is computed on the largest component only;
    remaining nodes get value 0.
    """
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    largest = G.subgraph(comps[0])

    nodes = list(largest.nodes())
    n = len(nodes)
    index = {node: i for i, node in enumerate(nodes)}

    rng = np.random.default_rng(seed)
    sources = rng.choice(n, size=min(n_samples, n), replace=False)

    total_dist = np.zeros(n)
    count = np.zeros(n)

    for s in sources:
        dist = nx.single_source_shortest_path_length(largest, nodes[s])
        for node, d in dist.items():
            i = index[node]
            total_dist[i] += d
            count[i] += 1

    with np.errstate(divide="ignore", invalid="ignore"):
        avg_dist = np.divide(
            total_dist, count,
            out=np.full(n, np.inf), where=count > 0,
        )

    closeness = np.zeros(n)
    valid = np.isfinite(avg_dist) & (avg_dist > 0)
    closeness[valid] = 1.0 / avg_dist[valid]

    vals = dict(zip(nodes, closeness))
    return {node: float(vals.get(node, 0.0)) for node in G}


def closeness_map(
    G: nx.Graph,
    shape: tuple[int, int],
    n_samples: int = 50,
    seed: int = 0,
) -> np.ndarray:
    """Map approximate closeness centrality of each node."""
    values = approximate_closeness(G, n_samples=n_samples, seed=seed)

    D = np.zeros(shape, dtype=float)
    nodes = list(G.nodes())
    ys, xs = np.array(nodes).T
    D[ys, xs] = [values[node] for node in nodes]
    return D
