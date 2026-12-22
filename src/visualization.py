from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm

from .graph import build_graph, degree_map
from .network_maps import (
    clique_map,
    closeness_map,
    component_map,
    pagerank_map,
)


def plot_degree_maps(
    img,
    thresholds,
    class_name: str | None = None,
    figsize=(20, 3.5),
):
    """Plot degree maps of ``img`` for each threshold."""
    thresholds = list(thresholds)
    fig, axes = plt.subplots(1, len(thresholds) + 1, figsize=figsize)
    title = f"Original ({class_name})" if class_name else "Original"

    axes[0].imshow(img, cmap="gray")
    axes[0].set_title(title)
    axes[0].axis("off")

    for i, t in enumerate(thresholds):
        G = build_graph(img, t=t)
        D = degree_map(G, img.shape)
        im = axes[i + 1].imshow(D, cmap="plasma", vmin=0)
        axes[i + 1].set_title(f"t = {t}", fontsize=16)
        axes[i + 1].axis("off")

    fig.colorbar(im, ax=axes[1:], fraction=0.015, pad=0.04)
    plt.show()
    return fig


def plot_component_maps(
    img,
    thresholds,
    class_name: str | None = None,
    figsize=(20, 3.5),
):
    """Plot connected-component maps of ``img`` for each threshold."""
    thresholds = list(thresholds)
    fig, axes = plt.subplots(1, len(thresholds) + 1, figsize=figsize)
    title = f"Original ({class_name})" if class_name else "Original"

    axes[0].imshow(img, cmap="gray")
    axes[0].set_title(title)
    axes[0].axis("off")

    for i, t in enumerate(thresholds):
        G = build_graph(img, t=t)
        C, n_comps = component_map(G, img.shape)
        axes[i + 1].imshow(C, cmap="tab20", interpolation="nearest")
        axes[i + 1].set_title(f"t = {t} | {n_comps} comps", fontsize=14)
        axes[i + 1].axis("off")

    plt.tight_layout()
    plt.show()
    return fig


def plot_clique_maps(
    img,
    thresholds,
    class_name: str | None = None,
    figsize=(20, 3.5),
):
    """Plot node clique-number maps of ``img`` for each threshold."""
    thresholds = list(thresholds)
    maps = [
        clique_map(build_graph(img, t=t), img.shape)
        for t in thresholds
    ]
    vmax = max(int(M.max()) for M in maps)

    cmap = plt.get_cmap("plasma", vmax)
    bounds = np.arange(0.5, vmax + 1.5, 1)
    norm = BoundaryNorm(bounds, cmap.N)

    fig, axes = plt.subplots(
        1, len(thresholds) + 1,
        figsize=figsize,
        constrained_layout=True,
    )
    title = f"Original ({class_name})" if class_name else "Original"

    axes[0].imshow(img, cmap="gray")
    axes[0].set_title(title)
    axes[0].axis("off")

    for i, (t, M) in enumerate(zip(thresholds, maps)):
        im = axes[i + 1].imshow(
            M, cmap=cmap, norm=norm, interpolation="nearest"
        )
        axes[i + 1].set_title(f"t = {t} | max={M.max()}", fontsize=14)
        axes[i + 1].axis("off")

    cbar = fig.colorbar(
        im,
        ax=axes[1:],
        fraction=0.02,
        pad=0.02,
        ticks=np.arange(1, vmax + 1),
    )
    cbar.set_label("Clique number")
    plt.show()
    return fig


def plot_pagerank_maps(
    img,
    thresholds,
    class_name: str | None = None,
    figsize=(20, 3.5),
):
    """Plot PageRank maps of ``img`` for each threshold."""
    thresholds = list(thresholds)
    maps = [
        pagerank_map(build_graph(img, t=t), img.shape)
        for t in thresholds
    ]
    vmax = max(M.max() for M in maps)

    fig, axes = plt.subplots(1, len(thresholds) + 1, figsize=figsize)
    title = f"Original ({class_name})" if class_name else "Original"

    axes[0].imshow(img, cmap="gray")
    axes[0].set_title(title)
    axes[0].axis("off")

    for i, (t, M) in enumerate(zip(thresholds, maps)):
        im = axes[i + 1].imshow(M, cmap="plasma", vmin=0, vmax=vmax)
        axes[i + 1].set_title(f"t = {t}", fontsize=14)
        axes[i + 1].axis("off")

    fig.colorbar(im, ax=axes[1:], fraction=0.015, pad=0.04)
    plt.show()
    return fig


def plot_closeness_maps(
    img,
    thresholds,
    class_name: str | None = None,
    n_samples: int = 50,
    figsize=(20, 3.5),
):
    """Plot approximate closeness maps of ``img`` for each threshold."""
    thresholds = list(thresholds)
    maps = [
        closeness_map(
            build_graph(img, t=t),
            img.shape,
            n_samples=n_samples,
        )
        for t in thresholds
    ]
    vmax = max(M.max() for M in maps)

    fig, axes = plt.subplots(
        1, len(thresholds) + 1,
        figsize=figsize,
        constrained_layout=True,
    )
    title = f"Original ({class_name})" if class_name else "Original"

    axes[0].imshow(img, cmap="gray")
    axes[0].set_title(title)
    axes[0].axis("off")

    for i, (t, M) in enumerate(zip(thresholds, maps)):
        im = axes[i + 1].imshow(M, cmap="viridis", vmin=0, vmax=vmax)
        axes[i + 1].set_title(
            f"t = {t} | max={M.max():.4f}", fontsize=14
        )
        axes[i + 1].axis("off")

    cbar = fig.colorbar(im, ax=axes[1:], fraction=0.02, pad=0.02)
    cbar.set_label("Closeness (approx)")
    plt.show()
    return fig
