from __future__ import annotations

import numpy as np
from scipy.signal import convolve2d
from skimage.feature import graycoprops, graycomatrix


def first_order_features(img) -> np.ndarray:
    """Five first-order histogram descriptors: mean, variance, kurtosis, energy, entropy."""
    x = np.asarray(img, dtype=np.uint8).ravel()
    h = np.bincount(x, minlength=256).astype(float)
    p = h / h.sum()
    k = np.arange(256, dtype=float)

    mean = np.sum(k * p)
    var = np.sum((k - mean) ** 2 * p)
    kurt = np.sum((k - mean) ** 4 * p) / (var**2 + 1e-12)

    nz = p[p > 0]
    entropy = -np.sum(nz * np.log2(nz))
    energy = np.sum(p**2)

    return np.array([mean, var, kurt, energy, entropy])


def fourier_descriptors(
    img,
    radial_bins: int = 8,
    angular_bins: int = 8,
) -> np.ndarray:
    """Radial/angular descriptors from the 2D Fourier magnitude spectrum."""
    img = np.asarray(img, dtype=np.float32)
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(img)))

    H, W = img.shape
    cy, cx = H // 2, W // 2
    y, x = np.indices((H, W))
    dy, dx = y - cy, x - cx

    radius = np.hypot(dy, dx)
    theta = (np.arctan2(dy, dx) + np.pi) % (2 * np.pi)

    rbin = np.clip(
        (radius / radius.max() * radial_bins).astype(int), 0, radial_bins - 1
    )
    abin = np.clip(
        (theta / (2 * np.pi) * angular_bins).astype(int), 0, angular_bins - 1
    )

    descriptors = np.zeros((radial_bins, angular_bins), dtype=float)
    valid = radius > 0  # exclude DC
    for r in range(radial_bins):
        for a in range(angular_bins):
            descriptors[r, a] = spectrum[
                (rbin == r) & (abin == a) & valid
            ].sum()

    return descriptors.ravel()


def build_gabor_bank(
    shape: tuple[int, int],
    scales: int = 8,
    orientations: int = 8,
    Uh: float = 0.4,
    Ul: float = 0.01,
) -> list[np.ndarray]:
    """Build a bank of Gabor filters in the frequency domain."""
    H, W = shape
    a = (Uh / Ul) ** (1 / (scales - 1))

    u = np.fft.fftfreq(W).reshape(1, -1)
    v = np.fft.fftfreq(H).reshape(-1, 1)

    bank = []
    for m in range(scales):
        Um = Uh / (a**m)
        sigma_u = (a - 1) * Um / ((a + 1) * np.sqrt(2 * np.log(2)))
        sigma_v = np.tan(np.pi / (2 * orientations)) * np.sqrt(
            max(Um**2 - 2 * np.log(2) * sigma_u**2, 1e-12) / (2 * np.log(2))
        )

        for n in range(orientations):
            theta = n * np.pi / orientations
            up = u * np.cos(theta) + v * np.sin(theta)
            vp = -u * np.sin(theta) + v * np.cos(theta)
            G = np.exp(
                -(
                    (up - Um) ** 2 / (2 * sigma_u**2)
                    + vp**2 / (2 * sigma_v**2)
                )
            )
            bank.append(G)

    return bank


def gabor_features(img, bank) -> np.ndarray:
    """Mean absolute response for each Gabor filter in ``bank``."""
    F = np.fft.fft2(np.asarray(img, dtype=np.float32))
    return np.array(
        [np.mean(np.abs(np.fft.ifft2(F * G))) for G in bank]
    )


def glcm_features(
    img,
    distances=(1, 2),
    angles=(-np.pi / 4, -np.pi / 2, np.pi / 4, np.pi / 2),
) -> np.ndarray:
    """Gray-Level Co-occurrence Matrix descriptors."""
    img = np.array(img, dtype=np.uint8, copy=True)
    properties = ["contrast", "correlation", "energy", "homogeneity"]

    matrices = graycomatrix(
        img,
        distances=list(distances),
        angles=list(angles),
        levels=256,
        symmetric=False,  # non-symmetric as in the paper
        normed=True,
    )

    features = np.stack(
        [graycoprops(matrices, prop) for prop in properties],
        axis=0,
    )
    return np.nan_to_num(features.ravel())


_DCT_BASIS = (
    np.array([1, 1, 1], dtype=np.float32),
    np.array([1, 0, -1], dtype=np.float32),
    np.array([1, -2, 1], dtype=np.float32),
)


def build_dct_masks() -> list[np.ndarray]:
    """Build 8 high-pass DCT-like convolution masks (3x3, excluding low-pass)."""
    masks = []
    for i in range(3):
        for j in range(3):
            if i == 0 and j == 0:  # skip low-pass mask
                continue
            masks.append(np.outer(_DCT_BASIS[i], _DCT_BASIS[j]))
    return masks


DCT_MASKS = build_dct_masks()


def dct_features(img, masks=None) -> np.ndarray:
    """Variance of the response to each DCT mask."""
    if masks is None:
        masks = DCT_MASKS
    img = np.asarray(img, dtype=np.float32)
    return np.array(
        [
            np.var(convolve2d(img, mask, mode="same", boundary="fill"))
            for mask in masks
        ]
    )
