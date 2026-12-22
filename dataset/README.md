# Datasets

This folder contains the three texture datasets used to reproduce the experiments. Image data is ignored by Git (see `.gitignore`); only this README is tracked.

## 1. Brodatz (`brodatz/`)

- **Images:** 1,776 PNG images
- **Classes:** 111 (named `D1`, `D2`, ..., `D112`, with some IDs skipped)
- **Images per class:** 16
- **Image size:** 128 × 128, grayscale
- **Samples:**

![Brodatz samples](../img/brodatz_samples.png)

## 2. VISTEX (`vistex/`)

- **Source images:** 167 RGB `.ppm` images, 512 × 512 (`512x512/`)
- **Classes:** 19 texture classes (e.g. `Bark`, `Brick`, ...)
- **Derived versions:**
  - `Reference_png/` — 167 RGB `.png` images grouped by class
  - `Reference_Gray/` — 167 grayscale `.png` images grouped by class
  - `Reference_Gray_128/` — 2,672 grayscale 128 × 128 tiles (16 tiles per image: 4 × 4 grid), grouped by class
- **Samples (from `Reference_Gray_128/`):**

![VISTEX samples](../img/vistex_samples.png)

The notebook uses `vistex/Reference_Gray_128/` for classification. The other folders are intermediate conversion outputs.

## 3. USPtex (`USPtex/`)

- **Images:** 2,292 PNG images
- **Classes:** 191 (named `c001`, `c002`, ...)
- **Images per class:** 12
- **Image size:** 128 × 128, grayscale
- **Samples:**

![USPtex samples](../img/usptex_samples.png)

