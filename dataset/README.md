# Datasets

This folder contains the three texture datasets used to reproduce the experiments. Image data is ignored by Git (see `.gitignore`); only this README is tracked.

> **License note:** The MIT license of this repository applies only to the source code and documentation, **not** to the texture images. Each dataset has its own copyright and usage conditions described below.

## 1. Brodatz (`brodatz/`)

- **Images:** 1,776 PNG images
- **Classes:** 111 (named `D1`, `D2`, ..., `D112`, with some IDs skipped)
- **Images per class:** 16
- **Image size:** 128 × 128, grayscale
- **Source:** P. Brodatz, *Textures: A Photographic Album for Artists and Designers*, Dover Publications, 1966.
- **Citation:**
  ```bibtex
  @book{brodatz1966textures,
    title = {Textures: A Photographic Album for Artists and Designers},
    author = {Brodatz, Phil},
    year = {1966},
    publisher = {Dover Publications}
  }
  ```
- **Usage note:** The original Brodatz images are copyrighted and are **not** freely redistributable. Do not re-upload the original images to this repository or any public dataset platform; obtain them from an authorized source and use them locally for research.
- **Samples:**

![Brodatz samples](../img/brodatz_samples.png)

## 2. VISTEX (`vistex/`)

- **Source images:** 167 RGB `.ppm` images, 512 × 512 (`512x512/`)
- **Classes:** 19 texture classes (e.g. `Bark`, `Brick`, ...)
- **Source:** MIT Media Lab Vision Texture Database — <https://vismod.media.mit.edu/vismod/imagery/VisionTexture/>
- **Citation:** Picard, R. W., Graczyk, C., Mann, S., Wachman, J., Picard, L., & Campbell, L. *Vision Texture Database*. MIT Media Lab.
- **Derived versions:**
  - `Reference_png/` — 167 RGB `.png` images grouped by class
  - `Reference_Gray/` — 167 grayscale `.png` images grouped by class
  - `Reference_Gray_128/` — 2,672 grayscale 128 × 128 tiles (16 tiles per image: 4 × 4 grid), grouped by class
- **Samples (from `Reference_Gray_128/`):**

![VISTEX samples](../img/vistex_samples.png)

The notebook uses `vistex/Reference_Gray_128/` for classification. The other folders are intermediate conversion outputs.

### VISTEX usage conditions

> Developed by Rosalind Picard, Chris Graczyk, Steve Mann, Josh Wachman, Len Picard, and Lee Campbell at the Media Laboratory, MIT, Cambridge, Massachusetts. This distribution is approved by Nicholas Negroponte, Director of the Media Laboratory, MIT.
>
> Permission to use, copy, modify, publicly display and distribute this database and/or the individual images in electronic or print form is hereby granted without fee provided that (i) all use of the images is solely for educational and research purposes; (ii) all distribution of the images is at no-cost, except for recovery of cost of the media; and (iii) the copyright notice and the authors' names appear on all copies, and this permission notice is included with each distribution. You may also publish the images in scholarly journals to report research results without further permission from MIT. Any other commercial distribution or publication of the images, in original or modified form, requires the prior written permission of MIT. The name of MIT and/or the Media Laboratory may not be used in advertising or publicity without the prior written permission of MIT.

The grayscale and cropped versions in this folder are derived from the original VISTEX images and remain subject to the same conditions.

## 3. USPtex (`USPtex/`)

- **Images:** 2,292 PNG images
- **Classes:** 191 (named `c001`, `c002`, ...)
- **Images per class:** 12
- **Image size:** 128 × 128, grayscale
- **Source:** Scientific Computing Group, IFSC/USP — <http://scg.ifsc.usp.br/dataset/USPtex.php>
- **Citation:**
  ```bibtex
  @article{backes2012color,
    title = {Color texture analysis based on fractal descriptors},
    author = {Backes, Andr{\'e} Ricardo and Casanova, Dalcimar and Bruno, Odemir Martinez},
    journal = {Pattern Recognition},
    volume = {45},
    number = {5},
    pages = {1984--1992},
    year = {2012},
    doi = {10.1016/j.patcog.2011.11.009}
  }
  ```
- **Usage note:** The official USPtex page does not state an explicit redistribution license, so the terms for re-uploading the images are unclear. Do not redistribute the images publicly without permission from the authors; link to the official source and cite the paper above. The grayscale versions in this folder are derived from USPtex and follow the same conditions.
- **Samples:**

![USPtex samples](../img/usptex_samples.png)
