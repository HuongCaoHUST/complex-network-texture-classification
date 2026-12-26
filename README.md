![Reproducing: Texture Analysis and Classification — A Complex Network-Based Approach](img/banner.png)

<p align="left">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn"/>
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV"/>
  <img src="./img/networkx_badge.svg" alt="NetworkX"/>
</p>
This project reproduces the texture analysis and classification method by Backes, Casanova & Bruno (2013). Experiments are in:

| Dataset | Notebook | Run in Colab |
| :--- | :--- | :---: |
| Brodatz | [`Texture_Classification_Brodatz.ipynb`](notebook/Texture_Classification_Brodatz.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HuongCaoHUST/complex-network-texture-classification/blob/master/notebook/Texture_Classification_Brodatz.ipynb) |
| VISTEX | [`Texture_Classification_VISTEX.ipynb`](notebook/Texture_Classification_VISTEX.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HuongCaoHUST/complex-network-texture-classification/blob/master/notebook/Texture_Classification_VISTEX.ipynb) |
| USPtex | [`Texture_Classification_USPtex.ipynb`](notebook/Texture_Classification_USPtex.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HuongCaoHUST/complex-network-texture-classification/blob/master/notebook/Texture_Classification_USPtex.ipynb) |

> **Note:** On Colab, the notebook clones the repository automatically to get `src/`. Image datasets are not stored in Git, so upload/copy the `dataset/` folder to `/content/dataset` (or mount Google Drive and link it there) before running.

## Complex Network

Each texture image is modeled as a graph where pixels are nodes and nearby pixels are connected according to their intensity difference. Varying the threshold `t` reveals how the network structure evolves across layers:

<p align="center">
  <img src="img/complex_network.gif" alt="Complex network layers as the threshold changes" width="600"/>
</p>

## Pipeline Overview

<p align="center">
  <img src="img/pipeline_model_diagram.png" alt="Texture classification pipeline: input image, feature extraction, LDA classifier, and output texture type" width="100%"/>
</p>

The workflow follows four stages:

1. **Input image** — a grayscale texture image (for example, from Brodatz, VISTEX, or USPtex).
2. **Feature extraction (structural analysis and statistics)** — the image is modeled as a multilayer complex network in which pixels are nodes and nearby pixels are connected according to their intensity difference. Over a sweep of edge-weight thresholds, descriptors of the degree distribution (`mean`, `contrast`, `energy`, `entropy`) are computed and concatenated into a single texture signature. See `src/graph.py` and `src/features.py`.
3. **Classifier (LDA)** — Linear Discriminant Analysis is fitted on the texture signatures and evaluated with Leave-One-Out cross-validation. See `src/classify.py`.
4. **Output label** — the predicted texture type (class label).

At each threshold layer, the four descriptors are computed from the degree distribution $p(i)$, where $i = 0, \ldots, k$:

| Feature | Formula |
| :---: | :---: |
| **Mean** | $\mu = \sum_{i=0}^{k} i\,p(i)$ |
| **Energy** | $E = \sum_{i=0}^{k} p(i)^2$ |
| **Contrast** | $C = \sum_{i=0}^{k} i^2\,p(i)$ |
| **Entropy** | $H = -\sum_{i=0}^{k} p(i)\log_2[p(i)]$ |

## Node-Level Feature Maps

<p align="center">
  <img src="img/complex_network_feature_maps.png" alt="Degree, closeness, component, clique, and PageRank maps for Brodatz D3, VISTEX Fabric, and USPtex c003 at t = 0.1" width="100%"/>
</p>

At threshold `t = 0.1`, the same node-level descriptors are computed on three texture families (rows: Brodatz `D3`, VISTEX `Fabric`, USPtex `c003`). The columns show the original texture followed by its **degree**, **closeness**, **connected component**, **clique number**, and **PageRank** maps, illustrating how the complex-network representation captures distinct structural patterns for each texture.

## License

Code and documentation in this repository are released under the [MIT License](LICENSE). The texture image datasets are **not** covered by this license; see [`dataset/README.md`](dataset/README.md) for their sources, citations, and usage conditions.

## Reference

```bibtex
@article{BACKES2013168,
  title = {Texture analysis and classification: A complex network-based approach},
  journal = {Information Sciences},
  volume = {219},
  pages = {168-180},
  year = {2013},
  issn = {0020-0255},
  doi = {https://doi.org/10.1016/j.ins.2012.07.003},
  url = {https://www.sciencedirect.com/science/article/pii/S0020025512004677},
  author = {André Ricardo Backes and Dalcimar Casanova and Odemir Martinez Bruno},
  keywords = {Texture analysis, Texture recognition, Complex network}
}
```
