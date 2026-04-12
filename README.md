# GEO: Graph Energy-based Out-of-Distribution Detection

[![Status](https://img.shields.io/badge/Status-Under--Review-orange)]()  
[![Python](https://img.shields.io/badge/Python-3.8+-green.svg)]()  
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)]()

This repository provides the official PyTorch implementation of the paper:

> **"Conceptual Relationship Between Classical Machine Learning and Graph Neural Networks in Out-of-Distribution Detection: A Comprehensive Survey"**  
> *Under Review at IEEE Access*

---

## 📌 Overview

**GEO** (Graph Energy-based OOD Detection) is a novel framework for detecting **In-Distribution (ID)** and **Out-of-Distribution (OOD)** nodes in graph-structured data. It bridges classical machine learning concepts with modern Graph Neural Networks by integrating:

- **Energy-based scoring** for density estimation.
- **One-class classification constraints** (hypersphere learning) to tighten ID boundaries.
- **Energy Belief Propagation** to leverage graph topology.

---

## 🧩 Implementation & Reproducibility

To ensure a **fair and controlled comparison** with existing baselines, GEO is implemented as a structural extension of a GNN backbone.

- **Proposed Components**:
  - `--use_reg`: Energy Regularization Loss.
  - `--use_occ`: One-Class Constraint (OCC).
  - `--use_prop`: Energy Belief Propagation.

Performance improvements observed in our experiments come **purely from these proposed contributions**, as all other factors (data splits, model architecture, training protocols) remain identical to the baselines.

---

## ⚙️ Environment Setup

Tested with Python 3.9 and PyTorch 2.0+. We recommend using **Conda**:

```bash
# Create environment
conda create -n geo_env python=3.9
conda activate geo_env

# Install PyTorch (adjust CUDA version accordingly)
pip install torch torchvision torchaudio
pip install torch_geometric

# Other dependencies
pip install ogb pandas scikit-learn numpy scipy
```

---

## 📂 Datasets & Reproducibility

We evaluate GEO on four benchmark datasets: **Cora, Amazon-Photo, Coauthor-CS, and ogbn-arxiv**.

To reproduce the results shown in Table 2 of the paper, we provide a comprehensive script:

```bash
# Give execution permission
chmod +x run.sh

# Run all main experiments
./run.sh
```

---

## 🚀 Individual Usage Example

Full GEO configuration (Energy + OCC + Propagation) on **ogbn-arxiv (Temporal Shift)**:

```bash
python main.py \
  --dataset arxiv \
  --method gnnsafe \
  --use_bn \
  --use_prop \
  --use_reg \
  --use_occ \
  --beta 0.1 \
  --lamda 0.01
```

---

## 🔑 Key Arguments

| Argument     | Description                                      |
|--------------|--------------------------------------------------|
| `--method`   | Framework backbone                               |
| `--use_reg`  | Enable energy regularization loss                |
| `--use_occ`  | Enable one-class classification loss             |
| `--use_prop` | Enable energy belief propagation                 |
| `--beta`     | Hyperparameter for one-class loss weight         |
| `--lamda`    | Hyperparameter for energy regularization weight  |

---

## 📖 Citation (Anonymous)

```bibtex
@article{anonymous2024geo,
  title={Conceptual Relationship Between Classical Machine Learning and Graph Neural Networks in Out-of-Distribution Detection: A Comprehensive Survey},
  author={Anonymous Authors},
  journal={Under Review},
  year={2026}
}
```

---

## 🙏 Acknowledgements

This work utilizes the evaluation pipeline and baseline implementations provided by the GNNSafe repository. We thank the authors for their contribution to the community.

---

## 📬 Contact

Please open an issue in this repository for any questions.
