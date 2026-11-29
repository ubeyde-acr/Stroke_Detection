# MedrixNet & MedrixNet-AL: Attention-Guided Deep Learning for Acute Stroke Detection on Brain CT Scans

![Teknofest 2025](https://img.shields.io/badge/Teknofest_2025-AI_in_Health_Semifinalist_(Top_7%25)-0F2C59?style=for-the-badge)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)

Official repository of **Team Medrix** for the **Teknofest 2025 Artificial Intelligence in Health Competition (University & Above Level)**, where our team ranked **36th out of 500+ teams (Top ~7%, Semifinalist)**.

This project introduces **`MedrixNet`** and **`MedrixNet-AL`**, two custom compact 2D Convolutional Neural Network (CNN) architectures designed to detect acute stroke (ischemic and hemorrhagic vs. normal) on $256 \times 256$ non-contrast Brain Computed Tomography (ncCT) slices. By embedding **Convolutional Block Attention Modules (CBAM)** at intermediate and deep feature extraction stages, `MedrixNet-AL` improves clinical stroke sensitivity (recall) while using **7× to 10× fewer parameters** than standard ImageNet transfer learning backbones (`ResNet-152`, `EfficientNet-B7`, `ViT-B/32`).

---

## 1. Clinical Motivation & Key Contributions

Non-contrast head CT (ncCT) is the primary emergency imaging modality for suspected acute stroke triage due to its speed and wide availability. However, early ischemic parenchymal changes can be subtle, creating a need for lightweight, high-sensitivity computer-aided triage algorithms.

- **Compact Custom CNN Architecture (`MedrixNet` — 8.46M Params):** A 7-stage convolutional feature extractor (`Conv2D` + `MaxPool2D` + `BatchNorm2D` + `ReLU`, scaling from $16 \to 1024$ channels) coupled with a 4-stage dense classification head ($4096 \to 512 \to 128 \to 32 \to 1$).
- **Multi-Stage Channel & Spatial Attention (`MedrixNet-AL` — 8.75M Params):** Integrates **CBAM (Channel Attention Module + Spatial Attention Module)** after the **3rd ($32\times32\times64$), 5th ($8\times8\times256$), and 7th ($2\times2\times1024$)** convolutional blocks to highlight subtle lesion regions and suppress background cranial artifacts.
- **Zero-Shot Multi-Center Generalization:** Beyond internal evaluation on the Turkish Ministry of Health Teknofest testing cohort ($N=297$), all models are evaluated zero-shot on an independent **384-slice external test cohort** compiled from verified **Radiopaedia** clinical stroke cases and the open-access Brain Stroke CT dataset.

---

## 2. Model Architectures

### 2.1 `MedrixNet` (Baseline 7-Block CNN)
![MedrixNet Architecture](assets/medrixnet_architecture.jpg)

### 2.2 `MedrixNet-AL` (CBAM-Enhanced Attention CNN)
![MedrixNet-AL CBAM Architecture](assets/medrixnet_al_cbam_architecture.jpg)

Each **CBAM** block sequentially applies:
1. **Channel Attention ($M_c$):** Combines global average-pooled and global max-pooled feature descriptors through a shared two-layer $1\times1$ convolutional bottleneck (reduction ratio $r=16$) to weight informative feature channels (*"what to focus on"*).
2. **Spatial Attention ($M_s$):** Concatenates channel-wise mean and max projections and passes them through a $7\times7$ convolution + sigmoid gate to localize lesion regions (*"where to focus"*), storing spatial attention maps (`cbam3`, `cbam5`, `cbam7`) for clinical interpretability.

**Stroke detection on brain CT with compact custom CNNs (MedrixNet, MedrixNet-AL). Teknofest 2025 AI in Health semifinalist.**

---

## 3. Datasets & Minority-Class Augmentation Pipeline

Because raw medical CT datasets exceed 1 GB, the raw image directories are excluded from version control and linked directly below:

| Dataset Split / Cohort | Source & Direct Link | Normal Slices | Stroke Slices | Total Slices | Purpose |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Training & Validation Cohort** *(80% Train / 20% Val)* | [Republic of Türkiye Ministry of Health — Teknofest 2021 Brain CT Dataset (Kaggle)](https://www.kaggle.com/datasets/tawfikelmetwally/teknofest-2021-brain-ct-dataset) | 4,427 | 4,446 *(after minority augmentation)* | **8,873** | Model training (`max 50 epochs`, early stopping `patience=10`) |
| **Internal Competition Test Set** | [Teknofest 2021 Competition Test Split (Kaggle)](https://www.kaggle.com/datasets/tawfikelmetwally/teknofest-2021-brain-ct-dataset) | 130 | 167 | **297** | In-distribution competition evaluation |
| **External Zero-Shot Test Set** | • Stroke: [Radiopaedia Ischaemic Stroke Collection](https://radiopaedia.org/)<br>• Normal: [Brain Stroke CT Image Dataset (Kaggle)](https://www.kaggle.com/datasets/afridirahman/brain-stroke-ct-image-dataset) | 192 | 192 | **384** | Out-of-distribution clinical generalization test |

### Dataset Class Distribution
![Dataset Distribution](assets/dataset_distribution.jpg)

### Minority-Class Data Augmentation
To resolve the class imbalance in the raw training set without overfitting, targeted stochastic augmentations—horizontal flipping, random rotation ($\pm 15^\circ$), brightness/contrast jittering, and random resized zooming—were applied exclusively to the stroke training class:

![Data Augmentation Samples](assets/data_augmentation_samples.jpg)

---

## 4. Experimental Results & Benchmark Comparison

All six models—our two custom architectures (`MedrixNet` and `MedrixNet-AL`) and four pretrained ImageNet transfer learning baselines (`DenseNet-201`, `EfficientNet-B7`, `ResNet-152`, and `ViT-B/32`)—were trained using the `Adam` optimizer and `BCEWithLogitsLoss` with early stopping (`patience = 10`).

### 4.1 Quantitative Benchmark Across All 6 Architectures

| Model Architecture | Params (M) | Internal Test Acc | Internal Precision | Internal Recall (Sensitivity) | Internal F1-Score | External Test Acc (Zero-Shot) | External Precision | External Recall | External F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MedrixNet` (Ours)** | **8.46M** | **89.9%** | **96.6%** | 85.0% | **0.904** | **85.9%** | 89.2% | **81.8%** | **0.853** |
| **`MedrixNet-AL` (Ours, +CBAM)** | **8.75M** | 89.6% | 93.6% | **87.4%** | **0.904** | 78.9% | 84.5% | 70.8% | 0.771 |
| `DenseNet-201` | 20.01M | 82.8% | 90.8% | 77.2% | 0.835 | 84.4% | **95.8%** | 71.9% | 0.821 |
| `EfficientNet-B7` | 65.17M | 77.8% | 88.0% | 70.1% | 0.780 | 79.2% | 88.9% | 66.7% | 0.762 |
| `ResNet-152` | 59.26M | 77.4% | 85.7% | 71.9% | 0.782 | 79.7% | 85.2% | 71.9% | 0.780 |
| `ViT-B/32` | 88.22M | 75.4% | 86.2% | 67.1% | 0.754 | 77.9% | 93.5% | 59.9% | 0.730 |

**Key Findings:**
1. **Superior Domain-Specific Feature Learning:** Both `MedrixNet` and `MedrixNet-AL` achieved an **F1-score of 0.904 (~90% accuracy)** on the internal competition test set, outperforming frozen-backbone transfer learning models by **+6.9 to +15.0 F1 points** while requiring **7× to 10× fewer parameters**.
2. **CBAM Boosts Stroke Sensitivity (Recall):** Incorporating CBAM at layers 3, 5, and 7 in `MedrixNet-AL` increased internal **Stroke Recall (Sensitivity) from 85.0% to 87.4%** (+2.4%), reducing missed stroke cases on the competition cohort.
3. **Strong Zero-Shot Generalization:** On the unseen 384-slice external Radiopaedia test cohort, `MedrixNet` achieved **85.9% accuracy and 0.853 F1-score**, outperforming all transfer learning baselines.

---

### 4.2 Training Dynamics & Confusion Matrices

#### `MedrixNet` Training Curves & Multi-Split Confusion Matrices
![MedrixNet Training Curves](assets/medrixnet_training_curves.png)
![MedrixNet Confusion Matrices](assets/medrixnet_confusion_matrices.png)

#### `MedrixNet-AL` (CBAM) Training Curves & Multi-Split Confusion Matrices
![MedrixNet-AL Training Curves](assets/medrixnet_al_training_curves.png)
![MedrixNet-AL Confusion Matrices](assets/medrixnet_al_confusion_matrices.png)

### 4.3 Bootstrapped 95% Confidence Interval Analysis (`BinaryConfidenceAnalysis`)
| `MedrixNet` (Internal Test — 95% CI) | `MedrixNet-AL` (Internal Test — 95% CI) |
| :---: | :---: |
| ![MedrixNet Internal CI](assets/medrixnet_internal_ci.png) | ![MedrixNet-AL Internal CI](assets/medrixnet_al_internal_ci.png) |

---

## 5. Repository Structure

```text
Stroke_Detection/
├── README.md                                           # Project documentation, diagrams & benchmark results
├── requirements.txt                                    # Python package dependencies
├── src/
│   ├── __init__.py
│   ├── medrix_models.py                                # PyTorch definitions: MedrixNet, MedrixNetAL, CBAM
│   └── evaluation.py                                   # Data loader, augmentation & BinaryConfidenceAnalysis (95% CI)
├── notebooks/
│   ├── 01_data_exploration_and_augmentation.ipynb      # Class distribution analysis & CT augmentation pipeline
│   ├── 02_medrixnet_training_and_eval.ipynb            # Full training log, torchsummary & evaluation for MedrixNet
│   ├── 03_medrixnet_cbam_training_and_eval.ipynb       # Full training log, torchsummary & evaluation for MedrixNet-AL
│   ├── 04_model_comparison_and_ci.ipynb                # 6-model benchmark summary & 95% confidence interval analysis
│   └── baselines/                                      # Transfer learning benchmark notebooks
│       ├── densenet201.ipynb
│       ├── efficientnet_b7.ipynb
│       ├── resnet152.ipynb
│       └── vit_b32.ipynb
└── assets/                                             # Architecture diagrams, confusion matrices & training plots
```

---

## 6. Quickstart & Usage

### Installation
```bash
git clone https://github.com/ubeyde-acr/Stroke_Detection.git
cd Stroke_Detection
pip install -r requirements.txt
```

### Instantiating `MedrixNet` and `MedrixNet-AL` in PyTorch
```python
import torch
from src.medrix_models import MedrixNet, MedrixNetAL

# Dummy batch of 4 non-contrast Brain CT slices (3x256x256)
x = torch.randn(4, 3, 256, 256)

# 1. Baseline MedrixNet (8.46M parameters)
model_base = MedrixNet(printtoggle=False)
logits_base = model_base(x)
probs_base = torch.sigmoid(logits_base)

# 2. CBAM-Enhanced MedrixNet-AL (8.75M parameters)
model_al = MedrixNetAL(printtoggle=False)
logits_al = model_al(x)
attention_maps = model_al.get_attention_maps()  # Returns spatial attention maps: {'cbam3', 'cbam5', 'cbam7'}
```

---

## 7. Team & Acknowledgments

- **Hamza Acar** — *Team Captain & Lead Deep Learning Architect* (B.Sc. in Biomedical Engineering, Yıldız Technical University) — [GitHub (`@hacar864`)](https://github.com/hacar864) | [LinkedIn](https://www.linkedin.com/in/hamza-acar/)
- **Team Medrix** — Teknofest 2025 Artificial Intelligence in Health Competition Semifinalist (Ranked 36th / 500+ teams).
