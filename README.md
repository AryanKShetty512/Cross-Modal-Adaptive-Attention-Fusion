# <img src="https://readme-typing-svg.herokuapp.com?font=Fira+Code&weight=700&size=28&pause=1000&color=00C9A7&width=600&lines=CAAF%3A+Cross-Modal+Adaptive+Attention+Fusion" alt="Typing SVG" />

<div align="center">

[![MIT License](https://img.shields.io/badge/License-MIT-00C9A7.svg?style=for-the-badge)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10+-1A4F8A.svg?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0-EF476F.svg?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/🤗_Transformers-4.41.0-FFD166.svg?style=for-the-badge)](https://huggingface.co)
[![Kaggle](https://img.shields.io/badge/Kaggle-P100_GPU-06D6A0.svg?style=for-the-badge&logo=kaggle&logoColor=white)](https://kaggle.com)

<br/>

> **Multimodal Sentiment Analysis on Social Media Data**  
> *Dynamically weighting text and image contributions per sample using adaptive cross-modal attention*

<br/>

```
DistilBERT (Text Baseline)  →  62.83%  F1 = 0.6292
ResNet50  (Image Baseline)  →  45.52%  F1 = 0.4489
CAAF      (Proposed)        →  75.42%  F1 = 0.7535   ← +12.43% over text baseline
```

**MIT Manipal · School of Computer Science & Engineering · 2025**

---

</div>

## 📌 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [Results](#-results)
- [Dataset](#-dataset)
- [Installation](#-installation)
- [Usage](#-usage)
- [Ablation Study](#-ablation-study)
- [Team](#-team)
- [Citation](#-citation)

---

## 🧠 Overview

Social media posts combine **text and images** to express complex sentiments that neither modality alone can fully convey. Existing multimodal methods apply **static, fixed-weight fusion** — treating both modalities equally regardless of their actual informativeness for a given sample.

**CAAF** solves this with a **per-sample adaptive attention gate** that dynamically learns how much to trust the text versus the image for each individual post.

### Key Contributions

| # | Contribution |
|---|---|
| 1️⃣ | **Cross-Modal Adaptive Attention Fusion (CAAF)** — per-sample gated weighting `[w_T, w_I]` with `Softmax` normalisation |
| 2️⃣ | **Twitter-RoBERTa + CLIP combination** — domain-specific text encoder + language-aligned image encoder; first use on combined MVSA benchmark |
| 3️⃣ | **Cross-source benchmark** — 19,177 samples from MVSA-Single, Memotion-7k, and Hateful Memes |
| 4️⃣ | **Interpretable attention analysis** — visualise which modality the model trusts per sentiment class |

---

## 🏗 Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        CAAF Framework                               │
│                                                                     │
│  Tweet Text T                     Tweet Image I                     │
│       │                                  │                          │
│       ▼                                  ▼                          │
│  Twitter-RoBERTa              CLIP ViT-B/32 (frozen)               │
│  (124M tweets)                (400M image-text pairs)               │
│       │                                  │                          │
│   CLS + Mean Pool              encode_image()                       │
│       │                                  │                          │
│  f_T ∈ ℝ^768               f_I ∈ ℝ^512                            │
│       │                                  │                          │
│       └──────────┬───────────────────────┘                          │
│                  ▼                                                   │
│         ┌─────────────────┐                                         │
│         │  CAAF Fusion    │                                         │
│         │                 │                                         │
│         │  t = GELU(BN(W_T·f_T))      ∈ ℝ^512                     │
│         │  v = GELU(BN(W_I·f_I))      ∈ ℝ^512                     │
│         │                 │                                         │
│         │  [w_T, w_I] = Softmax(W₂·Tanh(W₁·[t;v]))               │
│         │                 │                                         │
│         │  f = LayerNorm(w_T·t + w_I·v + 0.1·(t+v)/2)            │
│         └────────┬────────┘                                         │
│                  ▼                                                   │
│           Classifier Head                                            │
│         Linear → GELU → Linear                                      │
│                  ▼                                                   │
│    {Negative, Neutral, Positive}                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### Components

```python
# Text Encoder — Twitter-RoBERTa
f_T = (h_CLS + mean(aᵢ · hᵢ)) / 2   # CLS + mean pooling → ℝ^768

# Image Encoder — CLIP ViT-B/32 (frozen)
f_I = CLIP_image(I)                    # ℝ^512

# Projection
t = GELU(BN(W_T · f_T))               # ℝ^512
v = GELU(BN(W_I · f_I))               # ℝ^512

# Adaptive Attention Gate
[w_T, w_I] = Softmax(W₂ · Tanh(W₁ · [t; v]))   # w_T + w_I = 1

# Fusion with Residual
f = LayerNorm(w_T·t + w_I·v + 0.1·(t+v)/2)     # ℝ^512

# Loss
L = -Σ cₖ · [(1-ε)·yₖ + ε/K] · log(ŷₖ)         # ε=0.1, class-weighted
```

---

## 📊 Results

### Overall Performance

| Model | Modality | Accuracy | F1-Weighted | F1-Macro |
|-------|----------|----------|-------------|----------|
| DistilBERT | Text Only | 62.83% | 0.6292 | 0.6190 |
| ResNet50 | Image Only | 45.52% | 0.4489 | 0.4430 |
| **CAAF (Ours)** | **Text + Image** | **75.42%** | **0.7535** | **0.7410** |

### Comparison with State-of-the-Art

| Method | Dataset | Accuracy | F1-W | Year |
|--------|---------|----------|------|------|
| TomBERT | MVSA-Single | 67.1% | 0.671 | 2020 |
| BERES | Memotion | 69.4% | 0.690 | 2024 |
| SECIF | MVSA-Single | 71.8% | 0.714 | 2025 |
| AtCAF | Twitter-2015 | 74.2% | 0.738 | 2025 |
| **CAAF (Ours)** | **Combined** | **75.4%** | **0.754** | **2025** |

### Attention Weight Analysis

```
Mean text weight  : 0.72  ──────────────────────────░░░░░░░░
Mean image weight : 0.28  ────────────░░░░░░░░░░░░░░░░░░░░░

Per class (text weight):
  Negative  : 0.82  ██████████████████████████████████░░░░░
  Neutral   : 0.79  ████████████████████████████████░░░░░░░
  Positive  : 0.82  ██████████████████████████████████░░░░░

σ_text = σ_image ≈ 0.14  →  genuinely adaptive, not fixed
```

---

## 📦 Dataset

Combined benchmark of **19,177 image-text pairs** across 3 sentiment classes:

| Dataset | Samples | Positive | Neutral | Negative | Source |
|---------|---------|----------|---------|----------|--------|
| MVSA-Single | 4,869 | 42.1% | 34.0% | 23.8% | Twitter |
| Memotion-7k | 5,808 | 59.7% | 26.5% | 13.8% | Various |
| Hateful Memes | 8,500 | 50.0% | 0.0% | 50.0% | Social Media |
| **Total** | **19,177** | **50.9%** | **16.7%** | **32.4%** | Multi-source |

**Split:** 80% train (15,342) / 20% test (3,835) — stratified

**Kaggle datasets used:**
- `vincemarcs/mvsasingle`
- `williamscott701/memotion-dataset-7k`
- `datasets/hateful-memes`

---

## ⚙️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/caaf-multimodal-sentiment.git
cd caaf-multimodal-sentiment

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate          # Linux/Mac
# venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

### `requirements.txt`

```txt
torch>=2.0.0
transformers==4.41.0
open-clip-torch>=2.20.0
torchvision>=0.15.0
scikit-learn>=1.3.0
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
Pillow>=9.5.0
tqdm>=4.65.0
```

---

## 🚀 Usage

### On Kaggle (Recommended)

```
1. Upload CAAF_MVSA_Combined.ipynb to Kaggle
2. Add datasets:
     → vincemarcs/mvsasingle
     → vincemarcs/mvsamultiple
3. Settings → Accelerator → GPU P100
4. Run All Cells
```

### Locally

```python
# Load pre-trained CAAF model
import torch
from model import CAAFModel

model = CAAFModel()
model.load_state_dict(torch.load('checkpoints/best_caaf.pt'))
model.eval()

# Inference
from inference import predict_sentiment
result = predict_sentiment(
    text="This is absolutely amazing! 🔥",
    image_path="sample.jpg",
    model=model
)
print(result)  # {'sentiment': 'Positive', 'confidence': 0.92, 'w_text': 0.74, 'w_image': 0.26}
```

### Hyperparameters

| Parameter | Text Baseline | Image Baseline | CAAF |
|-----------|--------------|----------------|------|
| Model | DistilBERT-base | ResNet50 | Twitter-RoBERTa + CLIP |
| Batch Size | 32 | 64 | 16 |
| Epochs | 8 | 15 | 15 |
| LR (encoder) | 3×10⁻⁵ | 1×10⁻⁴ | 8×10⁻⁶ |
| LR (head/fusion) | 3×10⁻⁵ | 1×10⁻³ | 1.6×10⁻⁴ |
| Dropout | 0.3 | 0.3 | 0.15 |
| Fusion Dim | — | — | 512 |
| Early Stopping | Patience=3 | Patience=4 | Patience=4 |

---

## 🔬 Ablation Study

| Configuration | Accuracy | F1-W | ∆ F1 |
|---------------|----------|------|------|
| **Full CAAF** (all components) | **75.42%** | **0.7535** | — |
| w/o Residual Connection (α=0) | 74.18% | 0.7401 | −1.34% |
| w/o Attention Gate (uniform) | 73.45% | 0.7320 | −2.15% |
| w/o CLIP → ResNet50 features | 72.21% | 0.7321 | −2.14% |
| w/o Twitter-RoBERTa → DistilBERT | 69.16% | 0.6899 | −6.36% |
| Text Only (DistilBERT) | 62.83% | 0.6292 | −12.43% |

---

## 📁 Project Structure

```
caaf-multimodal-sentiment/
│
├── 📓 notebooks/
│   ├── CAAF_MVSA_Combined.ipynb      ← Main Kaggle notebook (run this)
│   └── exploratory_analysis.ipynb
│
├── 📊 outputs/
│   ├── fig1_eda.png                   ← EDA charts
│   ├── fig2_confusion_matrices.png    ← Confusion matrices
│   ├── fig3_performance.png           ← Bar charts
│   └── fig4_attention.png             ← Attention analysis
│
├── 📄 paper/
│   ├── CAAF_Q1_Paper.docx             ← Full Q1 paper (IEEE Access)
│   └── CAAF_Presentation.pptx         ← 14-slide team presentation
│
├── 📋 reports/
│   └── Team_senti_IAI_REPORT_grp9.pdf
│
├── requirements.txt
├── README.md
└── LICENSE
```

---

## 👥 Team

> **Group 9 — MIT Manipal, School of Computer Science & Engineering**

| Name | Role | Email |
|------|------|-------|
| Shetty Aniketh Nishikanth | Introduction & Architecture | shetty.mitmpl2024@learner.manipal.edu |
| Ayush K L | Related Work & Problem Statement | ayushkl15.mitmpl2024@learner.manipal.edu |
| Siddharth Prabhu | Dataset & Methodology | siddharth4.mitmpl2024@learner.manipal.edu |
| Sagar Riky Rodrigues | Implementation & Equations | sagar1.mitmpl2024@learner.manipal.edu |
| Aryan K Shetty | Results & Ablation | aryan.mitmpl2024@learner.manipal.edu |
| Pratheek Rayakar | Attention Analysis & Conclusion | pratheek.mitmpl2024@learner.manipal.edu |

---

## 📖 Citation

If you use this work, please cite:

```bibtex
@article{group9_caaf_2025,
  title     = {CAAF: Cross-Modal Adaptive Attention Fusion for
               Multimodal Sentiment Analysis on Social Media Data},
  author    = {Shetty, Aniketh Nishikanth and K L, Ayush and
               Prabhu, Siddharth and Rodrigues, Sagar Riky and
               Shetty, Aryan K and Rayakar, Pratheek},
  institution = {Manipal Institute of Technology, MAHE},
  year      = {2025},
  note      = {Target: IEEE Access (Q1)}
}
```

---

## 🔗 References

Key papers this work builds on:

- **Twitter-RoBERTa** — Barbieri et al., TweetEval, EMNLP 2020
- **CLIP** — Radford et al., ICML 2021
- **MVSA Dataset** — Niu et al., MMM 2016
- **TomBERT** — Xu et al., IEEE Transactions on Multimedia, 2020
- **AtCAF** — Huang et al., Information Fusion, 2025

---

<div align="center">

**⭐ Star this repo if you found it useful!**

`MIT Manipal` · `Group 9` · `IAI Project 2025` · `Target: IEEE Access Q1`

</div>
