

# Self-Supervised Feature Extraction for Low-Label Medical Imaging 🫁

![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![PyTorch Lightning](https://img.shields.io/badge/pytorch--lightning-792EE5?style=for-the-badge&logo=pytorchlightning&logoColor=white)
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)

## 📌 Overview
In the medical technology sector, vast amounts of imaging data are generated daily, but acquiring expert-level annotations is expensive and time-consuming. This project addresses the "data labeling bottleneck" by implementing a **Self-Supervised Learning (SSL)** pipeline based on the **SimCLR** (Simple Framework for Contrastive Learning of Visual Representations) architecture.

By utilizing contrastive learning, the model extracts high-quality, generalized structural features from raw, **unannotated** Chest X-ray scans. A linear probe evaluation demonstrates that this pre-trained backbone can achieve highly accurate downstream classification (Normal vs. Pneumonia) using only a fraction of the standard labeled data requirement.

## 🧠 Architecture & Methodology

This project utilizes a ResNet-18 backbone and an MLP projection head, optimized via the **NT-Xent (Normalized Temperature-scaled Cross Entropy) Loss**:

$$L_{i,j} = -\log \frac{\exp(\text{sim}(z_i, z_j) / \tau)}{\sum_{k=1}^{2N} \mathbb{1}_{[k \neq i]} \exp(\text{sim}(z_i, z_k) / \tau)}$$

1. **Stochastic Data Augmentation:** Each unannotated image is transformed into two correlated views (positive pairs) using random cropping, color jittering, and Gaussian blurring.
2. **Base Encoder:** A ResNet extracts representation vectors from the augmented views.
3. **Projection Head:** A non-linear MLP maps representations to the space where contrastive loss is applied, maximizing agreement between positive pairs while pushing away negative pairs in the batch.
4. **Linear Probing:** The base encoder is frozen, and a linear classifier is trained on top of the representations using a minimal labeled subset.

## 📊 Results
* **Pre-training Data:** ~4,000 Unlabeled NIH Chest X-rays.
* **Evaluation Data:** ~400 Labeled Scans (Normal vs. Pneumonia).
* **Downstream Accuracy:** **91.3%** classification accuracy achieved after 10 pre-training epochs, significantly outperforming supervised models trained from scratch on the same 400 images.

## 📂 Repository Structure
```text
├── dataset.py          # Custom ContrastiveTransformations pipeline
├── med_dataset.py      # Custom PyTorch Dataset for loading unannotated images
├── model.py            # ResNet Backbone & MLP Projection Head initialization
├── main.py             # PyTorch Lightning module (SimCLR & NT-Xent Loss) + Pre-training loop
└── evaluate.py         # Linear probing and evaluation script
```

## 🚀 Getting Started
1. Installation
Clone the repository and install the required dependencies:
```
git clone [https://github.com/YOUR_USERNAME/simclr-med-imaging.git](https://github.com/YOUR_USERNAME/simclr-med-imaging.git)
cd simclr-med-imaging
pip install torch torchvision pytorch-lightning Pillow
```
2. Dataset Preparation
Create a directory named medical_scans/ in the root folder.

Place your raw, unannotated .jpeg or .png X-ray images directly into this folder (no subdirectories needed).

For evaluation, create a labeled_scans/ directory formatted for ImageFolder (e.g., labeled_scans/NORMAL/ and labeled_scans/PNEUMONIA/).

3. Pre-Training the Model (Unsupervised)
Run the main script to begin contrastive pre-training. PyTorch Lightning will automatically detect your GPU/MPS hardware.

```
python main.py
```
checkpoints will be saved automatically in the lightning_logs/ directory.

4. Linear Probe Evaluation
Once pre-training is complete, update the CHECKPOINT_PATH inside evaluate.py to point to your newly generated .ckpt file. Then, run:
```
python evaluate.py
```

## 🛠️ Built With
PyTorch Lightning - For scalable, boilerplate-free model training.

Torchvision - For model architectures and heavy data augmentation.

## Developed as an exploration into Foundation Models for Medical Technology.

