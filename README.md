# Semi-Supervised Medical Image Segmentation using Hybrid Swin-UNet

A deep learning research project focused on improving colorectal polyp segmentation under limited labeled data using a **Hybrid Swin-UNet architecture**, confidence-based pseudo-labeling, and custom augmentation strategies.

The project explores how transformer-based feature extraction and semi-supervised learning can improve medical image segmentation performance while reducing dependence on manually annotated datasets.

## Overview

Medical image segmentation plays an important role in computer-aided diagnosis, particularly in identifying and localizing abnormalities in endoscopic images. However, acquiring large-scale pixel-level annotations requires significant medical expertise and manual effort.

This project investigates a semi-supervised segmentation framework that combines:

- Hybrid Swin Transformer and U-Net architecture.
- Confidence-based pseudo-label generation.
- PolypMix augmentation for improved data diversity.
- K-Means-based augmentation experimentation.
- Iterative model training and evaluation.

**Dataset:** CVC-ClinicDB (612 images)

## Key Features

- **Hybrid Swin-UNet:** Combines transformer-based contextual feature extraction with U-Net-style encoder-decoder segmentation.
- **Semi-Supervised Learning:** Leverages confidence-based pseudo-labeling to utilize unlabeled samples.
- **PolypMix Augmentation:** Introduces a specialized augmentation strategy to improve segmentation generalization.
- **K-Means Integration:** Experiments with clustering-assisted augmentation to evaluate its impact on segmentation performance.
- **Quantitative Evaluation:** Measures segmentation performance using Dice Score and other segmentation metrics.

## Architecture

The framework follows a hybrid segmentation and semi-supervised learning pipeline:

1. **Input Processing:** Preprocesses endoscopic images and prepares labeled and unlabeled samples.
2. **Feature Extraction:** Uses a Hybrid Swin-UNet architecture to capture local and global image features.
3. **Pseudo-Label Generation:** Generates predictions for unlabeled samples and selects confident predictions.
4. **Data Augmentation:** Applies PolypMix and clustering-assisted augmentation strategies.
5. **Model Optimization:** Trains the segmentation network using labeled data and selected pseudo-labels.
6. **Evaluation:** Compares segmentation performance across different experimental configurations.

## Experimental Results

The framework was evaluated on the CVC-ClinicDB dataset using different augmentation configurations.

| Experiment | Dice Score |
|---|---:|
| Baseline Hybrid Swin-UNet | 0.9139 |
| PolypMix 1.0 | 0.9421 |
| PolypMix 2.0 | **0.9443** |
| PolypMix + K-Means | 0.9410 |

### Performance Highlights

- Achieved a best Dice Score of **0.9443**.
- Improved Dice Score by approximately **3.04 percentage points** over the baseline.
- PolypMix 2.0 delivered the strongest performance among the evaluated configurations.
- Evaluated clustering-assisted augmentation against the primary PolypMix approach.

## Training Configuration

| Parameter | Configuration |
|---|---|
| Dataset | CVC-ClinicDB |
| Architecture | Hybrid Swin-UNet |
| Input Resolution | 224 × 224 |
| Batch Size | 8 |
| Optimizer | Adam |
| Learning Rate | 0.0001 |
| Maximum Epochs | 50 |
| Early Stopping Patience | 5 |
| Evaluation Metric | Dice Score |

## Tech Stack

- **Programming:** Python
- **Deep Learning:** PyTorch
- **Architecture:** Swin Transformer, U-Net
- **Image Processing:** OpenCV, NumPy
- **Machine Learning:** Scikit-learn
- **Evaluation:** Dice Score and segmentation metrics

## Getting Started

### Prerequisites

- Python 3.10+
- pip
- CUDA-compatible GPU (recommended for training)

### Installation

Clone the repository:

```bash
git clone https://github.com/tanishq3142/CAPSTONE-.git
cd CAPSTONE-
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Linux/macOS:

```bash
source venv/bin/activate
```

Install the dependencies:

```bash
pip install torch torchvision
pip install numpy opencv-python scikit-learn matplotlib
```

Install any additional dependencies specified by the project.

### Dataset Setup

Download the CVC-ClinicDB dataset and arrange the images and corresponding segmentation masks according to the dataset paths expected by the project.

Update the dataset configuration before starting training.

### Training and Evaluation

Use the training and evaluation scripts provided in the repository. Configure the dataset paths, model parameters, and experiment settings before execution.

*Refer to the repository's implementation for the exact entry-point commands.*

## Future Improvements

- Evaluate the architecture on additional medical segmentation datasets.
- Explore stronger pseudo-label filtering and consistency regularization.
- Investigate alternative transformer backbones.
- Improve generalization across different endoscopic imaging conditions.
- Explore model efficiency and inference optimization.

## Acknowledgements

This project was developed as an academic capstone research project, exploring semi-supervised learning and transformer-based architectures for medical image segmentation.

---

**Research Focus:** Medical Image Segmentation · Semi-Supervised Learning · Computer Vision · Vision Transformers · Deep Learning
