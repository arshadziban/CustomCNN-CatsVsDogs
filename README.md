# CustomCNN-CatsVsDogs

A formal, end-to-end deep learning project for binary image classification (cats vs dogs) using a Custom CNN implemented in PyTorch.

This repository provides a complete notebook-based training pipeline with:
- Reproducible setup
- Automated dataset download via KaggleHub
- Robust dataset path discovery
- Strong training and evaluation transforms
- Custom CNN architecture
- Structured training and validation loops
- Best-model checkpointing
- Prediction visualization

## Table of Contents
- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [Model Architecture](#model-architecture)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [Training Configuration](#training-configuration)
- [Output Artifacts](#output-artifacts)
- [Methodology](#methodology)
- [Troubleshooting](#troubleshooting)
- [Future Improvements](#future-improvements)
- [License](#license)

## Project Overview
The project trains a Custom Convolutional Neural Network to classify images into two categories: cat and dog. The training pipeline is implemented in a single notebook (`code.ipynb`) and is designed for clarity, reproducibility, and practical experimentation.

The workflow includes:
1. Environment and seed initialization
2. Dataset retrieval from KaggleHub
3. Dynamic detection of valid class-folder roots
4. Data loader creation with augmentation
5. Model definition and initialization
6. Training and validation with metric tracking
7. Best-checkpoint saving
8. Visual prediction inspection

## Key Features
- Custom CNN (not transfer learning)
- Reproducible pipeline using fixed random seeds
- Automatic GPU/CPU device detection
- Robust class-name normalization and directory checks
- Data augmentation with crop, flip, rotation, jitter, and random erasing
- Stable optimization using AdamW + cosine annealing scheduler
- Label smoothing and gradient clipping support
- Validation split fallback when no test directory is available

## Model Architecture
The model is defined as `CustomCNN` with the following high-level design:
- Feature extractor:
  - Conv(3->32), BatchNorm, ReLU
  - Conv(32->32), BatchNorm, ReLU, MaxPool
  - Conv(32->64), BatchNorm, ReLU
  - Conv(64->64), BatchNorm, ReLU, MaxPool
  - Conv(64->128), BatchNorm, ReLU
  - Conv(128->128), BatchNorm, ReLU, MaxPool
  - Conv(128->256), BatchNorm, ReLU
  - AdaptiveAvgPool(1x1)
- Classifier:
  - Flatten
  - Linear(256->128), ReLU, Dropout(0.5)
  - Linear(128->num_classes)

## Project Structure
```text
CustomCNN-CIFAR10/
|-- code.ipynb
|-- requirements.txt
|-- best_cats_dogs_cnn.pt        # Generated after training
|-- .gitignore
|-- README.md
```

## Requirements
From `requirements.txt`:
- torch
- torchvision
- matplotlib
- numpy

The notebook also uses:
- kagglehub

## Installation
1. Clone the repository:
```bash
git clone https://github.com/arshadziban/CustomCNN-CatsVsDogs.git
cd CustomCNN-CatsVsDogs
```

2. Create and activate a virtual environment:
```bash
python -m venv env
```

Windows (PowerShell):
```powershell
.\env\Scripts\Activate.ps1
```

3. Install dependencies:
```bash
pip install -r requirements.txt
pip install kagglehub
```

## How to Run
1. Open `code.ipynb` in Jupyter or VS Code.
2. Execute all cells from top to bottom.
3. The notebook will:
   - Download and locate dataset files
   - Build loaders
   - Train and validate the model
   - Save the best checkpoint
   - Display sample predictions

## Training Configuration
Default configuration used in the notebook:
- image_size: 96
- batch_size: 32
- epochs: 15
- learning_rate: 3e-4
- weight_decay: 1e-4
- label_smoothing: 0.05
- grad_clip: 1.0
- val_split: 0.2 (used when no dedicated test directory exists)

## Output Artifacts
After training, the following artifact is generated:
- `best_cats_dogs_cnn.pt`

Saved checkpoint fields include:
- model_state_dict
- classes
- config
- val_acc

## Methodology
- Loss: CrossEntropyLoss with label smoothing
- Optimizer: AdamW
- Scheduler: CosineAnnealingLR
- Metrics: epoch-level loss and accuracy for train and validation sets
- Best model selection: highest validation accuracy

## Troubleshooting
- If CUDA is unavailable, the notebook will automatically run on CPU.
- If class folders are not detected automatically, verify dataset folder structure under the downloaded KaggleHub path.
- If package import issues occur, reinstall dependencies and restart the notebook kernel.

## Future Improvements
- Add confusion matrix and per-class metrics
- Add early stopping
- Add tensorboard logging
- Add CLI training script for non-notebook execution
- Add test-time augmentation and model ensembling

## License
No license file is currently included in this repository.
