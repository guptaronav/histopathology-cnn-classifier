# Histopathology CNN Classifier

A deep learning model for histology image classification using convolutional neural networks, data augmentation, and transfer learning.

## Overview

This project implements an expert-level diagnostic model for histopathology tissue classification. It uses three main techniques:

1. **Baseline CNN**: A custom convolutional neural network architecture
2. **Data Augmentation**: Techniques to improve model robustness (flipping, rotation, brightness adjustment)
3. **Transfer Learning**: Leverages pre-trained ResNet50 for improved performance
4. **Grad-CAM Visualization**: Model interpretability through gradient-weighted class activation mapping

## Features

- Multi-class tissue classification (8 classes: adipose, complex, debris, empty, lympho, mucosa, stroma, tumor)
- Data augmentation pipeline
- Transfer learning with ResNet50
- Model interpretability with Grad-CAM visualizations
- Comprehensive evaluation metrics and confusion matrices

## Requirements

Install the required packages:

```bash
pip install tensorflow numpy pandas scikit-learn scikit-image matplotlib seaborn
```

## Data

The program expects two data files in the current directory:
- `images.npy`: NumPy array containing histology images
- `labels.npy`: NumPy array containing corresponding labels

Update the `DATA_DIR` variable in the script if your data files are located elsewhere.

## Usage

Run the complete pipeline:

```bash
python histoproject.py
```

The program will:
1. Load and preprocess the data
2. Train a baseline CNN model
3. Apply data augmentation and retrain
4. Build and train a transfer learning model using ResNet50
5. Generate Grad-CAM visualizations for model interpretability
6. Display evaluation metrics and confusion matrices

## Model Architecture

### Baseline CNN
- 4 convolutional layers with increasing filters (8, 16, 32, 64)
- MaxPooling layers for dimensionality reduction
- Dense layer with dropout for regularization
- Softmax output layer for multi-class classification

### Transfer Learning Model
- ResNet50 base (pre-trained on ImageNet)
- Custom dense layers (128 units) with dropout
- Fine-tuned on histopathology data

## Results

The program outputs:
- Training and validation accuracy/loss plots
- Classification reports with precision, recall, and F1-scores
- Confusion matrices
- Grad-CAM heatmaps showing model attention

## License

This project is open source and available for educational and research purposes.

