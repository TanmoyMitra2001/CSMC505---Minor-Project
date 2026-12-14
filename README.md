# Hyperspectral Image Classification Using 1D, 2D and 3D CNN on the Indian Pines Dataset

MCA Minor Project, Department of Computer Science & Engineering, Tezpur University (2026)

| | |
|---|---|
| **Student** | Tanmoy Mitra (Roll No. CSM25061) |
| **Supervisor** | Dr. Swarnajyoti Patra, Associate Professor |
| **Duration** | 6 months (academic session 2025-2026) |

## Overview

This project classifies every labelled pixel of the Indian Pines hyperspectral scene into 16 land-cover classes using three families of Convolutional Neural Networks, and compares them on the same train/test split:

- **1D CNN**: uses only the 200-band spectrum of a pixel.
- **2D CNN** (basic and deep with batch normalisation): uses 5x5 spatial patches with the bands as channels.
- **3D CNN** (with batch normalisation): convolves jointly over height, width and bands.

## Dataset

| Item | Value |
|---|---|
| Sensor | AVIRIS, north-western Indiana, USA |
| Size | 145 x 145 pixels |
| Bands | 220, reduced to 200 after removing water-absorption bands |
| Labelled pixels | 10,249 of 21,025 |
| Classes | 16 (strongly imbalanced: Soybean-mintill 2455 pixels, Oats 20) |

Files used: the corrected data cube (`Indian_pines_corrected.mat`) and the ground truth (`Indian_pines_gt.mat`). The dataset is open and contains no private data.

## Method

1. Load the 145 x 145 x 200 cube and the ground truth, and verify shapes.
2. Normalise the cube band-wise.
3. Pad the cube by 2 pixels (same padding) and extract a 5 x 5 x 200 patch around every labelled pixel. The label is the class of the centre pixel.
4. Stratified split: 20% train (2049 patches), 80% test (8200 patches).
5. Train the CNNs, predict on the test patches, and compute OA, AA, Kappa, per-class accuracy and the confusion matrix.

## Model architectures

| Model | Layers | Parameters |
|---|---|---|
| 1D CNN | Conv1D 16 (k=7) - MaxPool - Conv1D 32 (k=5) - MaxPool - Dense 128 - Dropout 0.3 - Dense 16 | 209,712 |
| 2D CNN (basic) | Conv2D 32 - MaxPool - Conv2D 64 - Dense 128 - Dropout 0.4 - Dense 16 | 111,088 |
| 2D CNN (deep, BN) | Conv2D 32/64/128 with BN, one MaxPool, Dense 256 + BN - Dropout 0.5 - Dense 16 | 287,344 |
| 3D CNN (BN) | Conv3D 8 (3x3x7) / 16 (3x3x5) / 32 (3x3x3) with BN and MaxPool3D - Dense 128 + BN - Dropout 0.5 - Dense 16 | 432,672 |

## Training setup

| Parameter | Value |
|---|---|
| Optimiser | Adam |
| Learning rate | 0.001 (1D, basic 2D, 3D); 0.0001 (deep 2D) |
| Loss | Sparse categorical cross-entropy |
| Batch size | 64 |
| Epochs | 30 |
| Random seed | 42 (data split; 3D CNN initialisation) |
| Hardware | 1D and 2D: laptop, CPU only (8 GB RAM). 3D: Kaggle, NVIDIA Tesla T4 (one GPU) |

## Results (8200 test pixels)

| Model | OA (%) | AA (%) | Kappa |
|---|---|---|---|
| 1D CNN | 83.79 | **81.96** | 0.8144 |
| 2D CNN (basic) | 68.78 | 58.40 | 0.6377 |
| 2D CNN (deep, BN) | 84.78 | 80.61 | 0.8247 |
| 3D CNN (BN) | **85.59** | 77.44 | **0.8349** |

Key findings:

- The 3D CNN gives the best OA and Kappa; the 1D CNN gives the best AA.
- The top three models differ by only about 2% OA, so no model is conclusively best.
- Spatial context helps structured classes, e.g. Buildings-Grass-Trees-Drives rises from 50.81% (1D) to 91.26% (3D).
- Corn and soybean classes have overlapping spectra and remain the main source of error.
- Rare classes (Alfalfa, Oats, Grass-pasture-mowed) are hard because very few training pixels exist.

## Limitations

- Each model was trained once on a single split.
- The best epoch of the 2D and 3D models was chosen using test accuracy, so scores may be slightly optimistic.
- Models used different learning rates and normalisation.
- Neighbouring patches overlap between the train and test sets.

## Requirements

- Python 3, TensorFlow/Keras, NumPy, SciPy, pandas, scikit-learn, Matplotlib, seaborn, Jupyter Notebook
- 8 GB RAM minimum (16 GB recommended for the 3D CNN); an NVIDIA GPU with 4 GB or more VRAM is optional but recommended

## How to run

1. Place `Indian_pines_corrected.mat` and `Indian_pines_gt.mat` in the project folder.
2. Open the notebooks in Jupyter (or Kaggle for the 3D CNN) and run them in order: data loading and normalisation, patch extraction, model training, evaluation.
3. Keep the random seed at 42 to reproduce the reported split and results.

## Future work

- Repeat runs with different seeds and add a separate validation set.
- Evaluate on Salinas and Pavia University.
- PCA or band selection, and hybrid 3D-2D models (e.g. HybridSN).
- Data augmentation and class weighting for rare classes; attention and Transformer models.

## References

1. M. F. Baumgardner, L. L. Biehl, D. A. Landgrebe, "220 band AVIRIS hyperspectral image data set: June 12, 1992 Indian Pine test site 3," Purdue University Research Repository, 2015.
2. Y. Chen, H. Jiang, C. Li, X. Jia, P. Ghamisi, "Deep feature extraction and classification of hyperspectral images based on convolutional neural networks," IEEE TGRS, vol. 54, no. 10, 2016.
3. A. Ben Hamida, A. Benoit, P. Lambert, C. Ben Amar, "3-D deep learning approach for remote sensing image classification," IEEE TGRS, vol. 56, no. 8, 2018.
4. S. K. Roy, G. Krishna, S. R. Dubey, B. B. Chaudhuri, "HybridSN: Exploring 3-D-2-D CNN feature hierarchy for hyperspectral image classification," IEEE GRSL, vol. 17, no. 2, 2020.
