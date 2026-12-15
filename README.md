# Lung Cancer Detection from Chest X-rays with a Custom CNN

Binary classification of chest X-ray images (**cancer / no cancer**) with a lightweight convolutional neural network built and trained from scratch in PyTorch.

**Team project:** Aleksandra Zarija, Teodora Jezdimirović · Medical Image Analysis course, Faculty of Technical Sciences, University of Novi Sad

## Dataset
- **6,652** chest X-ray images with XML metadata (labels)
- After manual cleaning (removing images without the chest region and fixing rotated images), **3,851** images were usable
- Strong class imbalance: **705 with cancer** vs. **3,146 without cancer**
- Split: 75% train / 15% validation / 10% test

## Method
- **Preprocessing:** resized to 224×224 and normalized with ImageNet mean and standard deviation
- **Augmentation** (training set only): random rotation (±5°), translation and scaling
- **Class imbalance:** `WeightedRandomSampler`, so each training batch has roughly balanced classes
- **Model:** custom CNN with 3 convolutional blocks (Conv → BatchNorm → MaxPool → ReLU) and a sigmoid output. It has **~26k parameters**, compared with ~497k in the reference model.
- **Training:**
  - Loss: binary cross-entropy
  - Optimizer: AdamW with a `ReduceLROnPlateau` learning-rate scheduler
  - Regularization: L2 (λ = 1e-4)
  - Batch size 64, 50 epochs

## Results (test set, 385 images)

| Metric | Value |
|---|---|
| Accuracy | **87.5%** |
| Sensitivity (cancer class) | 82.5% |
| Specificity (no-cancer class) | 88.4% |

Confusion matrix:

|  | Predicted: cancer | Predicted: no cancer |
|---|---|---|
| **Actual: cancer** | 47 | 10 |
| **Actual: no cancer** | 38 | 290 |

For comparison, the reference model ([Pillai, 2022](https://doi.org/10.4236/jilsa.2022.144004)) reports 85% accuracy with about 19× more parameters, on a different multi-label task.

## Repository structure
| File | Description |
|---|---|
| `Recognizing the presence of cancer on lung X-rays.ipynb` | Full pipeline: data cleaning, dataset and sampler, augmentation, CNN model, training, evaluation (accuracy, per-class accuracy, confusion matrix, ROC curve) and single-image inference |
| `Prepoznavanje prisustva raka na rendgenskim snimcima pluca - prezentacija.pdf` | Project presentation (Serbian) |

*The dataset is not included in the repository.*

## Technologies
Python · PyTorch · torchvision · OpenCV · NumPy · scikit-learn · matplotlib · Google Colab

## Reference
Pillai, A. S. (2022). *Multi-Label Chest X-Ray Classification via Deep Learning.* Journal of Intelligent Learning Systems and Applications, 14, 43–56.
