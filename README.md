# Corn Leaf Health Classifier

A computer vision project that uses transfer learning with **EfficientNet-B0** to classify corn leaf images into four health categories: Blight, Common Rust, Gray Leaf Spot, and Healthy.

Developed as the Fall 2026 Mississippi State University AI Fundamentals group project (Group 17).

## Results

| Metric | Result |
| --- | ---: |
| Final test accuracy | **95.81%** |
| Correct test predictions | 572 / 597 |
| Validation accuracy (selected checkpoint) | 96.32% |
| Test macro F1 | 0.9451 |

| Class | Test recall |
| --- | ---: |
| Blight | 93.25% |
| Common Rust | 98.40% |
| Gray Leaf Spot | 86.42% |
| Healthy | 100.00% |

## Approach

- Expanded the original 2,987-image training set with 1,399 screened images from a second dataset, for **4,386 training images**.
- Preserved the original validation and test memberships (598 and 597 images, respectively).
- Trained the classifier head and fine-tuned the later feature layers using PyTorch, with image augmentation during fine-tuning.
- Selected the checkpoint by validation macro F1; evaluated the selected October 20 checkpoint on November 17, 2026, without retraining.

## Notebook

[**View the Jupyter notebook**](Corn%20Leaf%20Health%20Classifier.ipynb)

The notebook includes data preparation, model training, recorded accuracy curves, a confusion matrix, and the final evaluation. Open it in Google Colab or a compatible Jupyter environment. Leave `RUN_TRAINING = False` to review the recorded results; enable training for a fresh run. The original trained weights are not included in this repository.

## Data sources and limitations

- [Project-AgML corn maize leaf disease dataset](https://huggingface.co/datasets/Project-AgML/corn_maize_leaf_disease)
- [Faruk Ahmed, MLD: A Multi-Class Maize Leaf Disease Image Dataset from Bangladesh, v1](https://doi.org/10.17632/3myfctrgk3.1) (CC BY 4.0)
- PyTorch tutorial and torchvision EfficientNet-B0 pretrained weights.

The reported results apply to the original dataset split, which had been used earlier in the project. Independent field-photo testing remains future work; this is not a field-validated diagnostic tool.
