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

## Install the Python application

The installable command-line application classifies a local corn-leaf image without running the notebook or downloading the training datasets. Use Python 3.10–3.13 and a virtual environment.

```bash
git clone https://github.com/TruthAndReconciliation/CornLeafClassifier.git
cd CornLeafClassifier
python -m venv .venv
source .venv/bin/activate  # macOS/Linux; Windows: .venv\\Scripts\\activate
python -m pip install .
corn-leaf --help
```

### Model weights

The original trained checkpoint is required for inference. The source package does not yet include it. Obtain the exact October 20 expanded-data run, fine-tuning epoch 16, `best_validation_model.pt` from the project archive. The application verifies its SHA-256 checksum and rejects different or missing weights rather than returning predictions from an untrained network.

```bash
corn-leaf install-model /path/to/best_validation_model.pt
corn-leaf classify /path/to/leaf.jpg
corn-leaf classify /path/to/leaf.jpg --json
```

Alternatively, pass the checkpoint explicitly:

```bash
corn-leaf classify leaf.jpg --model /path/to/best_validation_model.pt
```

CPU inference is the default. Use `--device mps` on a compatible Apple Silicon Mac, or `--device cuda` on a compatible NVIDIA setup. The model uses the original bilinear resize, center crop and ImageNet normalization. Output includes the predicted label and all four softmax model scores; these are not calibrated confidence estimates or a diagnosis.

### Python API

```python
from pathlib import Path
from corn_leaf_classifier.classifier import CornLeafClassifier

classifier = CornLeafClassifier()
print(classifier.predict(Path("leaf.jpg")))
```

### Tests

```bash
python -m unittest discover -s tests -v
```

Tests exercise the installed CLI, preprocessing, checksum rejection and inference using synthetic fixture weights. They do not reproduce the recorded 95.81% accuracy without the original checkpoint and test data. The raw datasets are deliberately not bundled; the notebook preserves the source references and the fixed split.

## Notebook

[**View the Jupyter notebook**](Corn%20Leaf%20Health%20Classifier.ipynb)

The notebook includes data preparation, model training, recorded accuracy curves, a confusion matrix, and the final evaluation. Open it in Google Colab or a compatible Jupyter environment. Leave `RUN_TRAINING = False` to review the recorded results; enable training for a fresh run. The notebook’s historical results remain unchanged.

## Data sources and limitations

- [Project-AgML corn maize leaf disease dataset](https://huggingface.co/datasets/Project-AgML/corn_maize_leaf_disease)
- [Faruk Ahmed, MLD: A Multi-Class Maize Leaf Disease Image Dataset from Bangladesh, v1](https://doi.org/10.17632/3myfctrgk3.1) (CC BY 4.0)
- PyTorch tutorial and torchvision EfficientNet-B0 pretrained weights.

The reported results apply to the original dataset split, which had been used earlier in the project. Independent field-photo testing remains future work; this is not a field-validated diagnostic tool.

