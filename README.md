# TACO-Clean: Balanced Waste vs. Clean Environment Benchmark & Lightweight ONNX Classifier

[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6-ee4c2c.svg)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-124%20MB%20RAM-purple.svg)](https://onnxruntime.ai/)
[![Accuracy](https://img.shields.io/badge/Val%20Accuracy-98.16%25-brightgreen.svg)](#2-hyperparameter-optimization--anti-overfitting-15-epochs)
[![Recall](https://img.shields.io/badge/Waste%20Recall-99.67%25-brightgreen.svg)](#2-hyperparameter-optimization--anti-overfitting-15-epochs)

**TACO-Clean** is a curated, balanced binary image classification dataset (**2,718 images**) and lightweight production benchmark designed to solve one of the biggest practical bottlenecks in outdoor litter detection: **high false-positive rates on clean natural and urban surfaces**.

Most open waste datasets (such as TrashNet and TACO) consist almost exclusively of *positive* images containing litter. Models trained only on positive samples frequently misclassify dry leaves, pebbles, asphalt cracks, and tree shadows as trash in real-world deployments. **TACO-Clean** addresses this gap by balancing **1,500 outdoor waste images** from [TACO](https://github.com/pedropro/TACO) with **1,218 clean environment images** curated across **5 distinct ground surface types** from Creative Commons–licensed Wikimedia Commons sources.

This repository also includes:
- A fair **4-architecture benchmark** (ResNet18, MobileNetV3-Large, EfficientNet-B0, ConvNeXt-Tiny)
- A **15-epoch regularized fine-tuning pipeline** that cuts false positives by **52.6%**
- A **ready-to-run 16.03 MB ONNX model** running in **8–24 ms on CPU** using only **124 MB RAM** (deployed live in the *Temiz Nokta* crowdsourced civic-tech platform for both **pre-cleanup litter detection** and **post-cleanup proof verification**).

---

## Dataset Overview (`2,718` Images)

| Split | Waste (`TACO`) | Clean (`Wikimedia Commons`) | Total |
| :--- | :---: | :---: | :---: |
| **Train (80%)** | 1,200 | 974 | **2,174** |
| **Validation (20%)** | 300 | 244 | **544** |
| **Total** | **1,500** | **1,218** | **2,718** |

**Clean Environment Surface Breakdown (1,218 Negative Samples):**
- Sidewalks / Pavements: `360`
- Lawn / Grass / Parks: `340`
- Asphalt / Urban Streets: `280`
- Forest Trails: `148`
- Footpaths: `90`

<p align="center">
  <img src="assets/dataset_characteristics.png" alt="Dataset Class and Surface Distribution" width="90%">
</p>

### Preprocessing & Anti-Overfitting Pipeline
All images are standardized to 3-channel RGB, stripped of EXIF metadata (privacy-preserving), pre-cached at `256x256` for fast I/O, and normalized with ImageNet statistics. Training uses `RandomResizedCrop(224)`, `RandomHorizontalFlip`, `RandomRotation(±15°)`, `ColorJitter`, and `RandomErasing(p=0.25)`.

<p align="center">
  <img src="assets/preprocessing_augmentation_pipeline.png" alt="Preprocessing and Augmentation Pipeline" width="90%">
</p>

> **Download the Dataset:** Download the pre-resized `256x256` balanced dataset archive (`TACO-Clean-2718-256x256.zip`, ~63 MB) from the **Releases** tab of this repository (or recreate the clean subset directly via `scripts/download_clean_wikimedia.py`).

---

## Experimental Results

### 1. Four-Architecture Baseline Benchmark (10 Epochs, RTX 3050 GPU)

| Architecture | Accuracy (%) | Recall (%) | F1-Score (%) | Model Size (MB) | GPU Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ResNet18 | 95.22 | 98.67 | 95.79 | 42.7 | 6.5 |
| **MobileNetV3-Large (Selected)** | **96.51** | **100.00** | **96.93** | **16.2** | **19.8** |
| EfficientNet-B0 | 97.06 | 99.00 | 97.38 | 15.6 | 30.9 |
| ConvNeXt-Tiny | 99.26 | 100.00 | 99.34 | 106.2 | 18.0 |

Although **ConvNeXt-Tiny** (28.6M params, 106.2 MB) achieved the highest raw validation accuracy, its training loss collapsed to `0.0004`, signaling over-parameterization and mild overfitting risk on a 2.7k dataset alongside heavy server footprint. **MobileNetV3-Large** (5.4M params, 16.2 MB) achieved **100% waste recall** with 6.5× smaller size and was selected as the production candidate.

<p align="center">
  <img src="assets/real_4_models_comparison.png" alt="4-Model Accuracy and Cost Comparison" width="90%">
</p>
<p align="center">
  <img src="assets/real_4_models_loss_curves.png" alt="4-Model Training Loss and Accuracy Curves" width="90%">
</p>

---

### 2. Hyperparameter Optimization & Anti-Overfitting (15 Epochs)

Applying **Dropout (`0.3`)**, **AdamW Weight Decay (`0.01`)**, **Label Smoothing (`0.1`)**, **Cosine Annealing LR**, and **RandomErasing (`p=0.25`)** dramatically improved generalization and cut clean-ground false positives in half:

| Metric | Baseline (10 Epochs) | Fine-Tuned (15 Epochs, Best Ep. 9) | Improvement |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 96.51% | **98.16%** | **+1.65%** |
| **Precision** | 94.04% | **97.08%** | **+3.04%** |
| **Recall (Waste)** | 100.00% | **99.67%** (299/300) | -0.33% |
| **F1-Score** | 96.93% | **98.36%** | **+1.43%** |
| **False Positives (Clean -> Waste)** | 19 | **9** | **-52.6%** |
| **Train / Val Loss** | 0.0061 / 0.1004 | **0.2183 / 0.2407** | Balanced (No Overfitting) |

<p align="center">
  <img src="assets/finetuned_training_curves.png" alt="Fine-Tuned MobileNetV3 Training Curves" width="90%">
</p>
<p align="center">
  <img src="assets/finetuned_confusion_matrix.png" alt="Fine-Tuned MobileNetV3 Confusion Matrix" width="55%">
</p>

---

### 3. Production Optimization: PyTorch to ONNX Runtime

To run reliably inside free-tier cloud servers (`512 MB RAM` limit, CPU-only), the fine-tuned MobileNetV3-Large model was exported to full-precision **ONNX (opset 17)**:

| Metric | PyTorch (Local) | ONNX Runtime (Cloud CPU) |
| :--- | :---: | :---: |
| **Model File Size** | 16.24 MB | **16.03 MB** |
| **Live Runtime RAM** | ~400–450 MB | **124 MB** |
| **Max Probability Diff** | Reference | **`1.2e-7` (Zero Quality Loss)** |
| **Cloud CPU Latency** | — | **8–24 ms / image** |

---

## Quickstart: Run Inference in 10 Seconds

The trained ONNX model is already included at `models/mobilenetv3_large_taco_clean.onnx`.

```bash
git clone https://github.com/<your-username>/TACO-Clean-Dataset.git
cd TACO-Clean-Dataset
pip install onnxruntime pillow numpy

python scripts/infer_onnx.py path/to/street_photo.jpg
```

Example output:
```json
{
  "prediction": "WASTE",
  "confidence": 0.9453,
  "waste_probability": 0.9453,
  "clean_probability": 0.0547,
  "threshold": 0.65,
  "inference_time_ms": 18
}
```

---

## Reproduce Training

```bash
# 1. Install full dependencies
pip install -r requirements.txt

# 2. Download clean environment negative samples (Wikimedia Commons)
python scripts/download_clean_wikimedia.py

# 3. Fine-tune MobileNetV3-Large with regularization (15 epochs)
python scripts/train_finetuned_mobilenet.py --data-dir dataset_cached --epochs 15

# 4. Export & verify PyTorch -> ONNX numerical equivalence
python scripts/export_to_onnx.py --weights output/best_finetuned_mobilenetv3.pt --out models/mobilenetv3_large_taco_clean.onnx
```

---

## Credits, Licenses & Citation

- **Code & Model Weights:** Released under the [MIT License](LICENSE).
- **Waste Class Images:** Derived from the open-source [TACO (Trash Annotations in Context)](https://github.com/pedropro/TACO) dataset by Pedro F. Proença and Pedro Simões (2020). Please cite TACO when using this dataset.
- **Clean Class Images:** Curated from Creative Commons–licensed outdoor ground photographs via the [Wikimedia Commons API](https://commons.wikimedia.org/).

### BibTeX
```bibtex
@misc{yucel2026tacoclean,
  author       = {Ezgi Y{\"u}cel},
  title        = {TACO-Clean: Balanced Outdoor Waste vs. Clean Environment Dataset and Lightweight ONNX Benchmark},
  year         = {2026},
  howpublished = {\url{https://github.com/ezgiycel28/TACO-Clean-Dataset}},
  note         = {Developed at Erciyes University, Department of Computer Engineering (Temiz Nokta Project)}
}

@article{proenca2020taco,
  title   = {TACO: Trash Annotations in Context for Litter Detection},
  author  = {Proen\c{c}a, Pedro F. and Sim\~{o}es, Pedro},
  journal = {arXiv preprint arXiv:2003.06975},
  year    = {2020}
}
```
