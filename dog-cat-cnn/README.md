# PawsAI Studio — Dog vs Cat Image Classification Using a Three-Layer CNN

## 1. Project Overview
A full-stack deep learning application that classifies images as **Dog** or **Cat** using a custom **Convolutional Neural Network (CNN) with exactly three convolutional layers**, built with TensorFlow/Keras and served via an industry-style Streamlit dashboard.

## 2. Key Features
- **Preserved 3-Layer CNN Architecture**: Three `Conv2D + MaxPooling2D` feature extraction blocks (`32 -> 64 -> 128` filters) with training-time augmentation, rescaling (`1/255`), `Flatten`, `Dense(128)`, `Dropout(0.5)`, and `Sigmoid` output.
- **Classifier Studio**: Drag-and-drop JPG/JPEG/PNG upload, instant image preview & metadata inspection, error handling for corrupt files, loading indicator, prominent Dog/Cat prediction card, confidence progress bar, dual class probabilities, and one-click clear/reset.
- **Analytics Dashboard**: Live session tracking of total images classified, Dog vs Cat prediction counts, average prediction confidence, class distribution chart, and downloadable CSV prediction history.
- **Model Performance**: Authentic training/validation accuracy & loss curves, best-epoch indicators, held-out test confusion matrix, precision/recall/F1-score metrics, and 3-layer CNN tensor progression visualizations (loaded solely from real model artifacts).
- **CNN Architecture & Technical Guide**: Visual block diagram, layer-by-layer specification table, and a clear walkthrough of how an image flows through the three convolutional layers.

## 3. CNN Architecture
| Layer | Output Shape | Parameters | Role |
|---|---|---|---|
| Input | 150×150×3 | 0 | RGB image input |
| RandomFlip / RandomRotation / RandomZoom | 150×150×3 | 0 | Training-only augmentation |
| Rescaling (`1/255`) | 150×150×3 | 0 | Pixel normalization `[0, 1]` |
| `Conv2D(32, 3×3, ReLU)` | 148×148×32 | 896 | Conv Layer 1 (edges & gradients) |
| `MaxPooling2D(2×2)` | 74×74×32 | 0 | Spatial downsampling |
| `Conv2D(64, 3×3, ReLU)` | 72×72×64 | 18,496 | Conv Layer 2 (textures & fur motifs) |
| `MaxPooling2D(2×2)` | 36×36×64 | 0 | Spatial downsampling |
| `Conv2D(128, 3×3, ReLU)` | 34×34×128 | 73,856 | Conv Layer 3 (semantic parts) |
| `MaxPooling2D(2×2)` | 17×17×128 | 0 | Spatial downsampling |
| `Flatten` | 36,992 | 0 | Feature vectorization |
| `Dense(128, ReLU)` | 128 | 4,735,104 | Classifier hidden layer |
| `Dropout(0.5)` | 128 | 0 | Regularization |
| `Dense(1, Sigmoid)` | 1 | 129 | Outputs `P(Dog)` (`>= 0.5` = Dog) |

**Total Parameters:** `4,828,481` · **Loss:** Binary Crossentropy · **Optimizer:** Adam (`lr = 0.001`)

## 4. Installation (Windows)
```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
> **Note:** Use Python 3.10–3.12 (64-bit) for official TensorFlow Windows compatibility. If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope Process Bypass`.

## 5. Dataset Preparation
Download the **Dogs vs Cats** dataset (`train.zip` from Kaggle or Microsoft PetImages) and extract images inside `dataset/raw/`, then run:
```powershell
python -m utils.prepare_dataset
```
For quick CPU experiments:
```powershell
python -m utils.prepare_dataset --max-per-class 1000
```

## 6. Training & Evaluation
Train the 3-layer CNN:
```powershell
python train.py
python train.py --epochs 10 --batch-size 32
```
Evaluate on the held-out test split:
```powershell
python evaluate.py
```
Artifacts saved to `models/`:
- `dog_cat_cnn.keras`
- `training_history.csv` & `training_history.png`
- `confusion_matrix.png`, `classification_report.csv`, `test_metrics.json`, `results_summary.md`

## 7. Launching the Web Application
```powershell
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

## 8. Project Structure
```text
dog-cat-cnn/
├── .streamlit/
│   └── config.toml
├── dataset/
│   ├── raw/
│   ├── train/
│   ├── val/
│   └── test/
├── models/
├── utils/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── inference.py
│   ├── model_spec.py
│   ├── prepare_dataset.py
│   ├── preprocessing.py
│   ├── ui_components.py
│   └── visualization.py
├── app.py
├── evaluate.py
├── model.py
├── README.md
├── requirements.txt
└── train.py
```
