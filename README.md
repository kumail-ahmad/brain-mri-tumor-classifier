# Brain MRI Tumor Classifier

A PyTorch image classification pipeline and FastAPI web application for classifying brain MRI scans into four categories (`glioma`, `meningioma`, `notumor`, `pituitary`) with Grad-CAM localization overlays.

## Features

- **4-Class MRI Classification:** Fine-tuned ResNet-18 classifier trained on a balanced subset of `Hemg/Brain-Tumor-MRI-Dataset`.
- **Grad-CAM Visualization:** Computes gradient-weighted class activation maps from `layer4[-1]` and overlays them onto the input scan.
- **Evaluation Reporting:** Generates held-out test metrics (`artifacts/metrics.json`), a confusion matrix, and training/validation curves.
- **Web Interface:** Single-page FastAPI UI for uploading custom MRI scans, testing held-out samples, and inspecting model evaluation metrics.

## Results

Evaluated on a held-out test set of **120 MRI scans** (30 per class) from a stratified 70% / 15% / 15% split of 800 balanced slices (560 train, 120 validation, 120 test):

- **Test Accuracy:** `96.67%` (116 / 120)
- **Test Macro F1-Score:** `96.64%`
- **Best Validation Accuracy:** `86.67%` (8 epochs, CPU training time: `272.7s`)

| Class | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| `glioma` | 93.75% | 100.00% | 96.77% | 30 |
| `meningioma` | 96.43% | 90.00% | 93.10% | 30 |
| `notumor` | 96.67% | 96.67% | 96.67% | 30 |
| `pituitary` | 100.00% | 100.00% | 100.00% | 30 |

| Confusion Matrix | Training Curves |
| :---: | :---: |
| ![Confusion Matrix](artifacts/confusion_matrix.png) | ![Training Curves](artifacts/training_curves.png) |

## Architecture & Training

- **Dataset (`src/prepare_data.py`):** Downloads the dataset parquet from HuggingFace (`Hemg/Brain-Tumor-MRI-Dataset`), samples 200 images per class (configurable via `--per-class`), performs a stratified 70/15/15 train/val/test split (`seed=42`), and saves 2 held-out test samples per class to `sample_mris/`.
- **Backbone (`src/model.py`):** ImageNet-pretrained `torchvision.models.resnet18`. Layers `conv1` through `layer3` are frozen; `layer4` and a custom head (`Dropout(0.3) -> Linear(512, 128) -> ReLU -> Dropout(0.2) -> Linear(128, 4)`) are fine-tuned.
- **Training (`src/train.py`):** Resizes images to `224x224` with ImageNet normalization. Applies random horizontal flips, ±15° rotations, and brightness/contrast jitter during training. Uses `CrossEntropyLoss`, `AdamW` (`lr=3e-4`, `weight_decay=1e-4`), and `CosineAnnealingLR`.

## Project Structure

```text
brain-mri-tumor-classifier/
├── app.py
├── requirements.txt
├── start_demo.bat
├── LICENSE
├── README.md
├── src/
│   ├── __init__.py
│   ├── model.py
│   ├── prepare_data.py
│   └── train.py
├── static/
│   └── index.html
├── sample_mris/
└── artifacts/
    ├── confusion_matrix.png
    ├── metrics.json
    └── training_curves.png
```

## Setup & Usage

1. **Create and activate a virtual environment**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**

   ```powershell
   pip install -r requirements.txt
   ```

   For CPU-only PyTorch wheels on Windows/Linux:

   ```powershell
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```

3. **Prepare the dataset**

   ```powershell
   python -m src.prepare_data --per-class 200 --seed 42
   ```

4. **Train and evaluate the model (or use pre-trained release weights)**

   ```powershell
   python -m src.train --epochs 8 --batch-size 32 --lr 3e-4
   ```

   This writes the model checkpoint to `artifacts/brain_mri_resnet18.pt` (ignored by Git) along with `metrics.json`, `confusion_matrix.png`, and `training_curves.png`.

   If you downloaded `brain_mri_resnet18.pt` from the GitHub **Releases (`v1.0.0`)** page, place it in `artifacts/brain_mri_resnet18.pt` and skip steps 3 and 4.

5. **Run the web server**

   ```powershell
   uvicorn app:app --host 127.0.0.1 --port 8000
   ```

   Or double-click `start_demo.bat` on Windows, then open `http://127.0.0.1:8000`.

## API Endpoints

- `GET /` — Serves the web interface.
- `GET /api/info` — Returns evaluation metrics from `artifacts/metrics.json` and available held-out samples.
- `POST /api/predict` — Accepts a multipart `file` image upload and returns predicted class, probabilities, preprocessed input image, and Grad-CAM overlay as base64 PNG data URLs.
- `POST /api/predict-sample/{filename}` — Runs inference and Grad-CAM on a file inside `sample_mris/`.

## Disclaimer

Trained on public 2D MRI benchmark slices for research and educational use only. Not intended or validated for clinical or diagnostic use.
