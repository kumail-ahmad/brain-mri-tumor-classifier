from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from src.model import (
    CLASS_DISPLAY_INFO,
    CLASS_NAMES,
    GradCAM,
    build_resnet18,
    get_eval_transform,
    overlay_gradcam,
)

PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
SAMPLES_DIR = PROJECT_ROOT / "sample_mris"
STATIC_DIR = PROJECT_ROOT / "static"

app = FastAPI(title="Brain MRI Tumor Classifier", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
if ARTIFACTS_DIR.exists():
    app.mount("/artifacts", StaticFiles(directory=ARTIFACTS_DIR), name="artifacts")
if SAMPLES_DIR.exists():
    app.mount("/samples", StaticFiles(directory=SAMPLES_DIR), name="samples")

_MODEL = None
_EVAL_TFM = get_eval_transform()
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_model() -> torch.nn.Module:
    global _MODEL
    if _MODEL is not None:
        return _MODEL

    ckpt_path = ARTIFACTS_DIR / "brain_mri_resnet18.pt"
    if not ckpt_path.exists():
        raise HTTPException(
            status_code=503,
            detail="Model checkpoint not found. Run 'python -m src.train' first.",
        )

    model = build_resnet18(num_classes=len(CLASS_NAMES), pretrained=False)
    ckpt = torch.load(ckpt_path, map_location=_DEVICE, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(_DEVICE).eval()
    _MODEL = model
    return _MODEL


def image_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def run_prediction(pil_image: Image.Image) -> dict:
    model = get_model()
    rgb = pil_image.convert("RGB")
    tensor = _EVAL_TFM(rgb).unsqueeze(0).to(_DEVICE)
    tensor.requires_grad_(True)

    gradcam = GradCAM(model, model.layer4[-1])
    try:
        heatmap, probs = gradcam.generate(tensor)
    finally:
        gradcam.close()

    probs_list = probs.cpu().tolist()
    pred_idx = int(probs.argmax().item())
    pred_class = CLASS_NAMES[pred_idx]
    info_entry = CLASS_DISPLAY_INFO[pred_class]
    overlay_img = overlay_gradcam(rgb, heatmap, alpha=0.45)

    return {
        "predicted_class": pred_class,
        "display_label": info_entry["label"],
        "description": info_entry["description"],
        "confidence": round(float(probs_list[pred_idx]), 4),
        "probabilities": [
            {
                "class": cls_name,
                "label": CLASS_DISPLAY_INFO[cls_name]["label"],
                "probability": round(float(p), 4),
            }
            for cls_name, p in sorted(zip(CLASS_NAMES, probs_list), key=lambda x: x[1], reverse=True)
        ],
        "original_image": image_to_data_url(rgb.resize((224, 224))),
        "gradcam_image": image_to_data_url(overlay_img),
    }


@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/info")
def info():
    metrics_path = ARTIFACTS_DIR / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    samples = []
    if SAMPLES_DIR.exists():
        for p in sorted(SAMPLES_DIR.glob("*.jpg")):
            cls_name = p.name.split("_sample_")[0]
            samples.append({
                "filename": p.name,
                "true_class": cls_name,
                "label": CLASS_DISPLAY_INFO.get(cls_name, {}).get("label", cls_name),
                "url": f"/samples/{p.name}",
            })
    return {
        "metrics": metrics,
        "samples": samples,
        "has_confusion_matrix": (ARTIFACTS_DIR / "confusion_matrix.png").exists(),
        "has_training_curves": (ARTIFACTS_DIR / "training_curves.png").exists(),
    }


@app.post("/api/predict")
async def predict_upload(file: UploadFile = File(...)):
    raw = await file.read()
    try:
        img = Image.open(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc
    return run_prediction(img)


@app.post("/api/predict-sample/{filename}")
def predict_sample(filename: str):
    safe_name = Path(filename).name
    sample_path = SAMPLES_DIR / safe_name
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail="Sample not found")
    img = Image.open(sample_path)
    res = run_prediction(img)
    res["true_class"] = safe_name.split("_sample_")[0]
    return res
