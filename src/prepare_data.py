from __future__ import annotations

import argparse
import io
import json
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import requests
from PIL import Image
from sklearn.model_selection import train_test_split

from src.model import CLASS_NAMES

PARQUET_URL = "https://huggingface.co/api/datasets/Hemg/Brain-Tumor-MRI-Dataset/parquet/default/train/0.parquet"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_PARQUET = DATA_DIR / "raw" / "brain_mri_train.parquet"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLES_DIR = PROJECT_ROOT / "sample_mris"


def download_parquet(dest: Path = RAW_PARQUET) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 10_000_000:
        print(f"[data] Using cached parquet: {dest}")
        return dest

    print(f"[data] Downloading dataset parquet from HuggingFace -> {dest}")
    with requests.get(PARQUET_URL, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    print(f"[data] Download complete ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
    return dest


def prepare_dataset(per_class_limit: int = 200, seed: int = 42) -> dict:
    parquet_path = download_parquet()
    table = pq.read_table(parquet_path)

    by_class: dict[int, list[bytes]] = defaultdict(list)
    images_col = table["image"]
    labels_col = table["label"]

    for img_struct, label_scalar in zip(images_col, labels_col):
        label_id = int(label_scalar.as_py())
        if len(by_class[label_id]) >= per_class_limit:
            if all(len(by_class[c]) >= per_class_limit for c in range(len(CLASS_NAMES))):
                break
            continue
        img_obj = img_struct.as_py()
        img_bytes = img_obj["bytes"] if isinstance(img_obj, dict) else img_obj
        if img_bytes:
            by_class[label_id].append(img_bytes)

    all_records: list[tuple[bytes, str]] = []
    for label_id, items in sorted(by_class.items()):
        cls_name = CLASS_NAMES[label_id]
        for raw_bytes in items:
            all_records.append((raw_bytes, cls_name))

    labels = [lbl for _, lbl in all_records]
    train_recs, temp_recs = train_test_split(
        all_records, test_size=0.30, stratify=labels, random_state=seed
    )
    temp_labels = [lbl for _, lbl in temp_recs]
    val_recs, test_recs = train_test_split(
        temp_recs, test_size=0.50, stratify=temp_labels, random_state=seed
    )

    splits = {"train": train_recs, "val": val_recs, "test": test_recs}
    counts: dict[str, dict[str, int]] = {}

    for split_name, records in splits.items():
        counts[split_name] = {c: 0 for c in CLASS_NAMES}
        for idx, (raw_bytes, cls_name) in enumerate(records):
            out_dir = PROCESSED_DIR / split_name / cls_name
            out_dir.mkdir(parents=True, exist_ok=True)
            img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            img.save(out_dir / f"{cls_name}_{idx:04d}.jpg", format="JPEG", quality=92)
            counts[split_name][cls_name] += 1

    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    saved_per_cls = {c: 0 for c in CLASS_NAMES}
    for raw_bytes, cls_name in test_recs:
        if saved_per_cls[cls_name] >= 2:
            continue
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        n = saved_per_cls[cls_name] + 1
        img.save(SAMPLES_DIR / f"{cls_name}_sample_{n}.jpg", format="JPEG", quality=95)
        saved_per_cls[cls_name] += 1

    summary = {
        "source": "HuggingFace: Hemg/Brain-Tumor-MRI-Dataset",
        "per_class_limit": per_class_limit,
        "total_selected": len(all_records),
        "splits": counts,
    }
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with open(PROCESSED_DIR / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("[data] Prepared dataset:", json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare_dataset(per_class_limit=args.per_class, seed=args.seed)
