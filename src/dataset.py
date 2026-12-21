"""Verify a downloaded YOLO-format dataset before training.

Checks that data.yaml parses, that train/valid/test splits exist, counts
images and labels per split, and reports the class distribution so class
imbalance (a known issue in the public FDM dataset — blobs dominate,
stringing is rare) is visible before it silently hurts training.

Usage:
    python -m src.dataset --data ../dataset/data.yaml
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "valid", "test")


def _resolve(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base / path).resolve()


def _split_dirs(data_yaml: Path, spec: dict, split: str):
    """Return (images_dir, labels_dir) for a split, or (None, None)."""
    value = spec.get(split) or spec.get("val" if split == "valid" else split)
    if not value:
        return None, None
    images_dir = _resolve(data_yaml.parent, value)
    # YOLO layout: .../images next to .../labels, or split/images + split/labels
    if images_dir.name == "images":
        labels_dir = images_dir.parent / "labels"
    else:
        labels_dir = images_dir.parent / "labels"
        if not labels_dir.is_dir():
            labels_dir = images_dir / "labels"
            images_dir = images_dir / "images"
    return images_dir, labels_dir


def check_dataset(data_yaml_path: str) -> dict:
    """Inspect a YOLO dataset and return a summary dict."""
    data_yaml = Path(data_yaml_path).resolve()
    if not data_yaml.is_file():
        raise FileNotFoundError(f"data.yaml not found: {data_yaml}")

    spec = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    names = spec.get("names") or []
    if isinstance(names, dict):  # {0: blobs, 1: cracks, ...}
        names = [names[k] for k in sorted(names, key=lambda k: int(k))]

    report = {"data_yaml": str(data_yaml), "classes": names, "splits": {}, "warnings": []}
    if not names:
        report["warnings"].append("data.yaml has no class names")

    for split in SPLITS:
        images_dir, labels_dir = _split_dirs(data_yaml, spec, split)
        if images_dir is None:
            report["warnings"].append(f"split '{split}' not defined in data.yaml")
            continue
        images = [p for p in images_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS] \
            if images_dir.is_dir() else []
        labels = list(labels_dir.rglob("*.txt")) if labels_dir and labels_dir.is_dir() else []

        class_counts = Counter()
        boxes = 0
        for label_file in labels:
            for line in label_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if not parts:
                    continue
                boxes += 1
                try:
                    idx = int(parts[0])
                    class_counts[names[idx] if idx < len(names) else f"class_{idx}"] += 1
                except ValueError:
                    report["warnings"].append(f"unparseable label line in {label_file.name}")

        report["splits"][split] = {
            "images": len(images),
            "label_files": len(labels),
            "boxes": boxes,
            "class_counts": dict(class_counts.most_common()),
        }
        if images and len(labels) < len(images):
            report["warnings"].append(
                f"{split}: {len(images) - len(labels)} images have no label file "
                "(fine if they are defect-free, a problem otherwise)"
            )
        if class_counts:
            rarest = min(class_counts.values())
            commonest = max(class_counts.values())
            if commonest >= 5 * max(rarest, 1):
                report["warnings"].append(
                    f"{split}: strong class imbalance "
                    f"(commonest {commonest} vs rarest {rarest}) — consider "
                    "augmentation or class-weighted sampling"
                )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Path to dataset data.yaml")
    args = parser.parse_args()
    print(json.dumps(check_dataset(args.data), indent=2))


if __name__ == "__main__":
    main()
