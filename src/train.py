"""Fine-tune a YOLO detector on the FDM defect dataset.

Examples:
    # Smoke test (proves the pipeline end to end)
    python -m src.train --data ../dataset/data.yaml --epochs 5

    # Full run (GPU or Colab recommended)
    python -m src.train --data ../dataset/data.yaml --epochs 100 --model yolov8s.pt
"""

import argparse

from src.config import BASE_MODEL


def train(data: str, model_name: str, epochs: int, imgsz: int, batch: int) -> str:
    """Train and return the path to the best weights."""
    from ultralytics import YOLO  # imported lazily: heavy dependency

    model = YOLO(model_name)
    results = model.train(
        data=data,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=20,   # early stopping
        seed=42,       # reproducible runs
    )
    best = str(results.save_dir / "weights" / "best.pt")
    print(f"Best weights: {best}")
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Path to dataset data.yaml")
    parser.add_argument("--model", default=BASE_MODEL,
                        help="Pretrained weights to fine-tune, e.g. yolov8n.pt / yolov8s.pt / yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    train(args.data, args.model, args.epochs, args.imgsz, args.batch)


if __name__ == "__main__":
    main()
