"""Inspect one part image: detections -> quality score -> PASS/FAIL.

Usage:
    python -m src.inspect --weights runs/detect/train/weights/best.pt --image part.jpg

Prints a JSON report and saves the annotated image under outputs/.
"""

import argparse
import json
from pathlib import Path

from src.config import CONFIDENCE_THRESHOLD, OUTPUT_DIR, PASS_THRESHOLD
from src.scoring import quality_score


def inspect_image(weights: str, image: str, conf: float = CONFIDENCE_THRESHOLD,
                  threshold: float = PASS_THRESHOLD, output_dir: str = OUTPUT_DIR) -> dict:
    """Run detection on one image and return the inspection report dict."""
    from ultralytics import YOLO  # imported lazily: heavy dependency

    model = YOLO(weights)
    result = model.predict(image, conf=conf, verbose=False)[0]

    detections = [
        {
            "class": result.names[int(box.cls)],
            "confidence": round(float(box.conf), 3),
            "box_xyxy": [round(float(v), 1) for v in box.xyxy[0]],
        }
        for box in result.boxes
    ]
    score, verdict = quality_score(detections, threshold)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    annotated = out_dir / "annotated.jpg"
    result.save(filename=str(annotated))

    return {
        "image": image,
        "detections": detections,
        "quality_score": score,
        "verdict": verdict,
        "annotated_image": str(annotated),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, help="Path to trained .pt weights")
    parser.add_argument("--image", required=True, help="Path to the part photo")
    parser.add_argument("--conf", type=float, default=CONFIDENCE_THRESHOLD,
                        help="Minimum detection confidence")
    parser.add_argument("--threshold", type=float, default=PASS_THRESHOLD,
                        help="Minimum quality score for PASS")
    args = parser.parse_args()

    report = inspect_image(args.weights, args.image, args.conf, args.threshold)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
