"""Segment 4 — evaluation of the defect detector and the PASS threshold.

Two things get evaluated, because the project makes two claims:

1. The detector finds the right defects in the right places.
   -> per-class precision, recall, F1 and AP@0.5, plus mAP@0.5 overall,
      computed by matching predicted boxes to ground-truth boxes (IoU >= 0.5).

2. The severity-weighted score separates good parts from bad parts.
   -> a threshold sweep over labelled (score, actual verdict) pairs that
      reports accuracy / F1 at each candidate PASS threshold and picks the
      best, so the value in ``src/config.py`` is justified, not guessed.

The metric code is pure Python (no model, no GPU) so it is unit-testable and
runs anywhere. Inputs are simple JSON files, which makes the evaluation
reproducible for a report or viva:

Predictions / ground truth format (list of images)::

    [
      {"image": "part01.jpg",
       "detections": [{"class": "stringing", "confidence": 0.82,
                       "box": [x1, y1, x2, y2]}]},   # confidence optional for GT
      ...
    ]

Threshold-tuning format::

    [{"score": 91.0, "actual": "PASS"}, {"score": 43.0, "actual": "FAIL"}, ...]

Usage::

    python -m src.evaluate \
        --predictions examples/sample_predictions.json \
        --ground-truth examples/sample_ground_truth.json \
        --scores examples/sample_scores.json \
        --report outputs/evaluation.md

With trained weights you can instead let Ultralytics validate on the held-out
test split::

    python -m src.evaluate --weights runs/detect/train/weights/best.pt \
        --data ../dataset/data.yaml --split test
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.config import CLASSES, PASS_THRESHOLD


# --------------------------------------------------------------------------
# Box matching
# --------------------------------------------------------------------------

def iou(box_a, box_b) -> float:
    """Intersection-over-union of two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
    bx1, by1, bx2, by2 = (float(v) for v in box_b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _index_by_image(records):
    return {r["image"]: list(r.get("detections", [])) for r in records}


def match_image(predictions, ground_truth, iou_threshold: float = 0.5):
    """Greedily match predictions (highest confidence first) to ground truth.

    Returns (matches, unmatched_predictions, unmatched_ground_truth) where a
    match is (prediction, ground_truth, iou). A prediction can only match a
    ground-truth box of the same class; overlaps with a different class are
    reported separately by :func:`evaluate_detections` as confusions.
    """
    preds = sorted(predictions, key=lambda d: -float(d.get("confidence", 1.0)))
    remaining = list(ground_truth)
    matches, unmatched_preds = [], []
    for pred in preds:
        best, best_iou = None, iou_threshold
        for gt in remaining:
            if gt["class"] != pred["class"]:
                continue
            overlap = iou(pred["box"], gt["box"])
            if overlap >= best_iou:
                best, best_iou = gt, overlap
        if best is None:
            unmatched_preds.append(pred)
        else:
            remaining.remove(best)
            matches.append((pred, best, best_iou))
    return matches, unmatched_preds, remaining


# --------------------------------------------------------------------------
# Detector metrics
# --------------------------------------------------------------------------

def _average_precision(ranked_is_tp, total_ground_truth: int) -> float:
    """AP with all-point interpolation from TP flags ranked by confidence."""
    if total_ground_truth == 0:
        return 0.0
    tp = fp = 0
    precisions, recalls = [], []
    for is_tp in ranked_is_tp:
        if is_tp:
            tp += 1
        else:
            fp += 1
        precisions.append(tp / (tp + fp))
        recalls.append(tp / total_ground_truth)
    # Precision envelope: precision at each recall = max precision at >= recall.
    ap, prev_recall = 0.0, 0.0
    for i, recall in enumerate(recalls):
        envelope = max(precisions[i:])
        ap += envelope * (recall - prev_recall)
        prev_recall = recall
    return round(ap, 4)


def evaluate_detections(predictions, ground_truth, iou_threshold: float = 0.5,
                        classes=None) -> dict:
    """Per-class precision/recall/F1/AP@0.5 and mAP@0.5.

    ``predictions`` and ``ground_truth`` use the JSON format in the module
    docstring. Classes with no ground truth and no predictions are reported
    with zero counts and excluded from mAP.
    """
    classes = list(classes or CLASSES)
    pred_by_image = _index_by_image(predictions)
    gt_by_image = _index_by_image(ground_truth)
    images = sorted(set(pred_by_image) | set(gt_by_image))

    # Ranked (confidence, is_tp) per class for AP; counts for P/R/F1.
    ranked = defaultdict(list)
    counts = {c: {"tp": 0, "fp": 0, "fn": 0} for c in classes}
    confusions = defaultdict(int)   # (predicted, actual) -> count
    failures = []                   # human-readable failure cases

    for image in images:
        preds = pred_by_image.get(image, [])
        gts = gt_by_image.get(image, [])
        matches, unmatched_preds, unmatched_gts = match_image(
            preds, gts, iou_threshold)
        for pred, _gt, _overlap in matches:
            counts.setdefault(pred["class"], {"tp": 0, "fp": 0, "fn": 0})
            counts[pred["class"]]["tp"] += 1
            ranked[pred["class"]].append((float(pred.get("confidence", 1.0)), True))
        for pred in unmatched_preds:
            counts.setdefault(pred["class"], {"tp": 0, "fp": 0, "fn": 0})
            counts[pred["class"]]["fp"] += 1
            ranked[pred["class"]].append((float(pred.get("confidence", 1.0)), False))
            # Did it overlap a defect of a different class? That is a
            # classification confusion, not a pure false alarm.
            confused_with = next(
                (gt["class"] for gt in unmatched_gts
                 if iou(pred["box"], gt["box"]) >= iou_threshold), None)
            if confused_with:
                confusions[(pred["class"], confused_with)] += 1
                failures.append(
                    f"{image}: predicted {pred['class']} where the defect "
                    f"was {confused_with} (confusion)")
            else:
                failures.append(
                    f"{image}: false alarm — {pred['class']} predicted, "
                    f"no matching defect")
        for gt in unmatched_gts:
            counts.setdefault(gt["class"], {"tp": 0, "fp": 0, "fn": 0})
            counts[gt["class"]]["fn"] += 1
            failures.append(f"{image}: missed {gt['class']} defect")

    per_class = {}
    for cls in sorted(counts):
        c = counts[cls]
        precision = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
        recall = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        flags = [is_tp for _conf, is_tp in
                 sorted(ranked.get(cls, []), key=lambda t: -t[0])]
        per_class[cls] = {
            **c,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "ap50": _average_precision(flags, c["tp"] + c["fn"]),
        }

    scored = [v["ap50"] for v in per_class.values() if v["tp"] + v["fn"] > 0]
    return {
        "iou_threshold": iou_threshold,
        "images": len(images),
        "per_class": per_class,
        "map50": round(sum(scored) / len(scored), 4) if scored else 0.0,
        "confusions": {f"{p} -> {a}": n for (p, a), n in sorted(confusions.items())},
        "failure_cases": failures,
    }


# --------------------------------------------------------------------------
# PASS-threshold tuning
# --------------------------------------------------------------------------

def tune_threshold(labelled_scores, candidates=None) -> dict:
    """Pick the PASS threshold that best separates labelled parts.

    ``labelled_scores``: [{"score": float, "actual": "PASS"|"FAIL"}, ...]
    from the validation set (never the test set). FAIL is the positive class:
    catching a bad part matters more than passing a good one, so candidates
    are ranked by F1 for FAIL, then accuracy.
    """
    if not labelled_scores:
        raise ValueError("no labelled scores to tune on")
    candidates = candidates if candidates is not None else range(30, 96, 5)
    sweep = []
    for threshold in candidates:
        tp = fp = tn = fn = 0
        for row in labelled_scores:
            predicted = "PASS" if float(row["score"]) >= threshold else "FAIL"
            actual = str(row["actual"]).upper()
            if predicted == "FAIL" and actual == "FAIL":
                tp += 1
            elif predicted == "FAIL":
                fp += 1
            elif actual == "FAIL":
                fn += 1
            else:
                tn += 1
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        sweep.append({
            "threshold": float(threshold),
            "accuracy": round((tp + tn) / len(labelled_scores), 4),
            "fail_precision": round(precision, 4),
            "fail_recall": round(recall, 4),
            "fail_f1": round(f1, 4),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        })
    best = max(sweep, key=lambda r: (r["fail_f1"], r["accuracy"],
                                     -abs(r["threshold"] - PASS_THRESHOLD)))
    return {"best_threshold": best["threshold"], "best": best, "sweep": sweep,
            "parts": len(labelled_scores), "current_threshold": PASS_THRESHOLD}


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def render_report(results: dict) -> str:
    """Markdown evaluation report, ready to paste into the project report."""
    lines = ["# Evaluation results", ""]
    det = results.get("detections")
    if det:
        lines += [f"Held-out images evaluated: **{det['images']}** · "
                  f"IoU threshold: {det['iou_threshold']} · "
                  f"**mAP@0.5: {det['map50']:.3f}**", "",
                  "| Class | TP | FP | FN | Precision | Recall | F1 | AP@0.5 |",
                  "|---|---|---|---|---|---|---|---|"]
        for cls, m in det["per_class"].items():
            lines.append(
                f"| {cls} | {m['tp']} | {m['fp']} | {m['fn']} | "
                f"{m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
                f"{m['ap50']:.3f} |")
        lines.append("")
        if det["confusions"]:
            lines += ["## Class confusions", ""]
            lines += [f"- predicted {pair}: {n}"
                      for pair, n in det["confusions"].items()]
            lines.append("")
        if det["failure_cases"]:
            lines += ["## Failure cases", ""]
            lines += [f"- {case}" for case in det["failure_cases"]]
            lines.append("")
    tune = results.get("threshold_tuning")
    if tune:
        best = tune["best"]
        lines += ["## PASS threshold tuning", "",
                  f"Tuned on {tune['parts']} labelled validation parts. "
                  f"Best threshold: **{tune['best_threshold']:.0f}** "
                  f"(current setting: {tune['current_threshold']:.0f}) — "
                  f"accuracy {best['accuracy']:.1%}, FAIL recall "
                  f"{best['fail_recall']:.1%}, FAIL F1 {best['fail_f1']:.3f}.",
                  "",
                  "| Threshold | Accuracy | FAIL precision | FAIL recall | FAIL F1 |",
                  "|---|---|---|---|---|"]
        for row in tune["sweep"]:
            lines.append(
                f"| {row['threshold']:.0f} | {row['accuracy']:.1%} | "
                f"{row['fail_precision']:.3f} | {row['fail_recall']:.3f} | "
                f"{row['fail_f1']:.3f} |")
        lines.append("")
    return "\n".join(lines)


def evaluate_with_ultralytics(weights: str, data: str, split: str = "test") -> dict:
    """Validate trained weights on a dataset split via Ultralytics.

    Lazy import: the rest of this module works without the model stack.
    """
    from ultralytics import YOLO  # noqa: PLC0415 - optional heavy dependency

    metrics = YOLO(weights).val(data=data, split=split, verbose=False)
    names = metrics.names
    per_class = {}
    for i, cls in names.items():
        per_class[cls] = {
            "precision": round(float(metrics.box.p[i]), 4),
            "recall": round(float(metrics.box.r[i]), 4),
            "ap50": round(float(metrics.box.ap50[i]), 4),
        }
    return {"split": split, "map50": round(float(metrics.box.map50), 4),
            "map50_95": round(float(metrics.box.map), 4),
            "per_class": per_class}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--predictions", help="predictions JSON file")
    parser.add_argument("--ground-truth", help="ground-truth JSON file")
    parser.add_argument("--scores", help="labelled scores JSON for threshold tuning")
    parser.add_argument("--weights", help="trained .pt weights (Ultralytics mode)")
    parser.add_argument("--data", help="dataset data.yaml (Ultralytics mode)")
    parser.add_argument("--split", default="test", help="dataset split (default: test)")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--output", default="outputs/evaluation.json")
    parser.add_argument("--report", help="also write a Markdown report here")
    args = parser.parse_args(argv)

    results: dict = {}
    if args.weights and args.data:
        results["ultralytics"] = evaluate_with_ultralytics(
            args.weights, args.data, args.split)
    if args.predictions and args.ground_truth:
        predictions = json.loads(Path(args.predictions).read_text())
        ground_truth = json.loads(Path(args.ground_truth).read_text())
        results["detections"] = evaluate_detections(
            predictions, ground_truth, iou_threshold=args.iou)
    if args.scores:
        results["threshold_tuning"] = tune_threshold(
            json.loads(Path(args.scores).read_text()))
    if not results:
        parser.error("give --predictions/--ground-truth, --scores, "
                     "or --weights/--data")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    print(f"\nWrote {output}")
    if args.report:
        report = Path(args.report)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(render_report(results))
        print(f"Wrote {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
