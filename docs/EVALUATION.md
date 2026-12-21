# Evaluation guide (Segment 4)

The project makes two claims, so it is evaluated in two parts. Keep the
splits honest: **tune on validation, report on test** — never tune the
threshold on the same parts you report results for.

## 1. Detector quality (test split)

Once weights are trained (Segment 1), validate on the held-out test split:

```bash
python -m src.evaluate --weights runs/detect/train/weights/best.pt \
    --data ../dataset/data.yaml --split test
```

This reports mAP@0.5, mAP@0.5:0.95 and per-class precision / recall / AP@0.5
via Ultralytics.

For a failure-case analysis (which images were missed, which classes get
confused), export predictions and ground truth to the JSON format described
in `src/evaluate.py` and run:

```bash
python -m src.evaluate \
    --predictions examples/sample_predictions.json \
    --ground-truth examples/sample_ground_truth.json \
    --scores examples/sample_scores.json \
    --report outputs/evaluation.md
```

> The files in `examples/` are **illustrative sample data** so the pipeline
> can be demoed before training. They are not results — replace them with
> real test-split exports for the report.

How to read the output:

- **Precision** — of the defects flagged, how many were real. Low precision
  means false alarms (good parts rejected).
- **Recall** — of the real defects, how many were found. Low recall means
  defects slip through (bad parts passed). For quality inspection, recall on
  severe classes (spaghetti, cracks) matters most.
- **AP@0.5 / mAP@0.5** — precision averaged over confidence levels, counting
  a detection as correct when its box overlaps the true box with IoU ≥ 0.5.
- **Confusions** — a box in the right place with the wrong class (e.g.
  blobs predicted as over-extrusion). These point at look-alike classes that
  may need more training images.
- **Failure cases** — every false alarm, miss and confusion listed by image,
  ready for the failure-analysis section. Expect stringing to be hardest:
  thin strands are small, low-contrast targets.

## 2. PASS threshold (validation split)

Score a set of validation parts whose true verdict is known, save them as
`[{"score": 91.0, "actual": "PASS"}, ...]`, then:

```bash
python -m src.evaluate --scores validation_scores.json \
    --report outputs/evaluation.md
```

The sweep tries thresholds from 30 to 95 and picks the one with the best F1
for the FAIL class (catching bad parts is the priority), breaking ties by
accuracy and closeness to the current setting. Put the chosen value in
`PASS_THRESHOLD` in `src/config.py` and quote the sweep table in the report
as the justification.

## Likely viva questions

- *Why mAP@0.5 and not just accuracy?* Detection has no fixed number of
  negatives per image, so accuracy is meaningless; precision/recall over
  matched boxes (IoU ≥ 0.5) is the standard measure.
- *Why is FAIL the positive class in threshold tuning?* The costly error is
  passing a defective part, so the threshold is chosen to catch FAILs even
  at the price of rejecting a few borderline good parts.
- *What are the limitations?* Single photo (hidden faces not inspected),
  six dataset classes only (no warping / layer shift yet), and performance
  depends on lighting and camera angle similar to the training data.
