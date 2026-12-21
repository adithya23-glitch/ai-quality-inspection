# AI Quality Inspection for 3D-Printed Parts

Automated visual quality inspection for FDM 3D-printed parts. A YOLO object-detection
model finds surface defects in a photo of a printed part, each detection is converted
into a severity-weighted quality score (0–100), and the part gets a **PASS / FAIL**
verdict with an annotated image and a JSON report.

Built as a software-dominant major project: Python · YOLO (Ultralytics) · OpenCV · Flask.
No specialised hardware — a phone camera photo of the part is enough.

## Why

Manual inspection of printed parts is subjective, slow, usually done after the print
finishes (so failed prints waste hours of material), and rarely recorded. This system
makes inspection automatic, consistent, and documented: every part gets a score, a
verdict, and visual evidence of what was found.

## Defect classes

The detector is trained on the six FDM defect classes available in the public dataset
(see [Dataset](#dataset)):

| Class | What it looks like | Severity weight |
|---|---|---|
| spaghetti | Print detached; filament tangled in air | 60 |
| cracks | Splits between layers | 35 |
| under-extrusion | Gaps / missing material in walls | 30 |
| over-extrusion | Excess material, bulging walls | 20 |
| blobs | Lumps of filament on the surface | 15 |
| stringing | Thin strands between features | 10 |

> Note: warping and layer shift are not in the public dataset. They can be added later
> as extra classes from self-collected images — the class list lives in `src/config.py`,
> so adding classes does not change the rest of the code.

## Scoring rule

Start at 100. For every detection, deduct `severity × confidence`. Floor at 0.
**PASS** if the final score is at least 70 (configurable in `src/config.py`).
The threshold is tuned on the validation set and reported with the results.

## Architecture

```
photo of part ──► YOLO detector ──► detections (class, confidence, box)
                                        │
                                        ▼
                              severity-weighted score ──► PASS / FAIL
                                        │
                                        ▼
                        annotated image + JSON report
```

## Project segments

| Segment | Deliverable | Status |
|---|---|---|
| 1. Foundation | Repo structure, config, dataset checker, training script, inspection CLI, scoring tests | ✅ Done |
| 2. Web app | Flask upload-and-inspect UI with annotated result view | ✅ Done |
| 3. Reporting | Inspection history, PDF/CSV reports, quality trend charts | ✅ Done |
| 4. Evaluation | Precision/recall/mAP per class, threshold tuning, final documentation | ✅ Done |

See [docs/ROADMAP.md](docs/ROADMAP.md) for the detailed plan.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Dataset

[FDM 3D Printing Failure Detection](https://universe.roboflow.com/wangdada/3d-printing-failure-detection-wwufu)
on Roboflow Universe (CC BY 4.0) — 5,793 labelled images with YOLO bounding boxes.
Download it in **YOLOv8 format** and place it next to this project, e.g. `../dataset/`
containing `data.yaml`, `train/`, `valid/`, `test/`.

Verify the download before training:

```bash
python -m src.dataset --data ../dataset/data.yaml
```

This reports image/label counts per split and the class distribution, and warns about
missing labels or class imbalance.

## Train

```bash
# 5-epoch smoke test — proves the pipeline end to end
python -m src.train --data ../dataset/data.yaml --epochs 5

# Full run (GPU or Colab recommended)
python -m src.train --data ../dataset/data.yaml --epochs 100
```

Best weights land in `runs/detect/train/weights/best.pt`.

## Inspect a part

```bash
python -m src.inspect --weights runs/detect/train/weights/best.pt --image path/to/part.jpg
```

Prints detections, quality score, and verdict as JSON, and saves the annotated image
to `outputs/annotated.jpg`.

## Web app (Segment 2)

```bash
python app.py            # http://127.0.0.1:5000
```

Upload a part photo to get the annotated image, quality score and PASS/FAIL
verdict. Real inspection needs trained weights at
`runs/detect/train/weights/best.pt` (or set `WEIGHTS_PATH`). Before training,
the app runs in a clearly labelled demo mode: `/demo` shows the scoring rule
on sample detections, and uploads return an explanation instead of a fake result.

## Reporting (Segment 3)

Every real inspection is saved to a local SQLite history
(`outputs/inspections.db`, override with `HISTORY_DB`). Open
[http://127.0.0.1:5000/history](http://127.0.0.1:5000/history) for:

- inspection history with PASS/FAIL and defect-class filters,
- quality trends: pass rate, mean score, defect frequency, score-over-time chart,
- one-click **CSV** and **PDF** report downloads (`/history/export.csv`,
  `/history/export.pdf`), plus JSON at `/history.json`.

Demo sample detections are never written to the history — only real
model inspections are recorded.

## Evaluation (Segment 4)

Per-class precision/recall/F1/AP@0.5, mAP@0.5, class confusions, failure
cases, and PASS-threshold tuning — pure Python, no GPU needed:

```bash
python -m src.evaluate \
    --predictions examples/sample_predictions.json \
    --ground-truth examples/sample_ground_truth.json \
    --scores examples/sample_scores.json \
    --report outputs/evaluation.md
```

With trained weights, validate on the held-out test split instead:
`python -m src.evaluate --weights runs/detect/train/weights/best.pt --data ../dataset/data.yaml --split test`

See [docs/EVALUATION.md](docs/EVALUATION.md) for how to read the metrics and
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the system diagram. The
`examples/` files are illustrative sample data for demoing the pipeline
before training, not results.

## Tests

```bash
python -m pytest tests/ -q
```

## References

- Dataset: Wangdada, *FDM 3D Printing Failure Detection*, Roboflow Universe, CC BY 4.0.
- Benchmarking study using this dataset: https://link.springer.com/article/10.1038/s41598-026-73375-0
- Ultralytics YOLO: https://docs.ultralytics.com
