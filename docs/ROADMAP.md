# Project roadmap — built in segments

Each segment is independently demoable, so there is always something working
to show at a review. Segments are pushed to GitHub as they are completed.

## Segment 1 — Foundation ✅

- Repository structure, README, requirements, `.gitignore`
- `src/config.py` — defect classes, severity weights, thresholds in one place
- `src/scoring.py` — severity-weighted 0–100 quality score, PASS/FAIL verdict
- `src/dataset.py` — verify a downloaded YOLO dataset (splits, counts, class balance)
- `src/train.py` — fine-tune YOLO on the defect dataset
- `src/inspect.py` — inspect one part photo from the command line (JSON + annotated image)
- `tests/test_scoring.py` — unit tests for the scoring rule

**Demo:** run the tests; run a 5-epoch smoke train; inspect a sample image.

## Segment 2 — Web app ✅

- Flask app: upload a part photo, run inspection, show annotated image,
  detections table, quality score gauge, PASS/FAIL badge
- Sample images bundled for a no-setup demo
- Basic input validation (file type, size) and error pages

**Demo:** 30-second live flow — upload photo → verdict on screen.

## Segment 3 — Reporting ✅

- Inspection history stored in SQLite (image, detections, score, verdict, time)
- History page with filters (PASS/FAIL, date, defect class)
- Exportable PDF/CSV inspection reports
- Quality trend chart (scores over time, defect frequency)

**Demo:** inspect several parts, open history, export a report.

## Segment 4 — Evaluation & documentation ✅

- Held-out test-set evaluation: precision, recall, mAP@0.5 per class
- Confusion matrix and failure-case analysis (especially stringing)
- PASS threshold tuning on the validation set, with justification
- Final README polish, architecture diagram, project report support material

**Demo:** evaluation results + full end-to-end walkthrough.

## Possible extensions (future scope)

- Extra classes from self-collected data: warping, layer shift
- Live camera / in-process monitoring during printing
- Multi-view inspection (several photos per part, worst score wins)
- Deployment on edge hardware next to the printer
