# Architecture

```mermaid
flowchart LR
    A[Photo of printed part] --> B[YOLO detector<br/>src/inspect.py]
    B --> C[Detections<br/>class · confidence · box]
    C --> D[Severity-weighted score<br/>src/scoring.py]
    D --> E[PASS / FAIL verdict<br/>+ annotated image]
    E --> F[SQLite history<br/>src/history.py]
    F --> G[History page · trends<br/>CSV / PDF reports]
    H[Dataset] --> I[Training<br/>src/train.py]
    I --> B
    H --> J[Evaluation<br/>src/evaluate.py]
    J --> K[mAP@0.5 · per-class P/R<br/>threshold tuning]
    K -.->|justifies PASS_THRESHOLD| D
```

## Components

| Component | File | Role |
|---|---|---|
| Configuration | `src/config.py` | Defect classes, severity weights, thresholds — one place to change |
| Scoring | `src/scoring.py` | Detections → 0–100 score → PASS/FAIL (explainable rule) |
| Dataset check | `src/dataset.py` | Verifies splits, counts and class balance before training |
| Training | `src/train.py` | Fine-tunes YOLO on the FDM failure dataset |
| Inspection CLI | `src/inspect.py` | One photo → JSON verdict + annotated image |
| Web app | `app.py` + `templates/` | Upload-and-inspect UI, demo mode before training |
| History & reports | `src/history.py`, `src/reports.py` | SQLite inspection log, trends, CSV/PDF export |
| Evaluation | `src/evaluate.py` | mAP@0.5, per-class precision/recall, confusions, failure cases, PASS-threshold tuning |

Design choice worth defending: the verdict is **not** a black box. The
detector only finds defects; a transparent severity rule turns them into a
score, and Segment 4's threshold sweep justifies where PASS becomes FAIL.
