"""Segment 2 — Flask web app: upload a part photo, get score + PASS/FAIL.

Run:
    python app.py
    # open http://127.0.0.1:5000

Real inspection needs trained weights. Point WEIGHTS_PATH at them:
    WEIGHTS_PATH=runs/detect/train/weights/best.pt python app.py

Without weights the app still runs and clearly says so; the /demo page
shows the scoring rule on labelled sample detections so the UI and the
PASS/FAIL logic can be demonstrated before training finishes. Demo
detections are never presented as a real inspection result.
"""
import os
import uuid
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from src.config import CLASSES, PASS_THRESHOLD, SEVERITY
from src.history import list_inspections, record_inspection, trend_summary
from src.reports import inspections_to_csv, inspections_to_pdf
from src.scoring import quality_score

BASE = Path(__file__).resolve().parent
UPLOAD_DIR = BASE / "uploads"
OUTPUT_DIR = BASE / "outputs"
ALLOWED = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
WEIGHTS = os.environ.get("WEIGHTS_PATH", "runs/detect/train/weights/best.pt")
DB_PATH = os.environ.get("HISTORY_DB", str(BASE / "outputs" / "inspections.db"))

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB


def weights_ready() -> bool:
    return (BASE / WEIGHTS).exists() if not os.path.isabs(WEIGHTS) else Path(WEIGHTS).exists()


@app.get("/")
def index():
    return render_template(
        "index.html",
        classes=CLASSES,
        severity=SEVERITY,
        threshold=PASS_THRESHOLD,
        weights_ready=weights_ready(),
        weights_path=WEIGHTS,
    )


@app.get("/health")
def health():
    return jsonify(status="ok", weights_ready=weights_ready(), weights_path=WEIGHTS)


@app.post("/inspect")
def inspect():
    if "image" not in request.files or not request.files["image"].filename:
        return jsonify(error="No image uploaded. Choose a photo of the printed part."), 400
    upload = request.files["image"]
    suffix = Path(upload.filename).suffix.lower()
    if suffix not in ALLOWED:
        return jsonify(error=f"Unsupported file type '{suffix}'. Use JPG, PNG, BMP or WebP."), 400
    if not weights_ready():
        return jsonify(
            error="No trained model found yet, so a real inspection cannot run.",
            hint=f"Train first (see README), then restart with WEIGHTS_PATH pointing at best.pt. Looked for: {WEIGHTS}",
            demo_url="/demo",
        ), 503

    UPLOAD_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    name = f"{uuid.uuid4().hex[:8]}_{secure_filename(upload.filename)}"
    saved = UPLOAD_DIR / name
    upload.save(saved)

    from src.inspect import inspect_image

    report = inspect_image(WEIGHTS, str(saved), output_dir=str(OUTPUT_DIR))
    report["annotated_url"] = "/outputs/" + Path(report["annotated_image"]).name
    report["mode"] = "model"
    report["history_id"] = record_inspection(report, db_path=DB_PATH)
    return jsonify(report)


@app.get("/demo")
def demo():
    """Scoring demonstration with clearly labelled sample detections."""
    samples = {
        "clean_part": [],
        "minor_stringing": [{"class": "stringing", "confidence": 0.82}],
        "cracked_part": [
            {"class": "cracks", "confidence": 0.91},
            {"class": "under-extrusion", "confidence": 0.74},
        ],
        "failed_print": [{"class": "spaghetti", "confidence": 0.97}],
    }
    results = {}
    for name, detections in samples.items():
        score, verdict = quality_score(detections)
        results[name] = {"detections": detections, "quality_score": score, "verdict": verdict}
    return jsonify(mode="demo_sample_detections", threshold=PASS_THRESHOLD, results=results)


def _filtered_rows():
    return list_inspections(
        db_path=DB_PATH,
        verdict=request.args.get("verdict") or None,
        defect_class=request.args.get("defect_class") or None,
        date_from=request.args.get("date_from") or None,
        date_to=request.args.get("date_to") or None,
    )


@app.get("/history")
def history():
    return render_template(
        "history.html",
        rows=_filtered_rows(),
        summary=trend_summary(db_path=DB_PATH),
        verdict=request.args.get("verdict") or "",
        defect_class=request.args.get("defect_class") or "",
    )


@app.get("/history.json")
def history_json():
    return jsonify(inspections=_filtered_rows(),
                   summary=trend_summary(db_path=DB_PATH))


@app.get("/history/export.csv")
def history_csv():
    return Response(
        inspections_to_csv(_filtered_rows()),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=inspections.csv"},
    )


@app.get("/history/export.pdf")
def history_pdf():
    return Response(
        inspections_to_pdf(_filtered_rows(), trend_summary(db_path=DB_PATH)),
        mimetype="application/pdf",
        headers={"Content-Disposition": "attachment; filename=inspection-report.pdf"},
    )


@app.get("/outputs/<path:filename>")
def outputs(filename):
    return send_from_directory(OUTPUT_DIR, filename)


if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "127.0.0.1"),
            port=int(os.environ.get("PORT", "5000")), debug=False)
