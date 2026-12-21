"""Segment 3 tests: history storage, filters, trends, CSV/PDF export, routes."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.history import list_inspections, record_inspection, trend_summary
from src.reports import inspections_to_csv, inspections_to_pdf

SAMPLES = [
    {"image": "clean.jpg", "detections": [], "quality_score": 100.0,
     "verdict": "PASS", "annotated_image": "outputs/annotated.jpg"},
    {"image": "stringy.jpg",
     "detections": [{"class": "stringing", "confidence": 0.82}],
     "quality_score": 91.8, "verdict": "PASS"},
    {"image": "cracked.jpg",
     "detections": [{"class": "cracks", "confidence": 0.91},
                    {"class": "stringing", "confidence": 0.5}],
     "quality_score": 46.0, "verdict": "FAIL"},
]


def _db_with_samples():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    os.unlink(path)
    for i, sample in enumerate(SAMPLES):
        record_inspection(sample, db_path=path,
                          created_at=f"2026-12-{10 + i}T10:00:00+00:00")
    return path


def test_record_and_list_newest_first():
    rows = list_inspections(db_path=_db_with_samples())
    assert [r["image"] for r in rows] == ["cracked.jpg", "stringy.jpg", "clean.jpg"]
    assert rows[0]["detections"][0]["class"] == "cracks"


def test_filters():
    db = _db_with_samples()
    assert len(list_inspections(db_path=db, verdict="FAIL")) == 1
    assert len(list_inspections(db_path=db, defect_class="stringing")) == 2
    assert len(list_inspections(db_path=db, date_from="2026-12-11")) == 2
    assert len(list_inspections(db_path=db, date_to="2026-12-10")) == 1


def test_trend_summary():
    summary = trend_summary(db_path=_db_with_samples())
    assert summary["total_inspections"] == 3
    assert summary["passed"] == 2 and summary["failed"] == 1
    assert summary["pass_rate_percent"] == 66.7
    assert summary["defect_frequency"] == {"stringing": 2, "cracks": 1}
    assert [p["quality_score"] for p in summary["score_series"]] == [100.0, 91.8, 46.0]


def test_empty_history():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    os.unlink(path)
    summary = trend_summary(db_path=path)
    assert summary["total_inspections"] == 0
    assert summary["pass_rate_percent"] is None


def test_csv_export():
    text = inspections_to_csv(list_inspections(db_path=_db_with_samples()))
    lines = text.strip().splitlines()
    assert lines[0].startswith("id,created_at,image,quality_score,verdict")
    assert len(lines) == 4
    assert "cracked.jpg" in lines[1] and "FAIL" in lines[1]


def test_pdf_export_is_valid_pdf():
    db = _db_with_samples()
    pdf = inspections_to_pdf(list_inspections(db_path=db), trend_summary(db_path=db))
    assert pdf.startswith(b"%PDF-1.4")
    assert b"%%EOF" in pdf
    assert b"AI Quality Inspection Report" in pdf


def test_history_routes():
    import app as web

    db = _db_with_samples()
    web.DB_PATH = db
    client = web.app.test_client()
    assert client.get("/history").status_code == 200
    data = client.get("/history.json").get_json()
    assert data["summary"]["total_inspections"] == 3
    assert client.get("/history.json?verdict=FAIL").get_json()["inspections"][0][
        "image"] == "cracked.jpg"
    csv_res = client.get("/history/export.csv")
    assert csv_res.status_code == 200 and b"cracked.jpg" in csv_res.data
    pdf_res = client.get("/history/export.pdf")
    assert pdf_res.status_code == 200 and pdf_res.data.startswith(b"%PDF")
