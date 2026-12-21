"""Segment 2 web-app tests. No trained weights needed."""
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import app  # noqa: E402


def client():
    app.config["TESTING"] = True
    return app.test_client()


def test_home_page_loads():
    r = client().get("/")
    assert r.status_code == 200
    assert b"AI Quality Inspection" in r.data
    assert b"spaghetti" in r.data


def test_health_reports_weights_state():
    r = client().get("/health")
    assert r.status_code == 200
    assert r.get_json()["status"] == "ok"
    assert "weights_ready" in r.get_json()


def test_inspect_without_image_is_400():
    r = client().post("/inspect", data={})
    assert r.status_code == 400


def test_inspect_rejects_bad_file_type():
    r = client().post(
        "/inspect",
        data={"image": (io.BytesIO(b"hello"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 400


def test_demo_scoring_pass_and_fail():
    r = client().get("/demo")
    assert r.status_code == 200
    results = r.get_json()["results"]
    assert results["clean_part"] == {
        "detections": [], "quality_score": 100.0, "verdict": "PASS"}
    assert results["minor_stringing"]["verdict"] == "PASS"
    assert results["cracked_part"]["verdict"] == "FAIL"
    assert results["failed_print"]["quality_score"] == 41.8
    assert results["failed_print"]["verdict"] == "FAIL"
