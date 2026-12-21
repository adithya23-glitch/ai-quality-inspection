"""Tests for the severity-weighted quality score.

Run with: python -m pytest tests/ -q
"""

from src.scoring import quality_score


def test_clean_part_scores_100_and_passes():
    score, verdict = quality_score([])
    assert score == 100.0
    assert verdict == "PASS"


def test_single_minor_defect_still_passes():
    # stringing severity 10 x confidence 0.9 = 9 points deducted
    score, verdict = quality_score([{"class": "stringing", "confidence": 0.9}])
    assert score == 91.0
    assert verdict == "PASS"


def test_spaghetti_fails_the_part():
    # spaghetti severity 60 x confidence 0.95 = 57 deducted -> 43 < 70
    score, verdict = quality_score([{"class": "spaghetti", "confidence": 0.95}])
    assert score == 43.0
    assert verdict == "FAIL"


def test_deductions_accumulate():
    detections = [
        {"class": "cracks", "confidence": 1.0},          # -35
        {"class": "under-extrusion", "confidence": 0.5},  # -15
    ]
    score, verdict = quality_score(detections)
    assert score == 50.0
    assert verdict == "FAIL"


def test_score_floors_at_zero():
    detections = [{"class": "spaghetti", "confidence": 1.0}] * 3
    score, verdict = quality_score(detections)
    assert score == 0.0
    assert verdict == "FAIL"


def test_threshold_is_configurable():
    detections = [{"class": "cracks", "confidence": 1.0}]  # score 65
    assert quality_score(detections, threshold=70)[1] == "FAIL"
    assert quality_score(detections, threshold=60)[1] == "PASS"


def test_class_name_variants_are_tolerated():
    # Dataset exports vary: underscores, spaces, capitalisation.
    for name in ("under_extrusion", "Under-Extrusion", "under extrusion"):
        score, _ = quality_score([{"class": name, "confidence": 1.0}])
        assert score == 70.0, name


def test_unknown_class_uses_default_severity():
    score, _ = quality_score([{"class": "mystery-defect", "confidence": 1.0}])
    assert score == 80.0  # 100 - default severity 20
