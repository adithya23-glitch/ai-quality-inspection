"""Tests for Segment 4 evaluation metrics and threshold tuning."""

import pytest

from src.evaluate import evaluate_detections, iou, render_report, tune_threshold


def test_iou_identical_and_disjoint():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)


def test_perfect_detection_scores_one():
    gt = [{"image": "a.jpg", "detections": [
        {"class": "stringing", "box": [0, 0, 50, 50]}]}]
    pred = [{"image": "a.jpg", "detections": [
        {"class": "stringing", "confidence": 0.9, "box": [0, 0, 50, 50]}]}]
    result = evaluate_detections(pred, gt)
    m = result["per_class"]["stringing"]
    assert (m["tp"], m["fp"], m["fn"]) == (1, 0, 0)
    assert m["precision"] == m["recall"] == m["ap50"] == 1.0
    assert result["map50"] == 1.0
    assert result["failure_cases"] == []


def test_false_alarm_and_miss_are_counted():
    gt = [{"image": "a.jpg", "detections": [
        {"class": "cracks", "box": [0, 0, 50, 50]}]}]
    pred = [{"image": "a.jpg", "detections": [
        {"class": "blobs", "confidence": 0.8, "box": [100, 100, 130, 130]}]}]
    result = evaluate_detections(pred, gt)
    assert result["per_class"]["blobs"]["fp"] == 1
    assert result["per_class"]["cracks"]["fn"] == 1
    assert result["map50"] == 0.0
    assert any("false alarm" in f for f in result["failure_cases"])
    assert any("missed cracks" in f for f in result["failure_cases"])


def test_wrong_class_overlap_is_a_confusion():
    gt = [{"image": "a.jpg", "detections": [
        {"class": "blobs", "box": [0, 0, 50, 50]}]}]
    pred = [{"image": "a.jpg", "detections": [
        {"class": "over-extrusion", "confidence": 0.7, "box": [2, 2, 48, 48]}]}]
    result = evaluate_detections(pred, gt)
    assert result["confusions"] == {"over-extrusion -> blobs": 1}


def test_duplicate_prediction_counts_once():
    gt = [{"image": "a.jpg", "detections": [
        {"class": "stringing", "box": [0, 0, 50, 50]}]}]
    pred = [{"image": "a.jpg", "detections": [
        {"class": "stringing", "confidence": 0.9, "box": [0, 0, 50, 50]},
        {"class": "stringing", "confidence": 0.8, "box": [1, 1, 49, 49]}]}]
    m = evaluate_detections(pred, gt)["per_class"]["stringing"]
    assert (m["tp"], m["fp"]) == (1, 1)
    assert m["precision"] == 0.5 and m["recall"] == 1.0


def test_low_iou_does_not_match():
    gt = [{"image": "a.jpg", "detections": [
        {"class": "stringing", "box": [0, 0, 50, 50]}]}]
    pred = [{"image": "a.jpg", "detections": [
        {"class": "stringing", "confidence": 0.9, "box": [40, 40, 90, 90]}]}]
    m = evaluate_detections(pred, gt)["per_class"]["stringing"]
    assert (m["tp"], m["fp"], m["fn"]) == (0, 1, 1)


def test_threshold_tuning_finds_separating_value():
    labelled = ([{"score": s, "actual": "PASS"} for s in (100, 91, 85, 78)] +
                [{"score": s, "actual": "FAIL"} for s in (66, 55, 43, 20)])
    result = tune_threshold(labelled)
    assert 66 < result["best_threshold"] <= 78
    assert result["best"]["accuracy"] == 1.0
    assert result["best"]["fail_recall"] == 1.0


def test_threshold_tuning_rejects_empty_input():
    with pytest.raises(ValueError):
        tune_threshold([])


def test_report_renders_tables():
    gt = [{"image": "a.jpg", "detections": [
        {"class": "stringing", "box": [0, 0, 50, 50]}]}]
    pred = [{"image": "a.jpg", "detections": [
        {"class": "stringing", "confidence": 0.9, "box": [0, 0, 50, 50]}]}]
    report = render_report({
        "detections": evaluate_detections(pred, gt),
        "threshold_tuning": tune_threshold(
            [{"score": 90, "actual": "PASS"}, {"score": 40, "actual": "FAIL"}]),
    })
    assert "mAP@0.5" in report
    assert "| stringing |" in report
    assert "PASS threshold tuning" in report
