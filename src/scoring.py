"""Severity-weighted quality scoring.

The rule is deliberately simple and explainable (it has to be defensible in
a viva): start at 100, deduct ``severity x confidence`` for every detected
defect, floor at 0. The part PASSes if the score reaches the threshold.
"""

from src.config import DEFAULT_SEVERITY, PASS_THRESHOLD, SEVERITY


def _severity_for(class_name: str) -> float:
    """Severity weight for a class name, tolerant of naming variants."""
    key = class_name.strip().lower().replace("_", "-").replace(" ", "-")
    if key in SEVERITY:
        return SEVERITY[key]
    # e.g. "layer-shift" should match the reserved "layer_shift" entry
    return SEVERITY.get(key.replace("-", "_"), DEFAULT_SEVERITY)


def quality_score(detections, threshold: float = PASS_THRESHOLD):
    """Convert detections into a (score, verdict) pair.

    Args:
        detections: iterable of dicts with at least ``class`` and
            ``confidence`` keys, as produced by ``src.inspect``.
        threshold: minimum score for a PASS verdict.

    Returns:
        (score, verdict) where score is 0-100 rounded to one decimal and
        verdict is "PASS" or "FAIL". A part with no detections scores 100.
    """
    score = 100.0
    for detection in detections:
        severity = _severity_for(str(detection["class"]))
        confidence = float(detection["confidence"])
        score -= severity * confidence
    score = max(0.0, round(score, 1))
    verdict = "PASS" if score >= threshold else "FAIL"
    return score, verdict
