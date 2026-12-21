"""Segment 3 — inspection history stored in SQLite.

Every real inspection is recorded (time, image name, detections, score,
verdict) so results can be reviewed, filtered and exported later instead of
disappearing when the browser tab closes. Standard library only.
"""
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DB = "outputs/inspections.db"


def _connect(db_path):
    path = Path(db_path)
    if str(db_path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute(
        """CREATE TABLE IF NOT EXISTS inspections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            image TEXT NOT NULL,
            annotated_image TEXT,
            quality_score REAL NOT NULL,
            verdict TEXT NOT NULL,
            detections TEXT NOT NULL
        )"""
    )
    return conn


def record_inspection(report, db_path=DEFAULT_DB, created_at=None):
    """Store one inspection report dict; return its row id."""
    created = created_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO inspections (created_at, image, annotated_image,"
            " quality_score, verdict, detections) VALUES (?, ?, ?, ?, ?, ?)",
            (
                created,
                str(report.get("image", "")),
                report.get("annotated_image"),
                float(report["quality_score"]),
                str(report["verdict"]),
                json.dumps(report.get("detections", [])),
            ),
        )
        return cur.lastrowid


def list_inspections(db_path=DEFAULT_DB, verdict=None, defect_class=None,
                     date_from=None, date_to=None, limit=200):
    """Return inspections newest-first, optionally filtered.

    verdict: "PASS" or "FAIL". defect_class: only rows with that defect.
    date_from/date_to: ISO dates (YYYY-MM-DD), inclusive.
    """
    query = "SELECT * FROM inspections WHERE 1=1"
    params = []
    if verdict:
        query += " AND verdict = ?"
        params.append(verdict.upper())
    if date_from:
        query += " AND date(created_at) >= date(?)"
        params.append(date_from)
    if date_to:
        query += " AND date(created_at) <= date(?)"
        params.append(date_to)
    query += " ORDER BY created_at DESC, id DESC LIMIT ?"
    params.append(int(limit))
    with _connect(db_path) as conn:
        rows = [dict(r) for r in conn.execute(query, params)]
    for row in rows:
        row["detections"] = json.loads(row["detections"])
    if defect_class:
        wanted = defect_class.strip().lower()
        rows = [r for r in rows
                if any(d.get("class", "").lower() == wanted for d in r["detections"])]
    return rows


def trend_summary(db_path=DEFAULT_DB):
    """Aggregate quality trends: counts, pass rate, mean score, defect frequency."""
    rows = list_inspections(db_path=db_path, limit=100000)
    total = len(rows)
    passed = sum(1 for r in rows if r["verdict"] == "PASS")
    defect_counts = {}
    for row in rows:
        for det in row["detections"]:
            name = det.get("class", "unknown")
            defect_counts[name] = defect_counts.get(name, 0) + 1
    return {
        "total_inspections": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate_percent": round(100 * passed / total, 1) if total else None,
        "mean_quality_score": round(
            sum(r["quality_score"] for r in rows) / total, 1) if total else None,
        "defect_frequency": dict(sorted(defect_counts.items(),
                                         key=lambda kv: -kv[1])),
        # Oldest-first series for charting scores over time.
        "score_series": [
            {"created_at": r["created_at"], "quality_score": r["quality_score"],
             "verdict": r["verdict"]}
            for r in reversed(rows)
        ],
    }
