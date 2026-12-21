"""Segment 3 — export inspection history as CSV or PDF.

CSV uses the standard library. The PDF writer is a small dependency-free
generator (plain text lines, Helvetica) so reports work without extra
packages; it produces a valid single/multi-page PDF summary.
"""
import csv
import io


def inspections_to_csv(rows):
    """Return inspection rows as CSV text (one row per inspection)."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["id", "created_at", "image", "quality_score", "verdict",
                     "defect_count", "defects"])
    for row in rows:
        defects = "; ".join(
            f"{d.get('class', '?')} ({float(d.get('confidence', 0)):.2f})"
            for d in row.get("detections", [])
        )
        writer.writerow([row.get("id"), row.get("created_at"), row.get("image"),
                         row.get("quality_score"), row.get("verdict"),
                         len(row.get("detections", [])), defects])
    return buffer.getvalue()


def _pdf_escape(text):
    return str(text).replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def inspections_to_pdf(rows, summary=None, title="AI Quality Inspection Report"):
    """Return a valid PDF (bytes) summarising the given inspections."""
    lines = [title, ""]
    if summary:
        lines += [
            f"Total inspections: {summary['total_inspections']}",
            f"Passed: {summary['passed']}   Failed: {summary['failed']}"
            f"   Pass rate: {summary['pass_rate_percent']}%",
            f"Mean quality score: {summary['mean_quality_score']}",
            "",
            "Defect frequency:",
        ]
        lines += [f"  {name}: {count}" for name, count in
                  summary["defect_frequency"].items()] or ["  (none recorded)"]
        lines.append("")
    lines.append("Inspections (newest first):")
    for row in rows:
        defects = ", ".join(d.get("class", "?") for d in row.get("detections", []))
        lines.append(
            f"#{row.get('id')}  {row.get('created_at')}  score "
            f"{row.get('quality_score')}  {row.get('verdict')}"
            + (f"  defects: {defects}" if defects else "  no defects")
        )
    if not rows:
        lines.append("  (no inspections recorded yet)")

    # Lay lines out 45 per page.
    pages = [lines[i:i + 45] for i in range(0, len(lines), 45)] or [[title]]
    objects = []

    def add(body):
        objects.append(body)
        return len(objects)

    font_id = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_ids = []
    content_ids = []
    for page_lines in pages:
        stream = ["BT /F1 11 Tf 50 800 Td 14 TL"]
        for line in page_lines:
            stream.append(f"({_pdf_escape(line[:110])}) Tj T*")
        stream.append("ET")
        data = "\n".join(stream).encode("latin-1", "replace")
        content_ids.append(add(b"<< /Length %d >>\nstream\n" % len(data)
                               + data + b"\nendstream"))
        page_ids.append(None)  # filled below once Pages id is known
    pages_id = len(objects) + len(page_ids) + 1
    for i, content_id in enumerate(content_ids):
        page_ids[i] = add(
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 595 842] "
            f"/Contents {content_id} 0 R /Resources << /Font << /F1 {font_id} 0 R >> >> >>"
        )
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    add(f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>")
    catalog_id = add(f"<< /Type /Catalog /Pages {pages_id} 0 R >>")

    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(f"{i} 0 obj\n".encode())
        out.write(body if isinstance(body, bytes) else body.encode("latin-1"))
        out.write(b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n".encode())
    out.write(b"0000000000 65535 f \n")
    for offset in offsets:
        out.write(f"{offset:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
              f"startxref\n{xref}\n%%EOF\n".encode())
    return out.getvalue()
