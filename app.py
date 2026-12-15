import io
from flask import Flask, jsonify, render_template, request
from groq import GroqError
from pypdf import PdfReader
from pypdf.errors import PdfStreamError

from agent_engine import run_compliance_agent
from db import get_report_detail, init_db, list_reports, save_compliance_report, upsert_tender

app = Flask(__name__)
init_db()


def read_uploaded_pdf(file_storage, max_chars: int = 25000) -> str:
    """Extract text from an uploaded Werkzeug FileStorage PDF."""
    if not file_storage or not file_storage.filename:
        return ""
    raw_bytes = file_storage.read()
    if not raw_bytes:
        return ""
    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
    except (PdfStreamError, Exception) as exc:
        raise ValueError(f"Could not read PDF '{file_storage.filename}': {exc}") from exc

    chunks: list[str] = []
    total = 0
    for idx, page in enumerate(reader.pages, start=1):
        txt = page.extract_text() or ""
        entry = f"\n--- Page {idx} ---\n{txt}"
        if total + len(entry) > max_chars:
            chunks.append(entry[: max_chars - total])
            break
        chunks.append(entry)
        total += len(entry)
    return "".join(chunks).strip()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/api/evaluate")
def evaluate_bid():
    tender_title = None
    try:
        if request.content_type and "multipart/form-data" in request.content_type:
            tender_id = (request.form.get("tender_id") or "").strip()
            bidder_name = (request.form.get("bidder_name") or "").strip()
            tender_text_input = (request.form.get("tender_context") or "").strip()
            bidder_text_input = (request.form.get("bidder_context") or "").strip()
            tender_title = request.form.get("tender_title")

            tender_pdf_text = read_uploaded_pdf(request.files.get("tender_pdf"))
            bidder_pdf_text = read_uploaded_pdf(request.files.get("bidder_pdf"))

            tender_context = "\n\n".join(
                part for part in [tender_text_input, tender_pdf_text] if part
            ).strip()
            bidder_context = "\n\n".join(
                part for part in [bidder_pdf_text, bidder_text_input] if part
            ).strip()
        else:
            data = request.get_json(silent=True) or {}
            tender_id = (data.get("tender_id") or "").strip()
            bidder_name = (data.get("bidder_name") or "").strip()
            tender_context = (data.get("tender_context") or "").strip()
            bidder_context = (data.get("bidder_context") or "").strip()
            tender_title = data.get("tender_title")
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    if not all([tender_id, bidder_name, tender_context, bidder_context]):
        return (
            jsonify(
                {
                    "error": "tender_id, bidder_name, tender_context (text or PDF), and bidder_context (text or PDF) are required."
                }
            ),
            400,
        )

    upsert_tender(tender_id=tender_id, clauses_text=tender_context, title=tender_title)

    try:
        report = run_compliance_agent(
            tender_id=tender_id,
            bidder_name=bidder_name,
            tender_context=tender_context,
            bidder_context=bidder_context,
        )
    except GroqError as exc:
        return jsonify({"error": f"LLM/Agent service error: {exc}"}), 502
    except Exception as exc:
        return jsonify({"error": f"Compliance evaluation failed: {exc}"}), 500

    verdicts_dicts = [v.model_dump() for v in report.verdicts]
    report_id = save_compliance_report(
        tender_id=report.tender_id,
        bidder_name=report.bidder_name,
        bidder_submission_text=bidder_context,
        overall_status=report.overall_status,
        summary=report.summary,
        verdicts=verdicts_dicts,
    )
    detail = get_report_detail(report_id)
    return jsonify(detail), 201


@app.get("/api/reports")
def api_list_reports():
    return jsonify({"reports": list_reports()})


@app.get("/api/reports/<int:report_id>")
def api_get_report(report_id: int):
    detail = get_report_detail(report_id)
    if not detail:
        return jsonify({"error": "Report not found"}), 404
    return jsonify(detail)


if __name__ == "__main__":
    app.run(debug=True, port=5000)