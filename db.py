import sqlite3
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent / "compliance.db"


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db() -> None:
    conn = get_connection()
    try:
        with conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS tenders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tender_id TEXT NOT NULL UNIQUE,
                    title TEXT,
                    clauses_text TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS compliance_reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tender_id TEXT NOT NULL,
                    bidder_name TEXT NOT NULL,
                    bidder_submission_text TEXT NOT NULL,
                    overall_status TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (tender_id) REFERENCES tenders(tender_id)
                );

                CREATE TABLE IF NOT EXISTS rule_verdicts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    report_id INTEGER NOT NULL,
                    rule_name TEXT NOT NULL,
                    clause_ref TEXT NOT NULL,
                    status TEXT NOT NULL,
                    bidder_claim TEXT NOT NULL,
                    required_standard TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    FOREIGN KEY (report_id) REFERENCES compliance_reports(id) ON DELETE CASCADE
                );
                """
            )
    finally:
        conn.close()


def upsert_tender(tender_id: str, clauses_text: str, title: str | None = None) -> None:
    conn = get_connection()
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO tenders (tender_id, title, clauses_text)
                VALUES (?, ?, ?)
                ON CONFLICT(tender_id) DO UPDATE SET
                    title = COALESCE(excluded.title, tenders.title),
                    clauses_text = excluded.clauses_text
                """,
                (tender_id, title, clauses_text),
            )
    finally:
        conn.close()


def save_compliance_report(
    tender_id: str,
    bidder_name: str,
    bidder_submission_text: str,
    overall_status: str,
    summary: str,
    verdicts: list[dict[str, Any]],
) -> int:
    conn = get_connection()
    try:
        with conn:
            cursor = conn.execute(
                """
                INSERT INTO compliance_reports (
                    tender_id, bidder_name, bidder_submission_text, overall_status, summary
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (tender_id, bidder_name, bidder_submission_text, overall_status, summary),
            )
            report_id = cursor.lastrowid
            if report_id is None:
                raise RuntimeError("Failed to retrieve inserted compliance_reports row ID.")
            conn.executemany(
                """
                INSERT INTO rule_verdicts (
                    report_id, rule_name, clause_ref, status, bidder_claim, required_standard, reason
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        report_id,
                        v["rule_name"],
                        v["clause_ref"],
                        v["status"],
                        v["bidder_claim"],
                        v["required_standard"],
                        v["reason"],
                    )
                    for v in verdicts
                ],
            )
            return int(report_id)
    finally:
        conn.close()


def list_reports() -> list[dict[str, Any]]:
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT id, tender_id, bidder_name, overall_status, summary, created_at
            FROM compliance_reports
            ORDER BY id DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_report_detail(report_id: int) -> dict[str, Any] | None:
    conn = get_connection()
    try:
        report_row = conn.execute(
            """
            SELECT id, tender_id, bidder_name, bidder_submission_text, overall_status, summary, created_at
            FROM compliance_reports
            WHERE id = ?
            """,
            (report_id,),
        ).fetchone()
        if not report_row:
            return None
        verdict_rows = conn.execute(
            """
            SELECT id, rule_name, clause_ref, status, bidder_claim, required_standard, reason
            FROM rule_verdicts
            WHERE report_id = ?
            ORDER BY id ASC
            """,
            (report_id,),
        ).fetchall()
        result = dict(report_row)
        result["verdicts"] = [dict(v) for v in verdict_rows]
        return result
    finally:
        conn.close()