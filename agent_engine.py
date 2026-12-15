import json
import os
from typing import Literal

from groq import BadRequestError, Groq
from pydantic import BaseModel, ConfigDict, Field
from pypdf import PdfReader


class RuleVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule_name: str = Field(description="Name of the compliance or eligibility check")
    clause_ref: str = Field(description="Relevant tender clause or procurement rule reference")
    status: Literal["Compliant", "Non-Compliant", "Needs Review"]
    bidder_claim: str = Field(description="Claim or proof found in the bidder submission")
    required_standard: str = Field(description="Requirement defined by the tender or policy")
    reason: str = Field(description="Clear reason grounded in tool results and document text")


class ComplianceReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tender_id: str
    bidder_name: str
    overall_status: Literal["Compliant", "Non-Compliant", "Needs Review"]
    summary: str
    verdicts: list[RuleVerdict]


def extract_pdf_text(file_path: str, max_chars: int = 25000) -> str:
    """Extract text from a PDF file up to max_chars characters."""
    if not os.path.exists(file_path):
        return f"Error: file not found at {file_path}"
    reader = PdfReader(file_path)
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
    return "".join(chunks).strip() or "No extractable text found in PDF."


def check_numeric_threshold(
    metric_name: str,
    bidder_value: float,
    threshold_value: float,
    operator: Literal["gte", "lte", "gt", "lt"],
) -> dict:
    """Compare a numeric bidder value against a tender threshold using >=, <=, >, or <."""
    comparisons = {
        "gte": bidder_value >= threshold_value,
        "lte": bidder_value <= threshold_value,
        "gt": bidder_value > threshold_value,
        "lt": bidder_value < threshold_value,
    }
    return {
        "metric": metric_name,
        "bidder_value": bidder_value,
        "threshold_value": threshold_value,
        "operator": operator,
        "passed": comparisons[operator],
    }


def check_mse_emd_eligibility(
    is_udyam_registered: bool,
    entity_category: Literal["manufacturer", "service_provider", "trader", "unknown"],
    emd_exempt_claimed: bool,
) -> dict:
    """Check whether a bidder qualifies for MSE EMD exemption (traders are not eligible)."""
    eligible = is_udyam_registered and entity_category in ("manufacturer", "service_provider")
    if not emd_exempt_claimed:
        return {
            "eligible_for_exemption": eligible,
            "exemption_valid": True,
            "note": "Bidder did not claim EMD exemption.",
        }
    return {
        "eligible_for_exemption": eligible,
        "exemption_valid": eligible,
        "note": (
            "Eligible MSE manufacturer or service provider."
            if eligible
            else "Not eligible for MSE EMD exemption (traders or unregistered/unknown entities)."
        ),
    }


def classify_mii_local_content(local_content_pct: float, min_required_pct: float = 50.0) -> dict:
    """Classify Make in India local content percentage and check against required minimum."""
    if local_content_pct >= 50.0:
        mii_class = "Class-I Local Supplier"
    elif local_content_pct >= 20.0:
        mii_class = "Class-II Local Supplier"
    else:
        mii_class = "Non-Local Supplier"
    return {
        "local_content_pct": local_content_pct,
        "min_required_pct": min_required_pct,
        "mii_class": mii_class,
        "meets_requirement": local_content_pct >= min_required_pct,
    }


TOOL_FUNCTIONS = {
    "extract_pdf_text": extract_pdf_text,
    "check_numeric_threshold": check_numeric_threshold,
    "check_mse_emd_eligibility": check_mse_emd_eligibility,
    "classify_mii_local_content": classify_mii_local_content,
}

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "extract_pdf_text",
            "description": "Extract text from a PDF file path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Path to the PDF file"},
                    "max_chars": {"type": "integer", "description": "Maximum characters to extract"},
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_numeric_threshold",
            "description": "Compare a numeric bidder value against a threshold.",
            "parameters": {
                "type": "object",
                "properties": {
                    "metric_name": {"type": "string"},
                    "bidder_value": {"type": "number"},
                    "threshold_value": {"type": "number"},
                    "operator": {"type": "string", "enum": ["gte", "lte", "gt", "lt"]},
                },
                "required": ["metric_name", "bidder_value", "threshold_value", "operator"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_mse_emd_eligibility",
            "description": "Check MSE EMD exemption eligibility (traders are excluded).",
            "parameters": {
                "type": "object",
                "properties": {
                    "is_udyam_registered": {"type": "boolean"},
                    "entity_category": {
                        "type": "string",
                        "enum": ["manufacturer", "service_provider", "trader", "unknown"],
                    },
                    "emd_exempt_claimed": {"type": "boolean"},
                },
                "required": ["is_udyam_registered", "entity_category", "emd_exempt_claimed"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "classify_mii_local_content",
            "description": "Classify Make in India local content percentage and check minimum requirement.",
            "parameters": {
                "type": "object",
                "properties": {
                    "local_content_pct": {"type": "number"},
                    "min_required_pct": {"type": "number"},
                },
                "required": ["local_content_pct"],
            },
        },
    },
]


def _execute_tool_call(fn_name: str, raw_args: str | None) -> str:
    try:
        fn_args = json.loads(raw_args or "{}")
    except json.JSONDecodeError as exc:
        return json.dumps({"error": f"Invalid JSON arguments for {fn_name}: {exc}"})

    if not isinstance(fn_args, dict):
        return json.dumps({"error": f"Arguments for {fn_name} must be a JSON object."})

    fn = TOOL_FUNCTIONS.get(fn_name)
    if not fn:
        return json.dumps({"error": f"Unknown tool: {fn_name}"})

    try:
        result = fn(**fn_args)
    except Exception as exc:
        return json.dumps({"error": f"Tool {fn_name} failed: {exc}"})

    return json.dumps(result)


def _request_structured_report(
    client: Groq,
    model: str,
    messages: list[dict],
    temperature: float = 0.1,
) -> ComplianceReport:
    schema_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "ComplianceReport",
            "strict": True,
            "schema": ComplianceReport.model_json_schema(),
        },
    }
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        response_format=schema_format,
        temperature=temperature,
    )
    raw_json = resp.choices[0].message.content or "{}"
    return ComplianceReport.model_validate_json(raw_json)


def run_compliance_agent(
    tender_id: str,
    bidder_name: str,
    tender_context: str,
    bidder_context: str,
    model: str = "openai/gpt-oss-120b",
    max_steps: int = 8,
) -> ComplianceReport:
    client = Groq()

    messages: list[dict] = [
        {
            "role": "system",
            "content": (
                "You are a GeM public procurement bid compliance agent. "
                "Call the provided tools for numeric threshold checks, MSE EMD exemption checks, "
                "and Make in India (MII) local content checks rather than doing mental math or guessing exemptions. "
                "Once all relevant checks are completed, stop calling tools and provide the final evaluation. "
                "Set overall_status to Non-Compliant if any mandatory rule fails or a mandatory document is missing. "
                "Use Needs Review only when key evidence is missing or ambiguous."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Tender ID: {tender_id}\n"
                f"Bidder Name: {bidder_name}\n\n"
                f"--- TENDER CLAUSES ---\n{tender_context}\n\n"
                f"--- BIDDER SUBMISSION ---\n{bidder_context}\n\n"
                "Verify all applicable rules using the tools, then provide the final compliance evaluation."
            ),
        },
    ]

    for _ in range(max_steps):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS_SCHEMA,
            tool_choice="auto",
            temperature=0.1,
        )
        msg = response.choices[0].message
        tool_calls = msg.tool_calls or []

        if not tool_calls:
            break

        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in tool_calls
                ],
            }
        )

        for tc in tool_calls:
            result_str = _execute_tool_call(tc.function.name, tc.function.arguments)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.function.name,
                    "content": result_str,
                }
            )

    final_messages = messages + [
        {
            "role": "user",
            "content": (
                "Do not call any tools. Output the final compliance evaluation now, "
                "strictly matching the required ComplianceReport JSON schema."
            ),
        }
    ]

    try:
        return _request_structured_report(client, model, final_messages, temperature=0.1)
    except BadRequestError as exc:
        if "tool_use_failed" in str(exc):
            retry_messages = final_messages + [
                {
                    "role": "system",
                    "content": (
                        "Tool calling is disabled for this turn. "
                        "Do not output tool calls; return only valid JSON matching ComplianceReport."
                    ),
                }
            ]
            return _request_structured_report(client, model, retry_messages, temperature=0.0)
        raise


if __name__ == "__main__":
    report = run_compliance_agent(
        tender_id="GEM/2026/B/8165661",
        bidder_name="Horizon Trader & Supplies",
        tender_context=(
            "Minimum local content for Class-I preference: 50%. "
            "MSE EMD exemption applies only to Udyam-registered manufacturers/service providers; traders are excluded. "
            "OEM Authorization Certificate and Land Border Sharing declaration are mandatory."
        ),
        bidder_context=(
            "Udyam Registered: Yes (Category: trader). "
            "Declared Local Content: 35%. "
            "EMD Exemption Claimed: Yes. "
            "Documents attached: Land Border Sharing declaration. "
            "Documents missing: OEM Authorization Certificate."
        ),
    )
    print(report.model_dump_json(indent=2))