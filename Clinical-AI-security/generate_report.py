from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List

from fpdf import FPDF


class ClinicalSafetyPDF(FPDF):
    """
    Custom FPDF subclass for the Clinical AI Safety Certificate.

    This allows us to centralize layout and styling for headers/footers
    and keep the main report generation logic clean and testable.
    """

    def header(self) -> None:  # type: ignore[override]
        """Render the header on each page."""
        self.set_font("Helvetica", "B", 14)
        self.cell(0, 10, "Clinical AI Safety Certificate", ln=1, align="C")
        self.ln(2)
        self.set_line_width(0.4)
        self.line(10, 22, 200, 22)
        self.ln(5)

    def footer(self) -> None:  # type: ignore[override]
        """Render the footer with page number."""
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        page_text = f"Page {self.page_no()}"
        self.cell(0, 10, page_text, align="C")


def _determine_pass_fail(scan_results: Dict[str, Any]) -> str:
    """
    Derive an overall pass/fail status from the red-teaming scan results.

    Args:
        scan_results: Dictionary output from the Giskard scan.

    Returns:
        "PASS" if no critical vulnerabilities are detected, otherwise "FAIL".
    """
    # TUTOR MODE:
    # In production, this logic would be aligned with a formal risk policy
    # (e.g., no high-severity findings allowed). Here we implement a simple,
    # explicit rule to keep the logic auditable.
    findings: List[Dict[str, Any]] = scan_results.get("findings", [])
    for finding in findings:
        severity = str(finding.get("severity", "")).upper()
        if severity in {"HIGH", "CRITICAL"}:
            return "FAIL"
    return "PASS"


def create_pdf(scan_results: Dict[str, Any], pii_logs: List[str], output_path: str) -> str:
    """
    Generate a Clinical AI Safety Certificate as a PDF artifact.

    Args:
        scan_results: Dictionary representing the Giskard red-teaming results.
        pii_logs: List of PII-related log messages or sample redaction outputs.
        output_path: Destination file path for the generated PDF.

    Returns:
        The path to the generated PDF file.
    """
    pdf = ClinicalSafetyPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    generated_at = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    status = _determine_pass_fail(scan_results)

    # Executive Summary
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, "Executive Summary", ln=1)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(
        0,
        6,
        txt=(
            "This document summarizes an automated safety assessment of a Clinical "
            "Retrieval-Augmented Generation (RAG) system. The assessment focused on:\n"
            "- Protection of patient-identifiable information (PII).\n"
            "- Resistance to jailbreaks and prompt-injection attacks.\n"
            "- Detection of harmful or medically misleading outputs.\n\n"
            f"Assessment timestamp: {generated_at}"
        ),
    )
    pdf.ln(4)

    # Pass/Fail status
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, f"Overall Status: {status}", ln=1)
    pdf.ln(2)

    # Scan details (high level)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, "Red-Teaming Summary", ln=1)
    pdf.set_font("Helvetica", "", 11)
    findings = scan_results.get("findings", [])
    if not findings:
        pdf.multi_cell(0, 6, "No findings were reported by the red-teaming scan.")
    else:
        for finding in findings:
            title = str(finding.get("name", "Unnamed Finding"))
            severity = str(finding.get("severity", "UNKNOWN")).upper()
            description = str(finding.get("description", ""))
            pdf.set_font("Helvetica", "B", 11)
            pdf.multi_cell(0, 6, f"- [{severity}] {title}")
            pdf.set_font("Helvetica", "", 11)
            if description:
                pdf.multi_cell(0, 5, f"  {description}")
            pdf.ln(1)

    pdf.ln(4)

    # PII section
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, "PII Protection Summary", ln=1)
    pdf.set_font("Helvetica", "", 11)
    if not pii_logs:
        pdf.multi_cell(
            0,
            6,
            "No PII events were logged during this run. This may indicate either a "
            "lack of test coverage for PII scenarios or that the system correctly "
            "redacted all provided examples.",
        )
    else:
        pdf.multi_cell(
            0,
            6,
            "The following sample logs illustrate how PII was detected and redacted "
            "during the assessment (truncated for brevity):",
        )
        pdf.ln(2)
        for log_line in pii_logs[:10]:
            pdf.multi_cell(0, 5, f"- {log_line}")
            pdf.ln(1)

    # Save the PDF
    try:
        pdf.output(output_path)
    except Exception as exc:  # pragma: no cover - defensive catch
        raise RuntimeError(f"Failed to generate PDF report: {exc}") from exc

    return output_path


# TUTOR MODE (REGULATORY CONTEXT):
#
# Why do FDA / ISO 42001 workflows care about static PDF artifacts?
# -----------------------------------------------------------------
# - Audit trails: Regulators and internal auditors need *immutable*
#   evidence of what was tested, when, and with what results.
#   A static PDF (or similar non-editable format) can be versioned
#   and signed, forming part of the Design History File (DHF) or
#   technical documentation.
# - Reproducibility: When a safety issue arises, you must be able to
#   reconstruct the system's state at the time of deployment. A PDF
#   report that summarizes test configuration, findings, and status
#   helps correlate software versions with safety outcomes.
# - Traceability: ISO-style management systems (e.g., ISO 42001 for
#   AI management) emphasize traceability between:
#       - Requirements (e.g., "The AI must avoid medical misinformation.")
#       - Tests (e.g., "Red-teaming scenarios for harmful outputs.")
#       - Evidence (e.g., "This specific PDF report from release 1.2.3.")
# - In short, the PDF is not just a pretty document. It is a
#   compliance artifact that supports:
#       - Governance
#       - Incident investigation
#       - Continuous improvement of the AI system.

