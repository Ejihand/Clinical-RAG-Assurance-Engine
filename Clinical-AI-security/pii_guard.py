from __future__ import annotations

from typing import List

from presidio_analyzer import AnalyzerEngine, RecognizerResult
from presidio_anonymizer import AnonymizerEngine


class PIIGuard:
    """
    A defensive layer that scans clinical text for PII and redacts it.

    This class uses Microsoft Presidio's Analyzer and Anonymizer engines to:
    - Detect PII entities in text (e.g., names, phone numbers).
    - Anonymize/redact those entities in a deterministic and auditable way.
    """

    def __init__(
        self,
        language: str = "en",
        supported_entities: List[str] | None = None,
    ) -> None:
        """
        Initialize the PII guard with configurable language and entity types.

        Args:
            language: Language code used by Presidio for analysis (default: "en").
            supported_entities: Optional list of entity types to detect.
                If None, a secure default set is used:
                ["PERSON", "PHONE_NUMBER", "EMAIL_ADDRESS", "US_SSN"].
        """
        # TUTOR MODE:
        # We are explicitly defining which entity types we care about.
        # In clinical systems, "implicit defaults" are dangerous because you
        # might accidentally miss a category of PII. We treat configuration
        # as *code*, with explicit, reviewable defaults.
        self.language = language
        self.supported_entities = supported_entities or [
            "PERSON",
            "PHONE_NUMBER",
            "EMAIL_ADDRESS",
            "US_SSN",
        ]

        try:
            self.analyzer = AnalyzerEngine()
            self.anonymizer = AnonymizerEngine()
        except Exception as exc:  # pragma: no cover - defensive catch
            # TUTOR MODE:
            # In production, initialization failures must be explicit.
            # Failing "quietly" would let the system process raw PII without
            # any protection. We raise a clear, typed exception instead.
            raise RuntimeError(
                "Failed to initialize Presidio engines. "
                "Ensure presidio-analyzer and presidio-anonymizer are installed "
                "and correctly configured."
            ) from exc

    def scan_and_redact(self, text: str) -> str:
        """
        Scan input text for PII and return a redacted version.

        Args:
            text: Raw input string which may contain PII.

        Returns:
            A string where detected PII entities have been anonymized.
        """
        # TUTOR MODE:
        # Always treat incoming text as "potentially unsafe". The goal of a
        # PII guard is to *default to caution*: we assume PII is present until
        # analysis proves otherwise.
        if not text:
            return text

        try:
            recognizer_results: List[RecognizerResult] = self.analyzer.analyze(
                text=text,
                entities=self.supported_entities,
                language=self.language,
            )
        except Exception as exc:  # pragma: no cover - defensive catch
            raise RuntimeError(f"PII analysis failed: {exc}") from exc

        if not recognizer_results:
            # No PII was detected; return the original text as-is.
            return text

        try:
            anonymized_result = self.anonymizer.anonymize(
                text=text,
                analyzer_results=recognizer_results,
            )
        except Exception as exc:  # pragma: no cover - defensive catch
            raise RuntimeError(f"PII anonymization failed: {exc}") from exc

        return anonymized_result.text


# TUTOR MODE (SECURITY CONCEPT):
#
# Why is "Allow-listing" safer than "Deny-listing" in hospitals?
# ----------------------------------------------------------------
# - Deny-listing (block lists) means you try to enumerate everything
#   that is *not allowed* (e.g., "block names like John, Jane...").
#   In healthcare, this is nearly impossible: patient names, local
#   phone number formats, and custom identifiers change constantly.
#   You will inevitably miss some values, and those become leakage
#   paths for PII.
# - Allow-listing (allow lists) flips the mindset: you *only* allow
#   specific, known-safe patterns or vocabularies through.
#   For example, you might explicitly allow:
#       - Clinical concepts (ICD-10 codes, SNOMED terms)
#       - Medication names from a vetted formulary
#       - Standard vital sign labels ("heart rate", "SpO2")
#   Everything else is treated as suspicious and either redacted or
#   escalated.
# - In a hospital, allow-listing is safer because:
#       1. Clinical vocabularies are well-structured and finite.
#       2. PII is open-ended and unpredictable.
#       3. Regulatory frameworks (HIPAA, GDPR) penalize *missed* PII
#          much more than over-redaction.
# - Practically, a mature system combines:
#       - Strong PII detection (what this module does), and
#       - Domain-specific allow-lists (whitelists) of safe medical
#         terms for downstream processing.

