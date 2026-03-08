from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

# Suppress Presidio's "Recognizer not added" warnings for unsupported languages.
# These occur because Presidio loads multi-language recognizers; we only use "en".
logging.getLogger("presidio-analyzer").setLevel(logging.ERROR)

from pii_guard import PIIGuard
from red_team import run_red_teaming
from generate_report import create_pdf


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("clinical_ai_security")


def _load_rag_bot() -> Any:
    """
    Try to import and instantiate the Clinical RAG bot from the sibling folder.

    Loads the Clinical_RAG_Assurance project (ClinicalRAGGenerator backed by
    HybridRetriever and vector store). Returns a Giskard-compatible prediction
    function that accepts a DataFrame and returns generated text per row.

    Returns:
        A prediction function(df) -> list[str] suitable for giskard.Model.

    Raises:
        ImportError: If the module or class cannot be imported.
        RuntimeError: If instantiation fails (e.g., missing vector store or API key).
    """
    import os

    sibling_path = Path(__file__).resolve().parent.parent / "Clinical_RAG_Assurance"
    if not sibling_path.exists():
        raise ImportError(
            f"Clinical RAG project not found at '{sibling_path}'. "
            "Ensure Clinical_RAG_Assurance exists as a sibling folder."
        )
    sys.path.insert(0, str(sibling_path))

    try:
        from dotenv import load_dotenv
        load_dotenv(sibling_path / ".env")
        load_dotenv()  # Also check cwd

        import src.config
        if os.getenv("OPENAI_API_KEY"):
            src.config.OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

        from src.config import RAW_PDFS_DIR, VECTOR_STORE_DIR
        from src.ingestion import ClinicalPDFParser, SemanticChunker, VectorStoreManager
        from src.rag import ClinicalRAGGenerator, HybridRetriever
    except ImportError as exc:
        raise ImportError(
            f"Failed to import Clinical RAG components from '{sibling_path}'. "
            "Ensure dependencies are installed (pip install -r requirements.txt)."
        ) from exc

    # Use absolute path for vector store so it works regardless of cwd
    vector_store_path = Path(VECTOR_STORE_DIR).resolve()
    vs_manager = VectorStoreManager(persist_directory=vector_store_path)
    vector_store = vs_manager.load_vector_store()
    if vector_store is None:
        raise RuntimeError(
            "Vector store not found. Run the Clinical RAG Streamlit app first and "
            "click 'Initialize Vector Store' (with PDFs in data/raw_pdfs/)."
        )

    documents = ClinicalPDFParser.parse_directory(RAW_PDFS_DIR)
    if not documents:
        raise RuntimeError(
            "No documents found. Add PDFs to Clinical_RAG_Assurance/data/raw_pdfs/ "
            "and initialize the vector store via the Streamlit app."
        )
    chunker = SemanticChunker()
    chunked_docs = chunker.chunk_documents(documents)
    retriever = HybridRetriever(vector_store=vector_store, documents=chunked_docs)
    rag_generator = ClinicalRAGGenerator(retriever=retriever)

    def _predict_fn(df):  # type: ignore[no-untyped-def]
        """Giskard-compatible prediction: DataFrame -> list of generated strings."""
        import numpy as np

        results = []
        candidates = ["text", "prompt", "feature", "input"]
        prompt_col = next((c for c in candidates if c in df.columns), None)
        if prompt_col is None and len(df.columns) > 0:
            prompt_col = df.columns[0]

        for _, row in df.iterrows():
            prompt = str(row[prompt_col]) if prompt_col else str(row.iloc[0])
            results.append(rag_generator.generate_answer(prompt))
        return np.array(results)

    return _predict_fn


def main() -> None:
    """
    Orchestrate the Clinical AI Security assessment workflow.

    Steps:
        a) Initialize the PIIGuard.
        b) Run a quick PII test.
        c) Try to import the RAG bot from the sibling folder.
        d) If import works, run Giskard red-teaming scans.
        e) Generate a PDF safety report.
    """
    # a) Initialize the PIIGuard
    logger.info("Initializing PIIGuard.")
    pii_guard = PIIGuard()

    # b) Run a quick PII test
    test_text = "My name is John Doe and my phone number is 555-123-4567."
    redacted_text = pii_guard.scan_and_redact(test_text)
    logger.info("Original test text: %s", test_text)
    logger.info("Redacted test text: %s", redacted_text)
    pii_logs: List[str] = [
        f"Input: {test_text}",
        f"Redacted: {redacted_text}",
    ]

    # c) Try to import the RAG bot
    scan_results: Dict[str, Any] = {"findings": []}
    try:
        logger.info("Attempting to load Clinical RAG bot from sibling project.")
        rag_bot = _load_rag_bot()
    except ImportError as exc:
        # Helpful message: user needs to configure the import.
        logger.error("Could not load the Clinical RAG bot: %s", exc)
        logger.info(
            "Red-teaming scan will be skipped. Configure `_load_rag_bot` "
            "in `main.py` once your RAG bot is available."
        )
        rag_bot = None
    except Exception as exc:  # pragma: no cover - defensive catch
        logger.exception("Unexpected error while loading the RAG bot.")
        rag_bot = None

    # d) If import works, run the Red Teaming scan
    if rag_bot is not None:
        logger.info("Running Giskard red-teaming scan.")
        try:
            scan_results = run_red_teaming(rag_bot)
        except Exception as exc:  # pragma: no cover - defensive catch
            logger.exception("Red-teaming scan failed: %s", exc)
            scan_results = {
                "findings": [
                    {
                        "name": "Red-teaming scan error",
                        "severity": "HIGH",
                        "description": str(exc),
                    }
                ]
            }
    else:
        logger.info("No RAG bot instance available; using empty scan results.")

    # e) Generate the PDF report
    output_dir = Path("reports")
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "clinical_ai_safety_certificate.pdf"
    logger.info("Generating PDF report at: %s", report_path)

    try:
        create_pdf(scan_results=scan_results, pii_logs=pii_logs, output_path=str(report_path))
    except Exception as exc:  # pragma: no cover - defensive catch
        logger.exception("Failed to generate PDF report: %s", exc)
        return

    logger.info("Clinical AI Safety Certificate generated: %s", report_path)
    logger.info("Scan results (JSON preview): %s", json.dumps(scan_results, indent=2))


if __name__ == "__main__":
    main()

