"""Diagnostic script to verify RAG and vector store setup for the pipeline."""
from __future__ import annotations

import sys
from pathlib import Path

# Add Clinical_RAG_Assurance to path (same as main.py)
ROOT = Path(__file__).resolve().parent.parent.parent  # Clinical_AI_Portfolio
RAG_PATH = ROOT / "Clinical_RAG_Assurance"
sys.path.insert(0, str(RAG_PATH))


def main() -> int:
    print("RAG Setup Diagnostic")
    print("=" * 50)
    print(f"Clinical_RAG_Assurance: {RAG_PATH} (exists: {RAG_PATH.exists()})")
    print()

    # 1. Config paths
    try:
        import src.config
        vs_dir = src.config.VECTOR_STORE_DIR
        raw_dir = src.config.RAW_PDFS_DIR
        print(f"VECTOR_STORE_DIR: {vs_dir}")
        print(f"  exists: {vs_dir.exists()}")
        print(f"  chroma.sqlite3: {(vs_dir / 'chroma.sqlite3').exists()}")
        print(f"RAW_PDFS_DIR: {raw_dir}")
        print(f"  exists: {raw_dir.exists()}")
        pdfs = list(raw_dir.glob("*.pdf")) if raw_dir.exists() else []
        print(f"  PDF count: {len(pdfs)}")
        print()
    except Exception as e:
        print(f"Config error: {e}")
        return 1

    # 2. Vector store load
    try:
        from src.ingestion import VectorStoreManager

        vs_manager = VectorStoreManager(persist_directory=Path(vs_dir).resolve())
        vector_store = vs_manager.load_vector_store()
        count = vs_manager.get_collection_count()
        print(f"Vector store load: {'OK' if vector_store else 'FAILED'}")
        print(f"Collection count: {count}")
        print()
    except Exception as e:
        print(f"Vector store error: {e}")
        import traceback
        traceback.print_exc()
        return 1

    # 3. Documents and retriever
    try:
        from src.ingestion import ClinicalPDFParser, SemanticChunker
        from src.rag import HybridRetriever

        documents = ClinicalPDFParser.parse_directory(raw_dir)
        if not documents:
            print("No documents parsed from RAW_PDFS_DIR")
            return 1
        chunker = SemanticChunker()
        chunked_docs = chunker.chunk_documents(documents)
        retriever = HybridRetriever(vector_store=vector_store, documents=chunked_docs)
        result = retriever.retrieve("What is malaria?")
        print(f"Documents parsed: {len(documents)}")
        print(f"Chunks: {len(chunked_docs)}")
        print(f"Retrieval test: OK (got {len(result)} docs)")
        print()
    except Exception as e:
        print(f"Retriever error: {e}")
        import traceback
        traceback.print_exc()
        return 1

    print("All checks passed. RAG setup is ready for the pipeline.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
