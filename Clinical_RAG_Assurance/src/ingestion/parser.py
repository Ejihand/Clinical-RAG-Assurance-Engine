"""Project 1.1: Clinical PDF Parser using PyMuPDFLoader.

This module handles parsing of complex medical PDF layouts gracefully,
extracting text while preserving document structure.
"""

from pathlib import Path
from typing import List, Optional

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document


class ClinicalPDFParser:
    """Parser for clinical PDFs with robust handling of complex layouts.
    
    Uses PyMuPDFLoader which is more reliable for medical PDFs with
    tables, multi-column layouts, and embedded images.
    """
    
    def __init__(self, pdf_path: Path):
        """Initialize the parser with a PDF path.
        
        Args:
            pdf_path: Path to the PDF file to parse
        """
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        self.pdf_path = pdf_path
        self.loader = PyMuPDFLoader(str(pdf_path))
    
    def parse(self) -> List[Document]:
        """Parse the PDF and extract documents.
        
        Returns:
            List of Document objects containing the parsed content
        """
        try:
            documents = self.loader.load()
            
            # Add metadata for traceability
            for doc in documents:
                if "source" not in doc.metadata:
                    doc.metadata["source"] = str(self.pdf_path)
                if "file_name" not in doc.metadata:
                    doc.metadata["file_name"] = self.pdf_path.name
            
            return documents
        
        except Exception as e:
            raise RuntimeError(
                f"Error parsing PDF {self.pdf_path}: {str(e)}"
            ) from e
    
    @staticmethod
    def parse_directory(pdf_directory: Path) -> List[Document]:
        """Parse all PDFs in a directory.
        
        Args:
            pdf_directory: Directory containing PDF files
            
        Returns:
            Combined list of all parsed documents
        """
        if not pdf_directory.exists():
            raise FileNotFoundError(f"Directory not found: {pdf_directory}")
        
        all_documents = []
        pdf_files = list(pdf_directory.glob("*.pdf"))
        
        if not pdf_files:
            raise ValueError(f"No PDF files found in {pdf_directory}")
        
        for pdf_path in pdf_files:
            parser = ClinicalPDFParser(pdf_path)
            documents = parser.parse()
            all_documents.extend(documents)
        
        return all_documents


if __name__ == "__main__":
    """Run parser to ingest PDFs from data/raw_pdfs/ directory."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from src.config import RAW_PDFS_DIR
    
    print("=" * 60)
    print("Step 1: Ingest Data - Parsing PDFs")
    print("=" * 60)
    
    try:
        documents = ClinicalPDFParser.parse_directory(RAW_PDFS_DIR)
        print(f"\n✓ Successfully parsed {len(documents)} documents")
        print(f"✓ PDFs processed from: {RAW_PDFS_DIR}")
        
        # Show summary
        unique_sources = set(d.metadata.get("source", "unknown") for d in documents)
        print(f"✓ Unique PDF files: {len(unique_sources)}")
        print(f"\nReady for chunking. Run: python -m src.ingestion.chunker")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
