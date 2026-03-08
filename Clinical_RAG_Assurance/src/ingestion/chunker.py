"""Project 1.2: Semantic Chunker using RecursiveCharacterTextSplitter.

This module splits documents into semantically meaningful chunks
with appropriate overlap to preserve context across boundaries.
"""

from typing import List, Optional

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class SemanticChunker:
    """Semantic chunker for clinical documents with overlap preservation.
    
    Uses RecursiveCharacterTextSplitter which intelligently splits
    on paragraph, sentence, and word boundaries while maintaining
    context through overlapping chunks.
    """
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: Optional[List[str]] = None,
    ):
        """Initialize the chunker.
        
        Args:
            chunk_size: Maximum size of each chunk in characters
            chunk_overlap: Number of characters to overlap between chunks
            separators: Custom separators for splitting (defaults to standard set)
        """
        # Default separators optimized for clinical documents
        if separators is None:
            separators = [
                "\n\n\n",  # Major section breaks
                "\n\n",    # Paragraph breaks
                "\n",      # Line breaks
                ". ",      # Sentence endings
                " ",       # Word boundaries
                "",        # Character boundaries (fallback)
            ]
        
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators,
            length_function=len,
            is_separator_regex=False,
        )
    
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks.
        
        Args:
            documents: List of Document objects to chunk
            
        Returns:
            List of chunked Document objects with preserved metadata
        """
        if not documents:
            return []
        
        chunked_docs = self.splitter.split_documents(documents)
        
        # Add chunk metadata for traceability
        for idx, chunk in enumerate(chunked_docs):
            chunk.metadata["chunk_id"] = idx
            if "source" not in chunk.metadata:
                chunk.metadata["source"] = "unknown"
        
        return chunked_docs
    
    def chunk_text(self, text: str, metadata: Optional[dict] = None) -> List[Document]:
        """Split a single text string into chunks.
        
        Args:
            text: Text string to chunk
            metadata: Optional metadata to attach to all chunks
            
        Returns:
            List of chunked Document objects
        """
        if metadata is None:
            metadata = {}
        
        doc = Document(page_content=text, metadata=metadata)
        return self.chunk_documents([doc])


if __name__ == "__main__":
    """Run chunker to split documents into semantic chunks."""
    import sys
    import pickle
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from src.config import RAW_PDFS_DIR, CHUNK_SIZE, CHUNK_OVERLAP
    from src.ingestion.parser import ClinicalPDFParser
    
    print("=" * 60)
    print("Step 2: Chunk Documents - Creating semantic chunks")
    print("=" * 60)
    
    try:
        # Parse documents
        print("\n[1/2] Parsing PDFs...")
        documents = ClinicalPDFParser.parse_directory(RAW_PDFS_DIR)
        print(f"  ✓ Parsed {len(documents)} documents")
        
        # Chunk documents
        print("\n[2/2] Chunking documents...")
        chunker = SemanticChunker(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        chunked_docs = chunker.chunk_documents(documents)
        
        # Save chunked documents for next step (optional, for vector_store.py)
        chunks_file = Path(__file__).parent.parent.parent / "data" / "chunks.pkl"
        chunks_file.parent.mkdir(parents=True, exist_ok=True)
        with open(chunks_file, "wb") as f:
            pickle.dump(chunked_docs, f)
        
        print(f"  ✓ Created {len(chunked_docs)} chunks")
        print(f"  ✓ Average chunk size: {sum(len(d.page_content) for d in chunked_docs) / len(chunked_docs):.0f} chars")
        print(f"  ✓ Chunked documents saved to: {chunks_file}")
        print(f"\nReady for embedding. Run: python -m src.ingestion.vector_store")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
