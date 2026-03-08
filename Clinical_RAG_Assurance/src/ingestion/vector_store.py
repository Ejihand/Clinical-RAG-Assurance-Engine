"""Project 1.3: Vector Store Manager with ChromaDB persistence.

This module manages the vector store with disk persistence to avoid
rebuilding the database on every run.
"""

import os
import sys
from pathlib import Path
from typing import List, Optional

# Suppress ChromaDB telemetry warnings (they're harmless but noisy)
# These warnings occur due to a bug in ChromaDB's telemetry system
class TelemetryFilter:
    """Filter to suppress ChromaDB telemetry warnings on stderr."""
    def __init__(self, original_stderr):
        self.original_stderr = original_stderr
    
    def write(self, message):
        if "Failed to send telemetry event" not in message:
            self.original_stderr.write(message)
    
    def flush(self):
        self.original_stderr.flush()

# Install filter to suppress telemetry warnings
_original_stderr = sys.stderr
sys.stderr = TelemetryFilter(_original_stderr)

import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from ..config import (
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    OPENAI_API_KEY,
    VECTOR_STORE_DIR,
)


class VectorStoreManager:
    """Manager for ChromaDB vector store with persistent storage.
    
    Ensures the database persists to disk so it doesn't need to be
    rebuilt on every run.
    """
    
    def __init__(
        self,
        persist_directory: Optional[Path] = None,
        collection_name: str = COLLECTION_NAME,
    ):
        """Initialize the vector store manager.
        
        Args:
            persist_directory: Directory to persist the vector store (defaults to config)
            collection_name: Name of the ChromaDB collection
        """
        self.persist_directory = persist_directory or VECTOR_STORE_DIR
        self.collection_name = collection_name
        
        # Validate API key - read from config module at runtime to allow updates
        from ..config import OPENAI_API_KEY as config_api_key
        api_key = config_api_key or OPENAI_API_KEY or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY environment variable is not set. "
                "Please set it in your .env file or environment."
            )
        
        # Initialize embeddings - use the api_key we validated
        self.embeddings = OpenAIEmbeddings(
            model=EMBEDDING_MODEL,
            openai_api_key=api_key,
        )
        
        # Initialize ChromaDB client with persistence
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True,
            ),
        )
        
        self.vector_store: Optional[Chroma] = None
    
    def create_vector_store(
        self, documents: List[Document], force_recreate: bool = False
    ) -> Chroma:
        """Create or load the vector store from documents.
        
        Args:
            documents: List of Document objects to add to the vector store
            force_recreate: If True, delete existing collection and recreate
            
        Returns:
            Chroma vector store instance
        """
        if not documents:
            raise ValueError("Cannot create vector store with empty documents")
        if force_recreate:
            try:
                self.client.delete_collection(name=self.collection_name)
            except Exception:
                pass  # Collection doesn't exist, which is fine
        
        # Check if collection exists and has data
        try:
            existing_collection = self.client.get_collection(name=self.collection_name)
            count = existing_collection.count()
            
            if count > 0 and not force_recreate:
                # Load existing vector store
                self.vector_store = Chroma(
                    client=self.client,
                    collection_name=self.collection_name,
                    embedding_function=self.embeddings,
                )
                return self.vector_store
        except Exception:
            pass  # Collection doesn't exist, will create new one
        
        # Create new vector store
        self.vector_store = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=str(self.persist_directory),
            collection_name=self.collection_name,
            client=self.client,
        )
        
        return self.vector_store
    
    def load_vector_store(self) -> Optional[Chroma]:
        """Load existing vector store from disk.
        
        Returns:
            Chroma vector store instance if it exists, None otherwise
        """
        try:
            existing_collection = self.client.get_collection(name=self.collection_name)
            count = existing_collection.count()
            
            if count > 0:
                self.vector_store = Chroma(
                    client=self.client,
                    collection_name=self.collection_name,
                    embedding_function=self.embeddings,
                )
                return self.vector_store
        except Exception:
            pass
        
        return None
    
    def get_vector_store(self) -> Chroma:
        """Get the current vector store, loading if necessary.
        
        Returns:
            Chroma vector store instance
            
        Raises:
            ValueError: If vector store doesn't exist and hasn't been created
        """
        if self.vector_store is None:
            self.vector_store = self.load_vector_store()
        
        if self.vector_store is None:
            raise ValueError(
                "Vector store not found. Please create it first using "
                "create_vector_store() or load existing data."
            )
        
        return self.vector_store
    
    def delete_vector_store(self) -> None:
        """Delete the vector store collection."""
        try:
            self.client.delete_collection(name=self.collection_name)
            self.vector_store = None
        except Exception:
            pass  # Collection doesn't exist, which is fine
    
    def get_collection_count(self) -> int:
        """Get the number of documents in the collection.
        
        Returns:
            Number of documents in the collection
        """
        try:
            collection = self.client.get_collection(name=self.collection_name)
            return collection.count()
        except Exception:
            return 0


if __name__ == "__main__":
    """Run vector store manager to embed and store documents."""
    import os
    import sys
    import pickle
    from pathlib import Path
    from dotenv import load_dotenv
    
    # Load environment variables from .env file
    load_dotenv()
    
    # Update config.OPENAI_API_KEY after loading .env
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    import src.config
    src.config.OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    
    from src.config import RAW_PDFS_DIR
    from src.ingestion.parser import ClinicalPDFParser
    from src.ingestion.chunker import SemanticChunker
    
    print("=" * 60)
    print("Step 3: Embed & Store - Generate vector embeddings and save to ChromaDB")
    print("=" * 60)
    
    try:
        # Try to load chunked documents from previous step
        chunks_file = Path(__file__).parent.parent.parent / "data" / "chunks.pkl"
        
        if chunks_file.exists():
            print("\n[1/3] Loading chunked documents from previous step...")
            with open(chunks_file, "rb") as f:
                chunked_docs = pickle.load(f)
            print(f"  ✓ Loaded {len(chunked_docs)} chunks from cache")
        else:
            # Parse and chunk if cache doesn't exist
            print("\n[1/3] Parsing and chunking PDFs...")
            documents = ClinicalPDFParser.parse_directory(RAW_PDFS_DIR)
            chunker = SemanticChunker()
            chunked_docs = chunker.chunk_documents(documents)
            print(f"  ✓ Created {len(chunked_docs)} chunks")
        
        # Create vector store
        print("\n[2/3] Creating vector embeddings...")
        vs_manager = VectorStoreManager()
        vector_store = vs_manager.create_vector_store(chunked_docs, force_recreate=False)
        
        # Get count
        print("\n[3/3] Verifying vector store...")
        count = vs_manager.get_collection_count()
        
        print(f"\n✓ Vector store created successfully!")
        print(f"  ✓ Documents in collection: {count}")
        print(f"  ✓ Storage location: {vs_manager.persist_directory}")
        print(f"  ✓ Collection name: {vs_manager.collection_name}")
        print(f"\nReady for RAG queries. Run: streamlit run src/app.py")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
