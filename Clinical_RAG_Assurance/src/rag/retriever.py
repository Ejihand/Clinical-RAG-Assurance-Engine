"""Project 2.1: Hybrid Search Retriever using BM25 + Vector Search.

This module implements EnsembleRetriever combining BM25Retriever (keyword)
and Chroma (vector) search to capture specific drug names and clinical terms.
"""

from typing import List

from langchain.retrievers import BM25Retriever, EnsembleRetriever
from langchain_core.documents import Document
from langchain_chroma import Chroma

from ..config import BM25_WEIGHT, TOP_K_RETRIEVAL, VECTOR_WEIGHT


class HybridRetriever:
    """Hybrid retriever combining BM25 (keyword) and vector (semantic) search.
    
    This is a key differentiator for clinical RAG systems, as it captures:
    - Exact matches (BM25): Drug names, medical terms, dosages
    - Semantic matches (Vector): Related concepts, synonyms, context
    """
    
    def __init__(
        self,
        vector_store: Chroma,
        documents: List[Document],
        top_k: int = TOP_K_RETRIEVAL,
        vector_weight: float = VECTOR_WEIGHT,
        bm25_weight: float = BM25_WEIGHT,
    ):
        """Initialize the hybrid retriever.
        
        Args:
            vector_store: Chroma vector store for semantic search
            documents: List of documents to build BM25 index from
            top_k: Number of documents to retrieve
            vector_weight: Weight for vector retriever in ensemble (default 0.5)
            bm25_weight: Weight for BM25 retriever in ensemble (default 0.5)
        """
        if not documents:
            raise ValueError("Documents list cannot be empty for BM25 retriever")
        
        self.top_k = top_k
        self.vector_store = vector_store
        
        # Initialize BM25 retriever
        self.bm25_retriever = BM25Retriever.from_documents(documents)
        self.bm25_retriever.k = top_k
        
        # Initialize vector retriever from Chroma
        self.vector_retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": top_k},
        )
        
        # Create ensemble retriever
        self.ensemble_retriever = EnsembleRetriever(
            retrievers=[self.bm25_retriever, self.vector_retriever],
            weights=[bm25_weight, vector_weight],
        )
    
    def retrieve(self, query: str) -> List[Document]:
        """Retrieve relevant documents for a query using hybrid search.
        
        Args:
            query: User query string
            
        Returns:
            List of relevant Document objects
        """
        return self.ensemble_retriever.invoke(query)
    
    def get_relevant_documents(self, query: str) -> List[Document]:
        """Alias for retrieve() for LangChain compatibility.
        
        Args:
            query: User query string
            
        Returns:
            List of relevant Document objects
        """
        return self.retrieve(query)

