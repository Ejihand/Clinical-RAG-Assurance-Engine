"""Capstone: Streamlit Chat App for Clinical RAG System.

Clean UI with sidebar for settings, displaying questions, answers,
and source documents for transparency.
"""

import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Load environment variables FIRST, before any imports that need API keys
load_dotenv()

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import config and update API key after loading .env
import src.config
import os
src.config.OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

from src.config import RAW_PDFS_DIR, VECTOR_STORE_DIR
from src.ingestion import ClinicalPDFParser, SemanticChunker, VectorStoreManager
from src.rag import ClinicalRAGGenerator, HybridRetriever

# Page config
st.set_page_config(
    page_title="Clinical RAG Assurance System",
    page_icon="🏥",
    layout="wide",
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_store_initialized" not in st.session_state:
    st.session_state.vector_store_initialized = False

if "rag_generator" not in st.session_state:
    st.session_state.rag_generator = None

if "documents" not in st.session_state:
    st.session_state.documents = None


def initialize_vector_store(force_recreate: bool = False) -> tuple:
    """Initialize vector store and RAG components.
    
    Args:
        force_recreate: Whether to force recreation of vector store
        
    Returns:
        Tuple of (success, message)
    """
    try:
        with st.spinner("Loading vector store..."):
            # Initialize vector store manager
            vs_manager = VectorStoreManager()
            
            # Try to load existing vector store
            vector_store = vs_manager.load_vector_store()
            
            if vector_store is None or force_recreate:
                # Need to parse and index documents
                st.info("Vector store not found. Parsing PDFs and creating index...")
                
                # Parse PDFs (parse_directory is a static method)
                documents = ClinicalPDFParser.parse_directory(RAW_PDFS_DIR)
                
                if not documents:
                    return False, "No PDF documents found. Please add PDFs to data/raw_pdfs/"
                
                # Chunk documents
                chunker = SemanticChunker()
                chunked_docs = chunker.chunk_documents(documents)
                
                # Create vector store
                vector_store = vs_manager.create_vector_store(
                    chunked_docs, force_recreate=force_recreate
                )
                
                st.session_state.documents = chunked_docs
            else:
                # Load documents for BM25 (we need them for hybrid retriever)
                # For simplicity, we'll parse them again if needed
                # In production, you might want to persist the document list
                documents = ClinicalPDFParser.parse_directory(RAW_PDFS_DIR)
                chunker = SemanticChunker()
                chunked_docs = chunker.chunk_documents(documents)
                st.session_state.documents = chunked_docs
            
            # Create hybrid retriever
            retriever = HybridRetriever(
                vector_store=vector_store,
                documents=st.session_state.documents,
            )
            
            # Create RAG generator
            rag_generator = ClinicalRAGGenerator(retriever=retriever)
            
            st.session_state.rag_generator = rag_generator
            st.session_state.vector_store_initialized = True
            
            return True, "Vector store initialized successfully!"
    
    except Exception as e:
        return False, f"Error initializing vector store: {str(e)}"


# Sidebar
with st.sidebar:
    st.title("⚙️ Settings")
    
    st.subheader("Vector Store Management")
    
    if st.button("Initialize Vector Store", type="primary"):
        success, message = initialize_vector_store(force_recreate=False)
        if success:
            st.success(message)
        else:
            st.error(message)
    
    if st.button("Rebuild Vector Store", type="secondary"):
        success, message = initialize_vector_store(force_recreate=True)
        if success:
            st.success(message)
        else:
            st.error(message)
    
    st.divider()
    
    st.subheader("About")
    st.info(
        "This Clinical RAG system is grounded in WHO Malaria Guidelines. "
        "It uses hybrid search (BM25 + Vector) for accurate retrieval and "
        "strict prompts for maximum faithfulness."
    )
    
    st.subheader("Information")
    st.write(f"**PDF Directory:** `{RAW_PDFS_DIR}`")
    st.write(f"**Vector Store:** `{VECTOR_STORE_DIR}`")
    
    if st.session_state.vector_store_initialized:
        st.success("✅ System Ready")
    else:
        st.warning("⚠️ Please initialize vector store")


# Main interface
st.title("🏥 Clinical RAG Assurance System")
st.caption("WHO Malaria Guidelines - Automated Assurance (100% Faithfulness)")

# Check if system is initialized
if not st.session_state.vector_store_initialized:
    st.warning(
        "⚠️ Please initialize the vector store using the sidebar before asking questions."
    )
    st.stop()

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Show source documents if available
        if message["role"] == "assistant" and "sources" in message:
            with st.expander("📄 Source Documents"):
                for i, source in enumerate(message["sources"], 1):
                    st.markdown(f"**Source {i}:**")
                    st.text(source[:500] + "..." if len(source) > 500 else source)
                    st.divider()

# Chat input
if prompt := st.chat_input("Ask a question about WHO Malaria Guidelines..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Searching guidelines and generating response..."):
            try:
                # Get answer and source documents
                answer, source_docs = st.session_state.rag_generator.generate_with_context(
                    prompt
                )
                
                st.markdown(answer)
                
                # Display source documents
                if source_docs:
                    with st.expander("📄 Source Documents", expanded=False):
                        for i, doc in enumerate(source_docs[:3], 1):  # Show top 3
                            st.markdown(f"**Source {i}:**")
                            content = doc.page_content if hasattr(doc, 'page_content') else str(doc)
                            st.text(content[:500] + "..." if len(content) > 500 else content)
                            if hasattr(doc, 'metadata'):
                                st.caption(f"Source: {doc.metadata.get('source', 'Unknown')}")
                            st.divider()
                    
                    # Store sources as text for history
                    source_texts = [
                        doc.page_content if hasattr(doc, 'page_content') else str(doc)
                        for doc in source_docs[:3]
                    ]
                else:
                    source_texts = []
                
                # Add assistant message to history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": source_texts,
                })
            
            except Exception as e:
                error_msg = f"Error generating response: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg,
                })

