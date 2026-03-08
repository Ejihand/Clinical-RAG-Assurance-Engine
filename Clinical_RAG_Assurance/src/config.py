"""Central configuration for the Clinical RAG Assurance System."""

import os
from pathlib import Path
from typing import Optional

# Project root directory (resolved absolute path for correct behavior when imported from sibling projects)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_PDFS_DIR = (DATA_DIR / "raw_pdfs").resolve()
VECTOR_STORE_DIR = (DATA_DIR / "vector_store").resolve()

# Ensure directories exist
RAW_PDFS_DIR.mkdir(parents=True, exist_ok=True)
VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

# API Keys
OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY")

# Note: API key validation happens at runtime in modules that need it
# This allows the config to be imported without errors during setup

# LLM Configuration
# OPTIMIZED: Using gpt-4o for maximum accuracy (upgraded from gpt-4o-mini for better metrics)
# Baseline (gpt-4o-mini): Faithfulness 57.42%, Answer Relevancy 42.06%, Context Precision 65.54%
# Target: >95% for all metrics
LLM_MODEL = "gpt-4o"  # Optimized: Maximum accuracy for 95-100% metrics
# LLM_MODEL = "gpt-4o-mini"  # Baseline: Cost-effective but lower quality (57%/42%/65% metrics)
LLM_TEMPERATURE = 0.0  # Deterministic for clinical accuracy
EMBEDDING_MODEL = "text-embedding-3-small"  # Cost-effective embeddings

# Chunking Configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Retrieval Configuration
# OPTIMIZED: Increased from 5 to 10 for better context coverage and precision
# Baseline: TOP_K = 5 resulted in 65.54% context precision
# Target: >95% context precision with TOP_K = 10
TOP_K_RETRIEVAL = 10  # Optimized: Increased from 5 for better context coverage
# TOP_K_RETRIEVAL = 5  # Baseline: Lower precision (65.54%)
BM25_K1 = 1.5
BM25_B = 0.75

# Ensemble Retriever Weights
VECTOR_WEIGHT = 0.5
BM25_WEIGHT = 0.5

# Collection name for ChromaDB
COLLECTION_NAME = "clinical_malaria_guidelines"

# Evaluation Configuration
EVALUATION_RESULTS_DIR = PROJECT_ROOT / "evaluation_results"
EVALUATION_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Ragas Configuration
# OPTIMIZED: Using gpt-4o for test generation and evaluation for consistency
RAGAS_LLM = "gpt-4o"  # Optimized: Maximum accuracy for evaluation
# RAGAS_LLM = "gpt-4o-mini"  # Baseline: Lower quality evaluation
RAGAS_EMBEDDINGS = "text-embedding-3-small"

