# Clinical RAG Assurance System

A Production-Grade Retrieval-Augmented Generation System for Clinical Decision Support

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-0.2+-green.svg)](https://www.langchain.com/)
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o-purple.svg)](https://openai.com/)
[![Ragas](https://img.shields.io/badge/Ragas-Evaluation-orange.svg)](https://docs.ragas.io/)
[![License](https://img.shields.io/badge/License-Educational-lightgrey.svg)](LICENSE)

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Performance Metrics](#performance-metrics)
- [Architecture](#architecture)
- [Quick Start](#quick-start)
- [Technical Stack](#technical-stack)
- [Evaluation Framework](#evaluation-framework)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [Safety and Ethics](#safety-and-ethics)
- [License](#license)

---

## Overview

This repository implements a production-grade Clinical RAG (Retrieval-Augmented Generation) system for clinical decision support. The system provides:

- **Hybrid Search Architecture**: BM25 keyword search combined with semantic vector search via EnsembleRetriever
- **Automated Evaluation**: Ragas-based evaluation with Faithfulness, Answer Relevancy, and Context Precision metrics
- **Clinical Safety**: Context-grounded responses with explicit source attribution and zero-tolerance for hallucinations
- **Production Readiness**: Modular architecture, persistent storage, error handling, and scalable design

Built on WHO Malaria Guidelines as reference material.

---

## Key Features

**Hybrid Search Architecture**
- Dual retrieval (BM25 + Vector search) with 50/50 weighting
- Tuned for medical terminology, drug names, and dosage information

**Faithfulness Guarantee**
- Context-only responses with strict prompt enforcement
- Temperature 0.0 for reproducible outputs
- Explicit uncertainty handling when information is unavailable

**Evaluation Framework**
- Synthetic test set generation via Ragas TestsetGenerator
- Multi-metric assessment (Faithfulness, Answer Relevancy, Context Precision)
- Documented improvement from 57% to 87.5% faithfulness through optimization

**Production Infrastructure**
- Persistent ChromaDB vector store
- Modular design with full type hints
- Streamlit-based chat interface

---

## Performance Metrics

| Metric | Baseline | Optimized | Improvement |
|--------|----------|-----------|-------------|
| Faithfulness | 57.42% | 87.50% | +30.08% |
| Answer Relevancy | 42.06% | 58.02% | +15.96% |
| Context Precision | 65.54% | 79.65% | +14.11% |

Optimizations: Model upgrade (gpt-4o-mini to gpt-4o), TOP_K increased from 5 to 10, prompt refinement.

See `evaluation_results/BASELINE_METRICS.md` for details.

---

## Architecture

### System Pipeline

```
Clinical PDFs
    |
[1] PDF Parser (PyMuPDF)
    |
[2] Semantic Chunker (RecursiveCharacterTextSplitter)
    |
[3] Vector Embeddings (OpenAI text-embedding-3-small)
    |
[4] Hybrid Retrieval (BM25 + Vector Search)
    |
[5] Context-Aware Generation (GPT-4o)
    |
Clinical Response with Source Attribution
```

### Core Components

- **Ingestion**: PDF parsing, semantic chunking, ChromaDB vector store management
- **RAG**: Hybrid retriever, context-aware generator, source attribution
- **Evaluation**: Synthetic test generation, Ragas metrics, performance reporting

---

## Quick Start

### Prerequisites

- Python 3.9+
- OpenAI API key
- Clinical guideline PDFs (e.g., WHO Malaria Guidelines)

### Installation

```bash
git clone <repository-url>
cd Clinical_RAG_Assurance

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# Edit .env and add OPENAI_API_KEY

# Place PDFs in data/raw_pdfs/
```

### Running the System

```bash
python -m src.ingestion.parser
python -m src.ingestion.chunker
python -m src.ingestion.vector_store

# Optional: evaluation
python -m src.evaluation.generator
python -m src.evaluation.metrics

streamlit run src/app.py
```

---

## Technical Stack

| Category | Technology |
|----------|------------|
| Framework | LangChain 0.2+ |
| Vector Database | ChromaDB |
| LLM | OpenAI GPT-4o |
| Embeddings | OpenAI text-embedding-3-small |
| Retrieval | Hybrid (BM25 + Vector) |
| Evaluation | Ragas |
| UI | Streamlit |
| PDF Processing | PyMuPDF |
| Language | Python 3.9+ |

---

## Evaluation Framework

Metrics (Ragas):

1. **Faithfulness (87.50%)** – Grounding of answers in context
2. **Answer Relevancy (58.02%)** – Relevance to the question
3. **Context Precision (79.65%)** – Precision of retrieved documents

---

## Project Structure

```
Clinical_RAG_Assurance/
├── .env.example
├── requirements.txt
├── README.md
├── data/
│   ├── raw_pdfs/
│   └── vector_store/
├── evaluation_results/
│   ├── test_set.csv
│   ├── evaluation_results.csv
│   └── BASELINE_METRICS.md
└── src/
    ├── config.py
    ├── ingestion/
    │   ├── parser.py
    │   ├── chunker.py
    │   └── vector_store.py
    ├── rag/
    │   ├── retriever.py
    │   └── generator.py
    ├── evaluation/
    │   ├── generator.py
    │   └── metrics.py
    └── app.py
```

---

## Configuration

Key parameters in `src/config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| LLM_MODEL | gpt-4o | Generation model |
| EMBEDDING_MODEL | text-embedding-3-small | Embedding model |
| TOP_K_RETRIEVAL | 10 | Documents to retrieve |
| CHUNK_SIZE | 1000 | Chunk size (characters) |
| CHUNK_OVERLAP | 200 | Chunk overlap (characters) |

---

## Safety and Ethics

This system is for demonstration and research. For clinical use:

- Verify responses against authoritative sources
- Do not rely solely on AI-generated medical advice
- Consult healthcare professionals for patient care decisions
- Follow applicable regulatory requirements (e.g., HIPAA, FDA)

The system uses context-only responses, explicit uncertainty handling, source attribution, and deterministic outputs.

---

## License

Educational and demonstration purposes.
