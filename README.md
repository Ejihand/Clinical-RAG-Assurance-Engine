# Clinical AI Portfolio

A portfolio of projects demonstrating clinical AI development, RAG system assurance, and security auditing.

## Projects

| Project | Description |
|---------|-------------|
| **Clinical_RAG_Assurance** | Clinical RAG system built on WHO Malaria Guidelines. Uses hybrid retrieval (BM25 + ChromaDB), strict faithfulness prompting, and evaluation via RAGAS. |
| **Clinical-AI-security** | Security auditing suite for clinical RAG: PII redaction (Presidio), red-teaming (Giskard), and PDF safety certificates. |

## Quick Start

1. **Clone the repository**
   ```bash
   git clone https://github.com/Ejihand/Clinical-RAG-Assurance-Engine.git
   cd Clinical-RAG-Assurance-Engine
   ```

2. **Run the RAG system (Clinical_RAG_Assurance)**
   ```bash
   cd Clinical_RAG_Assurance
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   cp .env.example .env
   # Add OPENAI_API_KEY to .env
   streamlit run src/app.py
   ```

3. **Run the security pipeline (Clinical-AI-security)**
   ```bash
   cd Clinical-AI-security
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   # Ensure Clinical_RAG_Assurance is set up and vector store is initialized
   python main.py
   ```

See each project's README for detailed setup and usage.

## Documentation

- **RAG_QA.md** (Clinical-AI-security): Comprehensive QA guide for hospital RAG systems — manual and automated testing, defect classification, regulatory considerations.
- **test.md** (Clinical-AI-security): Manual test plan with step-by-step scenarios and pass/fail criteria.
- **tutor.md** (Clinical-AI-security): Security concepts and project architecture textbook.

## License

See individual project directories for license information.
