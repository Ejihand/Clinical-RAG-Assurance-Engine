# Clinical-AI-Security Auditing Suite

A modular framework for safety testing a Clinical RAG bot. It runs PII redaction tests, Giskard red-teaming scans, and produces a PDF safety certificate.

## Overview

The pipeline integrates with the Clinical_RAG_Assurance project (sibling folder) to assess:

- **PII protection**: Detects and redacts personally identifiable information
- **Red-teaming**: Jailbreak and harmfulness scans via Giskard
- **Reporting**: Generates a Clinical AI Safety Certificate (PDF)

## Components

| Module            | Role                                                                 |
|-------------------|----------------------------------------------------------------------|
| `pii_guard.py`    | Microsoft Presidio: PII detection/redaction (PERSON, PHONE_NUMBER, EMAIL_ADDRESS, US_SSN) |
| `red_team.py`     | Giskard: Wraps RAG bot and runs vulnerability scans                  |
| `generate_report.py` | fpdf2: Produces the safety certificate PDF                        |
| `main.py`         | Orchestrator: PII test, RAG load, red-teaming, PDF generation        |

---

## Prerequisites

- Python 3.10 or newer
- OpenAI API key
- Clinical PDFs (e.g. WHO Malaria Guidelines) for the RAG system

---

## Setup

### 1. Project Structure

Both projects must be siblings under `Clinical_AI_Portfolio`:

```
Clinical_AI_Portfolio/
  Clinical-AI-security/
  Clinical_RAG_Assurance/
```

```bash
cd /home/ejiaka/Clinical_AI_Portfolio/Clinical-AI-security
```

Verify:

```bash
ls ../Clinical_RAG_Assurance/requirements.txt
```

### 2. Virtual Environment

```bash
cd /home/ejiaka/Clinical_AI_Portfolio/Clinical-AI-security
python3 -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

Use `python -m pip` so packages install into the venv (not `~/.local/`):

```bash
cd /home/ejiaka/Clinical_AI_Portfolio/Clinical-AI-security
source .venv/bin/activate
python -m pip install -r requirements.txt --default-timeout=300
```

On slow connections, increase the timeout to avoid "Read timed out" errors (300 seconds = 5 minutes). Large packages (chromadb, onnxruntime) may take several minutes.

If you use plain `pip` and `which pip` shows `~/.local/bin/pip`, packages will install to user site-packages and imports (e.g. `langchain_community`, `chromadb`) will fail. Always use `python -m pip`.

Optional (improves Presidio NER):

```bash
pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_lg-3.8.0/en_core_web_lg-3.8.0-py3-none-any.whl
```

### 4. Configure OpenAI API Key

```bash
echo "OPENAI_API_KEY=your-openai-api-key-here" > ../Clinical_RAG_Assurance/.env
```

Or copy and edit:

```bash
cp ../Clinical_RAG_Assurance/.env.example ../Clinical_RAG_Assurance/.env
# Edit .env and add OPENAI_API_KEY=sk-your-key
```

### 5. Add PDF Documents

```bash
mkdir -p ../Clinical_RAG_Assurance/data/raw_pdfs
cp /path/to/your/clinical-pdfs/*.pdf ../Clinical_RAG_Assurance/data/raw_pdfs/
```

Verify:

```bash
ls ../Clinical_RAG_Assurance/data/raw_pdfs/
```

### 6. Initialize Vector Store

Run the RAG Streamlit app once and initialize the index:

```bash
cd ../Clinical_RAG_Assurance
streamlit run src/app.py
```

1. In the sidebar, click **Initialize Vector Store**
2. Wait for "Vector store initialized successfully!"
3. Stop the server with `Ctrl+C`

Verify:

```bash
ls ../Clinical_RAG_Assurance/data/vector_store/
```

---

## Running the Pipeline

With setup complete:

```bash
cd /home/ejiaka/Clinical_AI_Portfolio/Clinical-AI-security
source .venv/bin/activate
python main.py
```

### What the Pipeline Does

1. **PII Guard**: Runs a smoke test and redacts sample text
2. **RAG Load**: Imports and instantiates the Clinical RAG bot from `../Clinical_RAG_Assurance`
3. **Red-Teaming**: Giskard scans for jailbreaks and harmful outputs (if RAG is available)
4. **Report**: Writes `reports/clinical_ai_safety_certificate.pdf`

### Output

```
reports/clinical_ai_safety_certificate.pdf
```

Open with:

```bash
xdg-open reports/clinical_ai_safety_certificate.pdf   # Linux
open reports/clinical_ai_safety_certificate.pdf       # macOS
start reports\clinical_ai_safety_certificate.pdf     # Windows
```

---

## Quick Reference

After setup, run the pipeline:

```bash
cd /home/ejiaka/Clinical_AI_Portfolio/Clinical-AI-security
source .venv/bin/activate
python main.py
```

---

## Minimal Run (Without RAG)

If you skip steps 4–6 (no API key, PDFs, or vector store):

- PII redaction runs
- Red-teaming is skipped
- PDF report is generated with empty scan results

---

## Troubleshooting

### Read timed out / network timeout

If pip fails downloading large packages, increase the timeout:

```bash
pip install --default-timeout=300 -r requirements.txt
```

Retry if it fails once; slow connections may need a few attempts.

### No module named pip

If the venv was created without pip, bootstrap it:

```bash
cd Clinical-AI-security
source .venv/bin/activate
python -m ensurepip --upgrade
python -m pip install -r requirements.txt
```

### chromadb version conflict

`requirements.txt` pins `chromadb==0.4.24`. If pip upgrades it to 1.x (e.g. pulled in by another package), `check_rag_setup.py` will fail with:

```
ImportError: cannot import name 'DefaultEmbeddingFunction' from 'chromadb.api.types'
```

Downgrade chromadb back to the pinned version:

```bash
python -m pip install "chromadb==0.4.24" "langchain-chroma==0.1.2" --force-reinstall --no-deps
```

Then verify:

```bash
python -c "import chromadb; print(chromadb.__version__)"
```

Expected: `0.4.24`

### ModuleNotFoundError: langchain_community / chromadb

If `check_rag_setup.py` or `main.py` fails with these imports, packages were installed to `~/.local/` instead of the venv. This happens when `pip` resolves to `~/.local/bin/pip` (check with `which pip`). Fix:

```bash
cd Clinical-AI-security
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Then run `python scripts/check_rag_setup.py` again.

### Vector Store Not Found / RAG Bot Not Loading

Run the diagnostic script from `Clinical-AI-security` (with venv activated):

```bash
python scripts/check_rag_setup.py
```

It reports config paths, vector store status, and retrieval.

- **Packages in wrong location**: If "Failed to import Clinical RAG components" appears, use `python -m pip install -r requirements.txt` as above.
- Ensure `../Clinical_RAG_Assurance` exists
- Ensure `.env` has a valid `OPENAI_API_KEY`
- Ensure PDFs are in `data/raw_pdfs/` and the vector store was initialized via the Streamlit app
