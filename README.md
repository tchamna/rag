# Local RAG Comparison Dashboard

A production-ready, 100% local RAG evaluation suite that lets non-technical users compare four retrieval-augmented pipelines side-by-side on their own documents.

## Features
- **Zero Cloud Dependency**: Everything runs via local Ollama models—no API keys or internet calls once models are downloaded.
- **One-Click Setup**: `setup.bat` / `setup.sh` create a virtual environment, install dependencies, and pull the default Ollama models (`gemini-3-pro`, `llama3.1:8b`).
- **Multi-Framework Comparison**: LangChain + Chroma, LlamaIndex + FAISS, Haystack 2.x (in-memory), and a low-level FAISS “Vanilla” baseline.
- **Automated Ingestion**: Drop PDFs, DOCX, TXT, MD, or CSV files into `data/` and trigger ingestion; indexes are cached with folder hashes to avoid unnecessary rebuilds.
- **Live Streamlit Dashboard**: One question fan-out with per-method answers, response times, retrieved snippets, and RAGAS scores (faithfulness, relevancy, precision) with a winner badge and bar chart.
- **Persistent Indexes**: Stored under `indexes/{folder}_{method}/` so repeat runs are instant unless the corpus changes.

## Quick Start

### Prerequisites
1. **Python 3.11+**
2. **Ollama**: [Download here](https://ollama.com/)

### Installation

**Windows:**
Double-click `setup.bat`

**Mac/Linux:**
```bash
chmod +x setup.sh run.sh
./setup.sh
```

### Running the App

**Windows:**
Double-click `run.bat`

**Mac/Linux:**
```bash
./run.sh
```

## Usage
1. Place your PDFs, DOCX, TXT, MD, or CSV files in the `data/` folder (sub-folders supported) or drag-and-drop them into the sidebar uploader to copy them automatically.
2. Launch the app and click **Ingest / Re-index** from the sidebar to build or refresh indexes.
3. Confirm the default Ollama model (`deepseek-r1:8b`) or pick another pulled model such as `gemma3:1b`.
4. Enter a question and press **Run Comparison** to view answers, source snippets, latency, and RAGAS metrics for each method.
5. Export or screenshot the dashboard for sharing (PDF/Markdown export is on the nice-to-have list).

## Tech Stack
- **Frontend**: Streamlit
- **Backend**: Python 3.11+, LangChain, LlamaIndex, Haystack 2.x, FAISS, RAGAS
- **LLM Host**: Ollama (defaults to `deepseek-r1:8b`)
- **Embeddings**: `BAAI/bge-small-en-v1.5`
- **Indexing**: Chroma, FAISS, Haystack InMemoryDocumentStore + hashed persistence

## Project Structure
```
app.py                     # Streamlit UI
backend/
	ingestion.py             # Document loading, chunking, and index builders
	rag_manager.py           # Query adapters for each framework + evaluation glue
	evaluation.py            # RAGAS scoring helper
	utils.py                 # Shared helpers (hashing, loaders, constants)
run.(bat|sh)               # Launch the dashboard
setup.(bat|sh)             # Create venv, install deps, pull default models
requirements.txt           # Python dependencies
indexes/                   # Persisted vector stores per corpus/method
data/                      # Place your private documents here
```

## Notes
- This project uses Ollama with the `deepseek-r1:8b` model by default. You can switch to other installed models (like `gemma3:1b`) from the dropdown.
- RAGAS metrics rely on the same local LLM (`deepseek-r1:8b` by default) for evaluation; results may vary with different models.
- Haystack indexes are serialized to disk even though they originate from the in-memory document store, preserving the “in-memory” design while meeting the persistence requirement.
- Watchdog-based automatic reindexing and export features are tracked as nice-to-haves and can be added later.
