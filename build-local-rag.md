# Project Brief: Build a Fully Local RAG Comparison Dashboard  
**Goal**: Create a production-ready, 100% local (no cloud) RAG system that lets non-technical users compare 4 different open-source RAG methods side-by-side on their own private data.

**Target user**: Data analysts, lawyers, researchers, compliance teams — anyone who needs accurate answers from on-prem documents but cannot send data to the cloud.

**Deadline**: Working MVP in ≤ 7 days

### Core Requirements (must have)

1. **Zero cloud dependency**
   - Everything runs offline after first model download
   - No OpenAI/Anthropic/Azure/Google keys ever required

2. **One-click install & run**
   - Single `setup.bat` (Windows) + `setup.sh` (Mac/Linux)
   - Auto-downloads Ollama + default models if missing

3. **Drag-and-drop data folder**
   - User drops a folder with PDFs, DOCX, TXT, MD, CSV
   - The user should be able to browse a directory on his computer and build index from that
   - App automatically ingests and indexes

4. **Live comparison dashboard (Streamlit or Gradio)**
   - Left sidebar: upload folder / select existing index
   - Main screen: 4 columns → LangChain, LlamaIndex, Haystack, Vanilla
   - User types one question → all 4 methods answer simultaneously
   - Show side-by-side:
     - Answer text
     - Response time
     - Retrieved source snippets (clickable)
     - RAGAS scores (faithfulness, relevancy, precision)
     - Winner badge (highest combined RAGAS score)

5. **Supported RAG methods (exact implementations)**
   Use the working code from this comparison script as the base:
   https://gist.github.com/yourname/compare_local_rag.py (attach the script I gave you)

   | Method              | Vector DB | Framework     | Notes                         |
   |---------------------|-----------|---------------|-------------------------------|
   | LangChain           | Chroma    | LangChain     | Classic RetrievalQA           |
   | LlamaIndex          | FAISS     | LlamaIndex    | VectorStoreIndex              |
   | Haystack 2.x        | In-memory | Haystack      | Modern pipeline               |
   | Vanilla             | FAISS     | Raw Ollama    | Baseline (no framework tax)   |

6. **Default local models (user can change)**
   - Embedding: `BAAI/bge-small-en-v1.5` (fast & accurate)
   - LLM: `llama3.1:8b` (default), with easy dropdown for 70b, mistral, phi3, gemma2, etc.

7. **Persistent indexes**
   - Indexes saved to `./indexes/{folder_name}_{method}/`
   - Re-index only if folder changed (hash-based)

8. **Simple evaluation panel**
   - Auto-run RAGAS on every query
   - Show bar chart of scores across methods

### Nice-to-Haves (if time allows)
- Dark mode
- Export comparison as PDF/Markdown
- Multi-question batch mode
- Hybrid search (BM25 + vector)
- GPU/CPU auto-detect with warning if slow
- Support for password-protected PDFs

### Tech Stack (must use)
- Python 3.11+
- Ollama (backend)
- Streamlit or Gradio (frontend)
- The 4 frameworks already in the comparison script
- RAGAS for evaluation
- Watchdog for auto-reindex on folder changes

### Deliverables
1. `run.bat` / `run.sh` → launches the web UI
2. `README.md` with screenshots and 30-second start guide
3. Folder structure ready to zip and send to anyone with a laptop

### Reference
Base comparison script (already tested and working):
[attach or paste the full script I sent earlier]

Build this exactly as specified → you will have created the #1 open-source local RAG comparison tool in 2025.

Go.