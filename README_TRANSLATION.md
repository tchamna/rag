# French-Nufi Translation System - Minimal RAG

A lightweight RAG-based translation system specifically for French to Nufi language translation. This is a minimal, standalone version focused on translation comparison between direct retrieval and LLM-enhanced methods.

## Features

- **Dual Translation Modes:**
  - Direct retrieval: Fast lookup from parallel corpus
  - LLM-enhanced: Compositional translation using retrieved examples
  
- **Flexible Model Support:**
  - Free local models (HuggingFace + Ollama) - **Zero cost**
  - OpenAI models (GPT-4o, GPT-4o-mini) - **Paid**
  - Single toggle configuration

- **Smart Retrieval:**
  - FAISS vector store for semantic search
  - Multilingual embeddings optimized for French
  - Separate indexes for different embedding models
  - Automatic deduplication of translation pairs

- **Comprehensive Evaluation:**
  - Side-by-side comparison of both methods
  - CSV export with all retrieved examples
  - 30+ test queries across different categories

## Quick Start

### 1. Install Dependencies

```bash
# Create virtual environment
python -m venv .venv

# Activate
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# Install packages
pip install langchain-core langchain-community langchain-openai python-dotenv faiss-cpu sentence-transformers
```

### 2. Install Ollama (for free local models)

Download from [ollama.ai](https://ollama.ai)

Pull a fast model:
```bash
ollama pull phi3:mini
```

### 3. Configure Models

Edit `rag_minimum.py` (line 26):

```python
# For FREE local models (recommended)
USE_OPENAI = False

# For OpenAI (requires API key)
USE_OPENAI = True
```

### 4. Set up OpenAI API Key (if using OpenAI)

Create `.env` file:
```
OPENAI_API_KEY=your-api-key-here
```

### 5. Run Translation Comparison

```bash
python rag_minimum.py
```

## Output

The script will:
1. Load French-Nufi parallel corpus (`data/corpus_phrases_francais_nufi_phrasebook.csv`)
2. Build/load FAISS index (cached for subsequent runs)
3. Run 30+ test translations
4. Show console output with both methods
5. Export detailed comparison to `translation_comparison.csv`

## Configuration

### Adjust Retrieval Count

```python
RETRIEVAL_K = 50  # Number of examples to retrieve (default: 50)
```

### Switch Models

**Local (Free):**
```python
USE_OPENAI = False
# Uses: HuggingFace embeddings + Ollama phi3:mini
```

**OpenAI (Paid):**
```python
USE_OPENAI = True
# Uses: OpenAI embeddings + GPT-4o
```

## Data Format

Your CSV should have two columns (no headers):
```csv
French phrase,Nufi translation
Bonjour,Njèh
Comment vas-tu?,Yáá mɑ̀ lāhā?
```

## Models Used

### Free Local Setup (Recommended)
- **Embeddings:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dims)
- **LLM:** `phi3:mini` (3.8B params) via Ollama
- **Cost:** $0 (runs completely offline after initial download)

### OpenAI Setup
- **Embeddings:** `text-embedding-ada-002` (1536 dims)
- **LLM:** `gpt-4o` (configurable)
- **Cost:** ~$0.005-0.015 per translation query

## Performance

| Operation | Time |
|-----------|------|
| FAISS index build (7500+ phrases) | ~5-10s |
| Direct retrieval | <100ms |
| LLM translation (local) | 2-5s |
| LLM translation (OpenAI) | 1-3s |

## Example Results

**Query:** "Comment va ton chien ?" (How is your dog?)

**Direct Match:** "Ton chien" → `Mvʉ̄ɑ̄ ò`
- Returns closest match but incomplete

**LLM Translation:** `Mvʉ̄ɑ̄ ó mɑ̀ lāhā?`
- Composes complete question using:
  - "Comment va..." pattern from similar phrases
  - Word "mvʉ̄ɑ̄" (dog) from retrieved examples
  - Proper grammar structure

## Project Files

```
rag_minimum.py                                    # Main translation script
data/
  └── corpus_phrases_francais_nufi_phrasebook.csv # Parallel corpus (~7500 pairs)
  └── faiss_french_nufi_phrases_local/            # Local model index (auto-gen)
  └── faiss_french_nufi_phrases_openai/           # OpenAI model index (auto-gen)
translation_comparison.csv                        # Output results (auto-gen)
.env                                              # OpenAI API key (create if needed)
```

## Full RAG System

This is a minimal standalone version. For the full RAG comparison dashboard with 4 methods (LangChain, LlamaIndex, Haystack, Vanilla), see:
- `app.py` - Streamlit dashboard
- `backend/` - Full RAG implementation

## License

MIT

## Contributing

Pull requests welcome! Focus areas:
- Support for more embedding models
- Fine-tuning integration
- Additional language pairs
- Performance optimizations
