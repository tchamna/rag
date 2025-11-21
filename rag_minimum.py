import os
import csv

from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain_community.vectorstores import FAISS


# ==========
# Setup
# ==========

load_dotenv()  # Loads variables from .env into environment

# Paths
fpath = r"data\corpus_phrases_francais_nufi_phrasebook.csv"
index_path = r"data\faiss_french_nufi_phrases"

# Configuration
RETRIEVAL_K = 50  # Number of examples to retrieve for LLM translation (reduced from 100)
USE_OPENAI = False  # Set to True to use OpenAI (costs money), False for free local models
USE_OPENAI = True  # Set to True to use OpenAI (costs money), False for free local models


# ==========
# Load French–Nufi phrase pairs
# ==========

pairs = []
seen_french = set()

with open(fpath, encoding="utf-8") as f:
    reader = csv.reader(f)
    for row in reader:
        french, nufi = row[0].strip(), row[1].strip()
        if french and nufi and french not in seen_french:
            pairs.append((french, nufi))
            seen_french.add(french)

# Dictionary for direct lookups
french_to_nufi = dict(pairs)


# ==========
# Embeddings & LLM (local + free OR OpenAI)
# ==========

if USE_OPENAI:
    from langchain_openai import OpenAIEmbeddings, ChatOpenAI
    print("⚠️  Using OpenAI models (costs money)")
    embeddings = OpenAIEmbeddings()
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
else:
    print("✅ Using FREE local models")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        # If you have a GPU with CUDA installed, change to 'cuda' for faster embedding:
        # model_kwargs={'device': 'cuda'}
        model_kwargs={'device': 'cpu'}
    )
    # Fast, small local model via Ollama
    llm = Ollama(model="phi3:mini", temperature=0)


# ==========
# FAISS index: build once, then reuse
# ==========

def build_faiss_index():
    """Build FAISS index from CSV pairs and save locally."""
    docs = [
        Document(
            page_content=fr,
            metadata={
                "line_number": i + 1,
                "source": fpath,
            },
        )
        for i, (fr, _) in enumerate(pairs)
    ]

    vs = FAISS.from_documents(docs, embeddings)
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    vs.save_local(index_path)
    return vs


def load_or_build_vectorstore():
    """Load existing FAISS index if present, otherwise build it."""
    # Different index paths for OpenAI vs local embeddings (different dimensions)
    index_suffix = "_openai" if USE_OPENAI else "_local"
    index_path_full = index_path + index_suffix
    
    if os.path.isdir(index_path_full):
        print(f"Loading existing FAISS index from {index_path_full}")
        # LangChain 0.3+ needs allow_dangerous_deserialization=True
        return FAISS.load_local(
            index_path_full,
            embeddings,
            allow_dangerous_deserialization=True
        )
    else:
        print(f"Building new FAISS index at {index_path_full}")
        # Update global index_path for build function
        globals()['index_path'] = index_path_full
        return build_faiss_index()


vectorstore = load_or_build_vectorstore()


# ==========
# Translation helpers
# ==========

def translate(french_query: str):
    """Direct retrieval: find closest French sentence and return its Nufi translation."""
    docs = vectorstore.similarity_search(french_query, k=1)
    best_fr = docs[0].page_content
    return best_fr, french_to_nufi[best_fr]


def translate_top_k(french_query: str, k: int = 5):
    """Return top-k closest French sentences and their Nufi translations."""
    retrieved_docs = vectorstore.similarity_search(french_query, k=k)

    results = []
    for doc in retrieved_docs:
        best_fr = doc.page_content
        results.append({
            "french": best_fr,
            "nufi": french_to_nufi[best_fr],
            "metadata": doc.metadata,
        })

    return results


def translate_with_llm(french_query: str, k: int | None = None):
    """Use LLM to generate translation based on retrieved examples."""
    if k is None:
        k = RETRIEVAL_K

    # Retrieve top-k similar examples
    retrieved_docs = vectorstore.similarity_search(french_query, k=k)

    # Build context from retrieved examples
    context_examples = []
    for doc in retrieved_docs:
        fr = doc.page_content
        context_examples.append(f"French: {fr}\nNufi: {french_to_nufi[fr]}")

    context_str = "\n\n".join(context_examples)

    # Prompt
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are a French–Nufi translation expert. Use the provided translation examples to translate the French query into Nufi.

Translation Examples:
{context}

Instructions:
- Use the examples as reference for vocabulary and grammar patterns
- Maintain consistency with the translation style shown in examples
- If the exact phrase exists in examples, use that translation
- For new phrases, compose the translation using vocabulary and patterns from similar examples
- Only provide the Nufi translation, no explanations"""
        ),
        ("user", "Translate to Nufi: {query}"),
    ])

    chain = prompt | llm
    response = chain.invoke({
        "context": context_str,
        "query": french_query,
    })

    # Handle both Ollama (returns str) and OpenAI (returns object with .content)
    translation = response if isinstance(response, str) else response.content

    return {
        "query": french_query,
        "translation": translation,
        "retrieved_examples": len(retrieved_docs),
        "all_examples": [
            {
                "french": doc.page_content,
                "nufi": french_to_nufi[doc.page_content],
            }
            for doc in retrieved_docs
        ],
    }


# ==========
# Quick sanity check
# ==========

print(translate("Comment va ton chien ?"))
print(translate("le chien est mort?"))


# ==========
# Comparison: Direct retrieval vs LLM-enhanced
# ==========

print("=" * 80)
print("TRANSLATION COMPARISON: Direct Retrieval vs LLM-Enhanced")
print("=" * 80)

test_queries = [
    # Original queries
    "Comment va ton chien ?",
    "ta souris est bien portant?",
    "Où est la bibliothèque?",
    "Je veux manger du riz",
    
    # Additional greetings and questions
    "Bonjour, comment allez-vous?",
    "Quel est ton nom?",
    "D'où viens-tu?",
    "Comment vas-tu aujourd'hui?",
    
    # Food and eating
    "J'ai très faim",
    "Qu'est-ce que tu manges?",
    "Je veux boire de l'eau",
    "Cette nourriture est délicieuse",
    "Peux-tu cuisiner pour moi?",
    
    # Family and people
    "Où est ta mère?",
    "Comment va ta famille?",
    "J'ai trois enfants",
    "Mon père est malade",
    
    # Animals
    "Le chat dort",
    "J'ai peur des serpents",
    "Les oiseaux chantent",
    
    # Places and directions
    "Où est la maison?",
    "Je vais au marché",
    "C'est loin d'ici?",
    
    # Time and weather
    "Quelle heure est-il?",
    "Il fait chaud aujourd'hui",
    "Il pleut beaucoup",
    
    # Actions and activities
    "Je veux dormir",
    "Peux-tu m'aider?",
    "Je travaille beaucoup",
    "Arrête de parler",
    
    # Feelings and states
    "Je suis fatigué",
    "Es-tu heureux?",
    "Je suis malade",
]

comparison_results = []

for query in test_queries:
    print(f"\n{'=' * 80}")
    print(f"Query: {query}")
    print(f"{'=' * 80}")

    # Method 1: Direct retrieval
    print("\n[METHOD 1: Direct Retrieval - Top Match]")
    direct_result = translate(query)
    print(f"  Retrieved French: {direct_result[0]}")
    print(f"  Direct Translation: {direct_result[1]}")

    # Top-5 similar
    print("\n  Top 5 similar phrases:")
    top_k_results = translate_top_k(query, k=5)
    for i, r in enumerate(top_k_results, 1):
        print(f"    {i}. {r['french']} → {r['nufi']}")

    # Method 2: LLM-enhanced
    print("\n[METHOD 2: LLM-Enhanced Translation]")
    llm_result = translate_with_llm(query)
    print(f"  LLM Translation: {llm_result['translation']}")
    print(f"  Based on {llm_result['retrieved_examples']} examples")

    print(f"\n  All {len(llm_result['all_examples'])} reference examples used:")
    for i, ex in enumerate(llm_result['all_examples'], 1):
        print(f"    {i}. {ex['french']} → {ex['nufi']}")

    print("\n" + "-" * 80)

    # For CSV
    all_examples_str = " | ".join(
        [f"{ex['french']} → {ex['nufi']}" for ex in llm_result['all_examples']]
    )
    comparison_results.append({
        "Query": query,
        "Direct_Match_French": direct_result[0],
        "Direct_Translation": direct_result[1],
        "LLM_Translation": llm_result['translation'],
        "Num_Examples_Used": llm_result['retrieved_examples'],
        "All_Examples_Used": all_examples_str,
    })

# ==========
# Export comparison to CSV
# ==========

output_csv = "translation_comparison.csv"
with open(output_csv, "w", encoding="utf-8-sig", newline="") as f:
    fieldnames = [
        "Query",
        "Direct_Match_French",
        "Direct_Translation",
        "LLM_Translation",
        "Num_Examples_Used",
        "All_Examples_Used",
    ]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(comparison_results)

print(f"\n{'=' * 80}")
print(f"Comparison saved to: {output_csv}")
print(f"{'=' * 80}")
