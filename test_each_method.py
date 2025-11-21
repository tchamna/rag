"""Test each RAG method individually to identify corruption."""
from backend.rag_manager import RAGManager
import traceback

print("Testing each RAG method individually...")
print("=" * 60)

mgr = RAGManager('data', 'deepseek-r1:8b')
question = "What are the four retrieval methods?"

methods = ['LangChain', 'LlamaIndex', 'Haystack', 'Vanilla']

for method in methods:
    print(f"\n{'='*60}")
    print(f"Testing {method}")
    print('='*60)
    
    try:
        result = mgr.query(method, question)
        print(f"✅ SUCCESS")
        print(f"   Answer: {result['answer'][:150]}...")
        print(f"   Latency: {result['latency']:.2f}s")
        print(f"   Sources: {len(result['sources'])}")
    except Exception as e:
        print(f"❌ FAILED: {str(e)}")
        print("\nFull traceback:")
        traceback.print_exc()

print("\n" + "="*60)
print("Testing complete")
print("="*60)
