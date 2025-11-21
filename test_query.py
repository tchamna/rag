"""Test query execution across all RAG methods."""
from backend.rag_manager import RAGManager
import json

def test_query():
    mgr = RAGManager('data', 'gemini-3-pro')
    question = "What are the four retrieval methods supported?"
    
    print("Testing query execution across all RAG methods...")
    print(f"Question: {question}\n")
    
    methods = ['langchain', 'llamaindex', 'haystack', 'vanilla']
    
    for method in methods:
        print(f"\n{'='*60}")
        print(f"Testing {method.upper()}")
        print('='*60)
        
        try:
            result = mgr.query(method, question)
            
            print(f"\nAnswer: {result['answer'][:300]}...")
            print(f"\nSources: {len(result['sources'])} documents")
            print(f"Latency: {result['latency']:.2f}s")
            
            if result['metrics']:
                print(f"\nRAGAS Metrics:")
                for metric, value in result['metrics'].items():
                    print(f"  - {metric}: {value:.4f}")
            else:
                print("\nNo RAGAS metrics available")
                
        except Exception as e:
            print(f"ERROR: {str(e)}")
    
    print("\n" + "="*60)
    print("Query testing completed!")
    print("="*60)

if __name__ == '__main__':
    test_query()
