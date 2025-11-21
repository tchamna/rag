"""Test translation system with all 4 RAG methods."""

from backend.rag_manager import RAGManager

def test_translation_query():
    data_folder = "data"
    model_name = "gemma3:1b"
    
    print("=" * 80)
    print("Testing French-Nufi Translation System")
    print("=" * 80)
    
    # Test queries
    queries = [
        "Le chat",
        "Comment dit-on 'chat' en Nufi?",
        "Où est ton chat?",
    ]
    
    for query in queries:
        print(f"\n{'=' * 80}")
        print(f"QUERY: {query}")
        print('=' * 80)
        
        rag_manager = RAGManager(data_folder, model_name, enable_ragas=False)
        methods = list(RAGManager.METHODS.keys())
        
        for method in methods:
            print(f"\n--- {method} ---")
            try:
                result = rag_manager.query(method, query)
                print(f"Answer: {result['answer']}")
                print(f"Latency: {result['latency']:.2f}s")
                print(f"Sources found: {len(result['sources'])}")
                
                # Show first 3 sources
                for i, source in enumerate(result['sources'][:3], 1):
                    score = source.get('score')
                    score_str = f" (score: {score:.2f})" if score else ""
                    print(f"  {i}. {source.get('source', 'Unknown')}{score_str}")
                    # Show snippet of translation pair
                    text = source.get('text', '')[:150]
                    if text:
                        print(f"     {text}...")
                
            except Exception as e:
                print(f"Error: {e}")
        
        # Cleanup for next query
        rag_manager.cleanup()

if __name__ == "__main__":
    test_translation_query()
