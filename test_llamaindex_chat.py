"""Quick test: LlamaIndex only with 'Le chat' query."""

from backend.rag_manager import RAGManager

def test_llamaindex_chat():
    data_folder = "data"
    model_name = "gemma3:1b"
    query = "Le chat"
    
    print("=" * 80)
    print(f"Testing LlamaIndex with query: '{query}'")
    print("=" * 80)
    
    rag_manager = RAGManager(data_folder, model_name, enable_ragas=False)
    
    try:
        result = rag_manager.query("LlamaIndex", query)
        
        print(f"\nAnswer: {result['answer']}")
        print(f"\nLatency: {result['latency']:.2f}s")
        print(f"\nRetrieved {len(result['sources'])} translation pairs:\n")
        
        # Show all sources with scores
        for i, source in enumerate(result['sources'], 1):
            score = source.get('score')
            score_str = f"(score: {score:.2f})" if score else ""
            print(f"{i}. {score_str}")
            
            # Show the translation pair
            text = source.get('text', '')
            if text:
                # Show full text if it's short, otherwise truncate
                if len(text) < 200:
                    print(f"   {text}")
                else:
                    print(f"   {text[:200]}...")
            print()
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_llamaindex_chat()
