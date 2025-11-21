"""Simple test to verify basic RAG functionality without requiring Ollama."""
from backend.rag_manager import RAGManager
import json

def test_basic_retrieval():
    """Test that we can retrieve contexts without needing LLM."""
    print("Testing basic retrieval functionality...")
    print("Note: This test skips LLM answer generation and RAGAS scoring\n")
    
    mgr = RAGManager('data', 'gemini-3-pro')
    question = "What are the four retrieval methods supported?"
    
    methods = ['langchain', 'llamaindex', 'haystack', 'vanilla']
    
    for method in methods:
        print(f"\n{'='*60}")
        print(f"Testing {method.upper()} - Retrieval Only")
        print('='*60)
        
        try:
            # Test just the retrieval part
            if method == 'langchain':
                index_path = mgr._get_langchain_index_path()
                if not os.path.exists(index_path):
                    print(f"❌ Index not found at {index_path}")
                    continue
                vectorstore = Chroma(persist_directory=index_path, embedding_function=mgr.embeddings)
                docs = vectorstore.similarity_search(question, k=4)
                print(f"✅ Retrieved {len(docs)} documents")
                if docs:
                    print(f"Sample context: {docs[0].page_content[:200]}...")
                    
            elif method == 'llamaindex':
                storage_path = mgr._get_llamaindex_storage_path()
                if not os.path.exists(storage_path):
                    print(f"❌ Index not found at {storage_path}")
                    continue
                storage_context = StorageContext.from_defaults(persist_dir=storage_path)
                index = load_index_from_storage(storage_context)
                retriever = index.as_retriever(similarity_top_k=4)
                nodes = retriever.retrieve(question)
                print(f"✅ Retrieved {len(nodes)} nodes")
                if nodes:
                    print(f"Sample context: {nodes[0].text[:200]}...")
                    
            elif method == 'haystack':
                docs_path = os.path.join(mgr.data_folder, 'haystack_documents.pkl')
                if not os.path.exists(docs_path):
                    print(f"❌ Documents not found at {docs_path}")
                    continue
                with open(docs_path, 'rb') as f:
                    docs_data = pickle.load(f)
                print(f"✅ Loaded {len(docs_data['documents'])} documents")
                if docs_data['documents']:
                    print(f"Sample content: {docs_data['documents'][0]['content'][:200]}...")
                    
            elif method == 'vanilla':
                index_path = os.path.join(mgr.data_folder, 'vanilla_index.faiss')
                chunks_path = os.path.join(mgr.data_folder, 'vanilla_chunks.pkl')
                if not os.path.exists(index_path):
                    print(f"❌ Index not found at {index_path}")
                    continue
                faiss_index = faiss.read_index(index_path)
                with open(chunks_path, 'rb') as f:
                    chunks = pickle.load(f)
                print(f"✅ Loaded index with {faiss_index.ntotal} vectors")
                print(f"✅ Loaded {len(chunks)} text chunks")
                if chunks:
                    print(f"Sample chunk: {chunks[0][:200]}...")
                
        except Exception as e:
            print(f"❌ ERROR: {str(e)}")
    
    print("\n" + "="*60)
    print("Basic retrieval testing completed!")
    print("="*60)
    print("\n⚠️  NOTE: To test full RAG with answer generation and RAGAS scoring,")
    print("you need to install and run Ollama with the gemini-3-pro model:")
    print("  1. Download Ollama from https://ollama.ai")
    print("  2. Run: ollama pull gemini-3-pro (or another model)")
    print("  3. Ensure Ollama service is running")

if __name__ == '__main__':
    import os
    import pickle
    import faiss
    from langchain_chroma import Chroma
    from llama_index.core import StorageContext, load_index_from_storage
    
    test_basic_retrieval()
