import os
import pickle
import time
from typing import Any, Dict, List, Tuple

import faiss
import numpy as np
from haystack import Pipeline
from haystack.components.builders import PromptBuilder
from haystack.components.retrievers import InMemoryEmbeddingRetriever
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack_integrations.components.generators.ollama import OllamaGenerator
from langchain_classic.chains import RetrievalQA
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from llama_index.core import Settings, StorageContext, load_index_from_storage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama as LlamaOllama
from sentence_transformers import SentenceTransformer

from .evaluation import RagasEvaluator
from .utils import EMBEDDING_MODEL_NAME, build_method_index_path, ensure_directory


class RAGManager:
    METHODS = {
        "LangChain": "langchain",
        "LlamaIndex": "llamaindex",
        "Haystack": "haystack",
        "Vanilla": "vanilla",
    }

    def __init__(self, data_folder: str, model_name: str, enable_ragas: bool = True):
        self.data_folder = data_folder
        self.model_name = model_name
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
        self.llm = OllamaLLM(model=model_name, temperature=0)
        self.enable_ragas = enable_ragas
        self.evaluator = RagasEvaluator(model_name=model_name) if enable_ragas else None
        self._langchain_chain: RetrievalQA | None = None
        self._langchain_vectorstore = None
        self._llamaindex_engine = None
        self._haystack_pipeline: Pipeline | None = None
        self._vanilla_index = None
        self._vanilla_encoder: SentenceTransformer | None = None

    def cleanup(self):
        """Release all file locks and clean up resources before reingestion."""
        # Clear LangChain (Chroma holds file locks)
        if self._langchain_vectorstore is not None:
            try:
                # Chroma doesn't have explicit close, but deleting reference helps
                self._langchain_vectorstore = None
            except Exception:
                pass
        self._langchain_chain = None
        
        # Clear LlamaIndex
        self._llamaindex_engine = None
        
        # Clear Haystack
        self._haystack_pipeline = None
        
        # Clear Vanilla FAISS
        self._vanilla_index = None
        self._vanilla_encoder = None

    def query(self, method: str, question: str) -> Dict[str, Any]:
        if method not in self.METHODS:
            raise ValueError(f"Unknown method: {method}")

        method_key = self.METHODS[method]
        start = time.perf_counter()
        
        try:
            answer, sources, contexts = self._dispatch(method_key, question)
        except UnicodeDecodeError as e:
            raise RuntimeError(
                f"Index corruption detected for {method}. "
                f"Please click 'Ingest / Re-index' to rebuild the indexes. "
                f"Error: {str(e)}"
            ) from e
        except Exception as e:
            raise RuntimeError(f"Query failed for {method}: {str(e)}") from e
        
        latency = time.perf_counter() - start
        
        # Only run RAGAS evaluation if enabled
        if self.enable_ragas and self.evaluator:
            metrics = self.evaluator.evaluate(question, answer, contexts)
        else:
            metrics = {
                "faithfulness": None,
                "answer_relevancy": None,
                "context_precision": None,
                "combined": None,
            }

        return {
            "answer": answer,
            "sources": sources,
            "contexts": contexts,
            "metrics": metrics,
            "latency": latency,
        }

    # --- Internal helpers -------------------------------------------------

    def _dispatch(self, method_key: str, question: str) -> Tuple[str, List[Dict[str, Any]], List[str]]:
        if method_key == "langchain":
            return self._query_langchain(question)
        if method_key == "llamaindex":
            return self._query_llamaindex(question)
        if method_key == "haystack":
            return self._query_haystack(question)
        if method_key == "vanilla":
            return self._query_vanilla(question)
        raise ValueError(f"Unhandled method key: {method_key}")

    # --- Method implementations -------------------------------------------

    def _query_langchain(self, question: str) -> Tuple[str, List[Dict[str, Any]], List[str]]:
        if self._langchain_chain is None:
            index_path = build_method_index_path(self.data_folder, "langchain")
            ensure_directory(index_path)
            self._langchain_vectorstore = Chroma(persist_directory=index_path, embedding_function=self.embeddings)
            retriever = self._langchain_vectorstore.as_retriever(search_kwargs={"k": 10})
            
            # Create translation-focused prompt template
            from langchain_core.prompts import PromptTemplate
            prompt_template = """You are a French-Nufi translation assistant. Use the translation pairs below to answer.

If the user asks for a translation, provide the corresponding translation from the context.
If the context doesn't contain the exact phrase, find the closest match or say "I don't have that translation."

Translation pairs:
{context}

Question: {question}

Answer:"""
            PROMPT = PromptTemplate(
                template=prompt_template, input_variables=["context", "question"]
            )
            
            self._langchain_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                retriever=retriever,
                chain_type="stuff",
                return_source_documents=True,
                chain_type_kwargs={"prompt": PROMPT}
            )

        result = self._langchain_chain.invoke({"query": question})
        answer = result.get("result", "")
        source_docs = result.get("source_documents", [])
        sources = [self._format_langchain_source(doc) for doc in source_docs]
        contexts = [doc.page_content for doc in source_docs]
        return answer, sources, contexts

    def _format_langchain_source(self, document) -> Dict[str, Any]:  # noqa: D401
        metadata = document.metadata or {}
        return {
            "source": metadata.get("source") or metadata.get("file_path") or "Unknown",
            "text": document.page_content,
            "page": metadata.get("page") or metadata.get("page_number"),
            "score": metadata.get("score"),
        }

    def _query_llamaindex(self, question: str) -> Tuple[str, List[Dict[str, Any]], List[str]]:
        if self._llamaindex_engine is None:
            index_path = build_method_index_path(self.data_folder, "llamaindex")
            ensure_directory(index_path)
            Settings.llm = LlamaOllama(model=self.model_name, temperature=0, request_timeout=300.0)
            Settings.embed_model = HuggingFaceEmbedding(model_name=EMBEDDING_MODEL_NAME)
            storage_context = StorageContext.from_defaults(persist_dir=index_path)
            index = load_index_from_storage(storage_context)
            
            # Create translation-focused query engine
            from llama_index.core.prompts import PromptTemplate
            qa_prompt = PromptTemplate(
                "You are a French-Nufi translation assistant.\n"
                "Below are translation pairs in the format 'French: ... / Nufi: ...'\n"
                "---------------------\n"
                "{context_str}\n"
                "---------------------\n"
                "Based on the translation pairs above, answer the translation query.\n"
                "If asking for a Nufi translation of French, provide the Nufi version.\n"
                "If the exact phrase isn't found, provide the closest match.\n"
                "Query: {query_str}\n"
                "Answer: "
            )
            self._llamaindex_engine = index.as_query_engine(
                similarity_top_k=10,
                text_qa_template=qa_prompt
            )

        response = self._llamaindex_engine.query(question)
        answer = response.response if hasattr(response, "response") else str(response)
        sources = []
        contexts: List[str] = []
        for node in getattr(response, "source_nodes", []):
            metadata = node.metadata or {}
            text = node.get_text() if hasattr(node, "get_text") else getattr(node, "text", "")
            sources.append(
                {
                    "source": metadata.get("file_path") or metadata.get("source") or metadata.get("doc_id"),
                    "text": text,
                    "score": node.score if hasattr(node, "score") else None,
                }
            )
            contexts.append(text)
        return answer, sources, contexts

    def _query_haystack(self, question: str) -> Tuple[str, List[Dict[str, Any]], List[str]]:
        if self._haystack_pipeline is None:
            index_path = build_method_index_path(self.data_folder, "haystack")
            persist_file = os.path.join(index_path, "document_store.pkl")
            if not os.path.exists(persist_file):
                raise FileNotFoundError("Haystack index not found. Please ingest data first.")
            
            # Reconstruct document store from saved data
            from haystack import Document as HaystackDocument
            with open(persist_file, "rb") as f:
                docs_data = pickle.load(f)
            
            document_store = InMemoryDocumentStore()
            haystack_docs = [
                HaystackDocument(id=d["id"], content=d["content"], meta=d["meta"], embedding=d["embedding"])
                for d in docs_data["documents"]
            ]
            document_store.write_documents(haystack_docs)

            from haystack.components.embedders import SentenceTransformersTextEmbedder
            
            retriever = InMemoryEmbeddingRetriever(document_store=document_store, top_k=10)
            text_embedder = SentenceTransformersTextEmbedder(model=EMBEDDING_MODEL_NAME)
            prompt_template = (
                "You are a French-Nufi translation assistant.\n"
                "Below are translation pairs in the format 'French: ... / Nufi: ...'\n\n"
                "Translation pairs:\n{% for doc in documents %}- {{ doc.content }}\n{% endfor %}\n\n"
                "Based on the translation pairs above, answer the translation query.\n"
                "If asking for a Nufi translation, provide the Nufi version from the pairs.\n"
                "Question: {{ question }}\n"
                "Answer:"
            )

            self._haystack_pipeline = Pipeline()
            self._haystack_pipeline.add_component("text_embedder", text_embedder)
            self._haystack_pipeline.add_component("retriever", retriever)
            self._haystack_pipeline.add_component("prompt", PromptBuilder(template=prompt_template))
            self._haystack_pipeline.add_component(
                "llm",
                OllamaGenerator(model=self.model_name, generation_kwargs={"num_predict": 512, "temperature": 0}, timeout=300),
            )
            self._haystack_pipeline.connect("text_embedder.embedding", "retriever.query_embedding")
            self._haystack_pipeline.connect("retriever", "prompt.documents")
            self._haystack_pipeline.connect("prompt", "llm")

        output = self._haystack_pipeline.run({"text_embedder": {"text": question}, "prompt": {"question": question}})
        answer = output["llm"]["replies"][0] if output.get("llm") else ""
        retrieved_docs = output.get("retriever", {}).get("documents", [])
        sources = [
            {
                "source": doc.meta.get("source") if doc.meta else None,
                "text": doc.content,
                "score": doc.score,
            }
            for doc in retrieved_docs
        ]
        contexts = [doc.content for doc in retrieved_docs]
        return answer, sources, contexts

    def _query_vanilla(self, question: str) -> Tuple[str, List[Dict[str, Any]], List[str]]:
        if self._vanilla_index is None:
            index_path = build_method_index_path(self.data_folder, "vanilla")
            index_file = os.path.join(index_path, "index.faiss")
            payload_file = os.path.join(index_path, "texts.pkl")
            if not os.path.exists(index_file) or not os.path.exists(payload_file):
                raise FileNotFoundError("Vanilla FAISS index not found. Please ingest data first.")
            faiss_index = faiss.read_index(index_file)
            with open(payload_file, "rb") as f:
                texts, metadatas = pickle.load(f)
            self._vanilla_index = {
                "index": faiss_index,
                "texts": texts,
                "metadatas": metadatas,
            }
            self._vanilla_encoder = SentenceTransformer(EMBEDDING_MODEL_NAME)

        question_embedding = self._vanilla_encoder.encode([question])[0]
        query_vector = np.array([question_embedding], dtype="float32")
        scores, indices = self._vanilla_index["index"].search(query_vector, k=10)
        retrieved = []
        contexts: List[str] = []

        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            text = self._vanilla_index["texts"][idx]
            metadata = self._vanilla_index["metadatas"][idx] or {}
            retrieved.append({"source": metadata.get("source"), "text": text, "score": float(score)})
            contexts.append(text)

        prompt = self._build_vanilla_prompt(question, contexts)
        answer = self.llm.invoke(prompt)
        return answer, retrieved, contexts

    # --- Utility ----------------------------------------------------------

    def _build_vanilla_prompt(self, question: str, contexts: List[str]) -> str:
        context_block = "\n\n".join([f"Pair {idx + 1}:\n{ctx}" for idx, ctx in enumerate(contexts)])
        return (
            "You are a French-Nufi translation assistant.\n"
            "Below are translation pairs in the format 'French: ... / Nufi: ...'\n\n"
            f"Translation pairs:\n{context_block}\n\n"
            "Based on the translation pairs above, answer the translation query.\n"
            "If asking for a Nufi translation of French, provide the Nufi version.\n"
            f"Question: {question}\n"
            "Answer:"
        )
