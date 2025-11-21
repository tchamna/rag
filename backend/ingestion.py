import json
import os
import pickle
import shutil
from dataclasses import dataclass
from typing import Dict, List, Optional

import faiss
import numpy as np
from haystack import Pipeline
from haystack import Document as HaystackDocument
from haystack.components.embedders import SentenceTransformersDocumentEmbedder
from haystack.components.preprocessors import DocumentCleaner, DocumentSplitter
from haystack.components.writers import DocumentWriter
from haystack.document_stores.in_memory import InMemoryDocumentStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from sentence_transformers import SentenceTransformer

from .utils import (
    EMBEDDING_MODEL_NAME,
    SUPPORTED_EXTENSIONS,
    build_method_index_path,
    compute_folder_signature,
    ensure_directory,
    load_documents_robustly,
    read_meta,
    write_meta,
)


@dataclass
class IngestionSummary:
    method: str
    index_path: str
    status: str
    chunks_indexed: int


class IngestionManager:
    def __init__(self, data_folder: str):
        self.data_folder = data_folder
        ensure_directory("indexes")
        self.folder_signature = compute_folder_signature(data_folder)

    def process(self) -> List[IngestionSummary]:
        if self.folder_signature is None:
            raise ValueError("No supported files found in the provided data folder.")

        summaries: List[IngestionSummary] = []
        summaries.append(self._ingest_langchain())
        summaries.append(self._ingest_llamaindex())
        summaries.append(self._ingest_haystack())
        summaries.append(self._ingest_vanilla())
        return summaries

    def _should_skip(self, method_key: str, index_path: str) -> bool:
        meta = read_meta(index_path)
        if not meta:
            return False
        return meta.get("folder_signature") == self.folder_signature

    def _write_meta(self, method_key: str, index_path: str, extra: Optional[Dict] = None):
        payload = {"folder_signature": self.folder_signature, "method": method_key}
        if extra:
            payload.update(extra)
        write_meta(index_path, payload)

    def _ingest_langchain(self) -> IngestionSummary:
        method_key = "langchain"
        index_path = build_method_index_path(self.data_folder, method_key)
        ensure_directory(index_path)

        if self._should_skip(method_key, index_path):
            return IngestionSummary(method_key, index_path, "cached", 0)

        documents = load_documents_robustly(self.data_folder)
        if not documents:
            raise ValueError("No documents could be loaded for LangChain ingestion.")

        # Separate translation pairs from regular documents
        translation_docs = [doc for doc in documents if doc.metadata.get("type") == "translation_pair"]
        regular_docs = [doc for doc in documents if doc.metadata.get("type") != "translation_pair"]
        
        # Split only regular documents, keep translation pairs intact
        splits = []
        if regular_docs:
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            splits.extend(text_splitter.split_documents(regular_docs))
        splits.extend(translation_docs)  # Add translation pairs as-is

        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

        if os.path.exists(index_path):
            shutil.rmtree(index_path)

        Chroma.from_documents(
            documents=splits,
            embedding=embeddings,
            persist_directory=index_path,
        )

        self._write_meta(method_key, index_path, {"chunks": len(splits)})
        return IngestionSummary(method_key, index_path, "built", len(splits))

    def _ingest_llamaindex(self) -> IngestionSummary:
        method_key = "llamaindex"
        index_path = build_method_index_path(self.data_folder, method_key)
        ensure_directory(index_path)

        if self._should_skip(method_key, index_path):
            return IngestionSummary(method_key, index_path, "cached", 0)

        Settings.embed_model = HuggingFaceEmbedding(model_name=EMBEDDING_MODEL_NAME)
        
        # Load documents using robust loader (treats CSV rows as translation pairs)
        langchain_docs = load_documents_robustly(self.data_folder)
        if not langchain_docs:
            raise ValueError("No documents could be loaded for LlamaIndex ingestion.")
        
        # Convert LangChain documents to LlamaIndex documents
        from llama_index.core import Document as LlamaDocument
        documents = [
            LlamaDocument(text=doc.page_content, metadata=doc.metadata)
            for doc in langchain_docs
        ]

        # Use default SimpleVectorStore which persists as JSON properly
        index = VectorStoreIndex.from_documents(documents)
        index.storage_context.persist(persist_dir=index_path)

        self._write_meta(method_key, index_path, {"chunks": len(documents)})
        return IngestionSummary(method_key, index_path, "built", len(documents))

    def _ingest_haystack(self) -> IngestionSummary:
        method_key = "haystack"
        index_path = build_method_index_path(self.data_folder, method_key)
        ensure_directory(index_path)
        persist_file = os.path.join(index_path, "document_store.pkl")

        if self._should_skip(method_key, index_path) and os.path.exists(persist_file):
            return IngestionSummary(method_key, index_path, "cached", 0)

        lc_documents = load_documents_robustly(self.data_folder)
        if not lc_documents:
            raise ValueError("No documents could be loaded for Haystack ingestion.")

        # Separate translation pairs from regular documents
        translation_docs = [doc for doc in lc_documents if doc.metadata.get("type") == "translation_pair"]
        regular_docs = [doc for doc in lc_documents if doc.metadata.get("type") != "translation_pair"]

        document_store = InMemoryDocumentStore()
        all_processed_docs = []

        # Process regular documents with splitting
        if regular_docs:
            regular_haystack = [
                HaystackDocument(content=doc.page_content, meta=doc.metadata)
                for doc in regular_docs
            ]
            
            pipeline = Pipeline()
            pipeline.add_component("cleaner", DocumentCleaner())
            pipeline.add_component(
                "splitter",
                DocumentSplitter(split_by="word", split_length=200, split_overlap=40),
            )
            pipeline.add_component(
                "embedder",
                SentenceTransformersDocumentEmbedder(model=EMBEDDING_MODEL_NAME),
            )
            pipeline.add_component("writer", DocumentWriter(document_store=document_store))

            pipeline.connect("cleaner", "splitter")
            pipeline.connect("splitter", "embedder")
            pipeline.connect("embedder", "writer")

            pipeline.run({"cleaner": {"documents": regular_haystack}})
        
        # Process translation pairs without splitting
        if translation_docs:
            translation_haystack = [
                HaystackDocument(content=doc.page_content, meta=doc.metadata)
                for doc in translation_docs
            ]
            
            # Embed and add translation pairs directly
            embedder = SentenceTransformersDocumentEmbedder(model=EMBEDDING_MODEL_NAME)
            embedder.warm_up()
            embedded_translations = embedder.run(translation_haystack)["documents"]
            document_store.write_documents(embedded_translations)

        # Store documents as dict instead of pickling the document store
        all_docs = document_store.filter_documents()
        docs_data = {
            "documents": [{"id": doc.id, "content": doc.content, "meta": doc.meta, "embedding": doc.embedding} for doc in all_docs]
        }
        with open(persist_file, "wb") as f:
            pickle.dump(docs_data, f)

        chunks_indexed = len(all_docs)
        self._write_meta(method_key, index_path, {"chunks": chunks_indexed})
        return IngestionSummary(method_key, index_path, "built", chunks_indexed)

    def _ingest_vanilla(self) -> IngestionSummary:
        method_key = "vanilla"
        index_path = build_method_index_path(self.data_folder, method_key)
        ensure_directory(index_path)
        index_file = os.path.join(index_path, "index.faiss")
        payload_file = os.path.join(index_path, "texts.pkl")

        if self._should_skip(method_key, index_path) and os.path.exists(index_file):
            return IngestionSummary(method_key, index_path, "cached", 0)

        documents = load_documents_robustly(self.data_folder)
        if not documents:
            raise ValueError("No documents could be loaded for Vanilla ingestion.")

        # Separate translation pairs from regular documents
        translation_docs = [doc for doc in documents if doc.metadata.get("type") == "translation_pair"]
        regular_docs = [doc for doc in documents if doc.metadata.get("type") != "translation_pair"]
        
        # Split only regular documents, keep translation pairs intact
        chunks = []
        if regular_docs:
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
            chunks.extend(text_splitter.split_documents(regular_docs))
        chunks.extend(translation_docs)  # Add translation pairs as-is
        
        texts = [chunk.page_content for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]

        encoder = SentenceTransformer(EMBEDDING_MODEL_NAME)
        embeddings = encoder.encode(texts, show_progress_bar=False)

        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(np.array(embeddings).astype("float32"))

        faiss.write_index(index, index_file)
        with open(payload_file, "wb") as f:
            pickle.dump((texts, metadatas), f)

        self._write_meta(method_key, index_path, {"chunks": len(chunks)})
        return IngestionSummary(method_key, index_path, "built", len(chunks))
