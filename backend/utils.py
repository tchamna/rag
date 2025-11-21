import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

from langchain_core.documents import Document
from llama_index.core import SimpleDirectoryReader

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
SUPPORTED_EXTENSIONS = [".txt", ".md", ".pdf", ".docx", ".csv"]
META_FILENAME = "meta.json"


def ensure_directory(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def compute_folder_signature(folder: str) -> Optional[str]:
    if not os.path.isdir(folder):
        return None

    signature_parts: List[str] = []
    for root, _, files in os.walk(folder):
        for name in sorted(files):
            ext = os.path.splitext(name)[1].lower()
            if ext not in SUPPORTED_EXTENSIONS:
                continue
            file_path = os.path.join(root, name)
            try:
                stats = os.stat(file_path)
            except OSError:
                continue
            rel_path = os.path.relpath(file_path, folder)
            signature_parts.append(f"{rel_path}|{stats.st_size}|{int(stats.st_mtime)}")

    if not signature_parts:
        return None

    combined = "\n".join(signature_parts).encode("utf-8")
    return hashlib.sha256(combined).hexdigest()


def load_documents_robustly(data_folder: str) -> List[Document]:
    """
    Universal document loader with special handling for translation CSV files.
    - CSV files with French,Nufi columns are treated as translation pairs (each row = one document)
    - Other files (PDF, DOCX, TXT, MD) are loaded normally
    Returns LangChain-compatible Document objects.
    """
    import csv
    
    folder_path = Path(data_folder)
    if not folder_path.exists():
        return []

    langchain_docs = []
    
    # First, handle CSV files specially for translation pairs
    for csv_file in folder_path.glob("**/*.csv"):
        try:
            # Try different encodings
            for encoding in ["utf-8", "utf-8-sig", "latin-1", "cp1252"]:
                try:
                    with open(csv_file, 'r', encoding=encoding) as f:
                        reader = csv.DictReader(f)
                        for idx, row in enumerate(reader):
                            # Check if it's a translation corpus (French, Nufi columns)
                            if 'French' in row and 'Nufi' in row:
                                french = row['French'].strip()
                                nufi = row['Nufi'].strip()
                                if french and nufi:  # Skip empty rows
                                    # Create document with both languages
                                    content = f"French: {french}\nNufi: {nufi}"
                                    langchain_docs.append(
                                        Document(
                                            page_content=content,
                                            metadata={
                                                "source": str(csv_file),
                                                "row": idx + 2,  # +2 for header and 0-indexing
                                                "french": french,
                                                "nufi": nufi,
                                                "type": "translation_pair"
                                            }
                                        )
                                    )
                    break  # Successfully loaded, exit encoding loop
                except UnicodeDecodeError:
                    if encoding == "cp1252":  # Last attempt failed
                        raise
                    continue
        except Exception as exc:
            print(f"[WARN] Failed to load CSV {csv_file}: {exc}")
    
    # Load non-CSV files using LlamaIndex
    try:
        non_csv_exts = [ext for ext in SUPPORTED_EXTENSIONS if ext != ".csv"]
        if non_csv_exts:
            reader = SimpleDirectoryReader(
                input_dir=str(folder_path),
                required_exts=non_csv_exts,
                recursive=True,
                errors='ignore',
            )
            llama_docs = reader.load_data()
            
            for doc in llama_docs:
                langchain_docs.append(
                    Document(
                        page_content=doc.text,
                        metadata=doc.metadata or {}
                    )
                )
    except Exception as exc:
        print(f"[WARN] Failed to load non-CSV documents: {exc}")
    
    return langchain_docs


def load_langchain_documents(data_folder: str) -> List[Document]:
    """Alias for backward compatibility."""
    return load_documents_robustly(data_folder)


def build_method_index_path(data_folder: str, method: str) -> str:
    base_folder = Path(data_folder).resolve().name or "data"
    safe_folder = base_folder.replace(" ", "_")
    return os.path.join("indexes", f"{safe_folder}_{method}")


def _meta_path(index_path: str) -> str:
    return os.path.join(index_path, META_FILENAME)


def read_meta(index_path: str) -> Optional[Dict]:
    meta_file = _meta_path(index_path)
    if not os.path.exists(meta_file):
        return None
    try:
        with open(meta_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def write_meta(index_path: str, payload: Dict) -> None:
    ensure_directory(index_path)
    meta_file = _meta_path(index_path)
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
