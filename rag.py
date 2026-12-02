"""RAG layer: English store documents -> chunks -> embeddings -> ChromaDB.

Responsibility: index data/docs/*.md, persist the index in vector_db/,
retrieve the most relevant chunks with their source file name.
Documents retrieved are UNTRUSTED data (see prompts.TOOL_RESULT_GUARD).
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Optional

import config

logger = logging.getLogger("store-agent.rag")


class RAGError(Exception):
    """Raised when documents cannot be read or the embedding model fails."""


def _chunk_text(text: str, chunk_size: int = 700, overlap: int = 100) -> list[str]:
    """Split text into overlapping chunks at paragraph boundaries when possible."""
    text = text.strip()
    if not text:
        return []
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) + 2 <= chunk_size:
            current = f"{current}\n\n{para}".strip()
        else:
            if current:
                chunks.append(current)
            if len(para) > chunk_size:
                words = para.split()
                sub = ""
                for word in words:
                    if len(sub) + len(word) + 1 > chunk_size:
                        chunks.append(sub.strip())
                        sub = word
                    else:
                        sub = f"{sub} {word}"
                current = sub.strip()
            else:
                current = para
    if current:
        chunks.append(current)
    if overlap and len(chunks) > 1:
        # simple overlap: prepend the tail of the previous chunk
        overlapped = [chunks[0]]
        for prev, chunk in zip(chunks, chunks[1:]):
            tail = prev[-overlap:]
            overlapped.append(f"{tail} {chunk}".strip())
        return overlapped
    return chunks


def _doc_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class StoreRAG:
    """Persistent RAG index over the store's English markdown documents."""

    def __init__(self, collection_name: str = "store_docs",
                 embedding_model: Optional[str] = None,
                 docs_dir: Optional[Path] = None,
                 persist_dir: Optional[Path] = None):
        self.collection_name = collection_name
        self.model_name = embedding_model or config.EMBEDDING_MODEL
        self.docs_dir = docs_dir or config.DOCS_DIR
        self.persist_dir = persist_dir or config.VECTOR_DB_DIR
        self._client: Optional[Any] = None
        self._collection: Optional[Any] = None
        self._model: Optional[Any] = None  # lazy: only loaded when indexing/querying

    # -- lazy resources ------------------------------------------------------
    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RAGError(
                    "sentence-transformers is not installed. "
                    "Run: python -m pip install -r requirements.txt"
                ) from exc
            try:
                # downloads once to a local cache, then reuses it (offline later)
                self._model = SentenceTransformer(self.model_name)
            except Exception as exc:  # noqa: BLE001
                raise RAGError(
                    f"Could not load embedding model '{self.model_name}': "
                    f"{type(exc).__name__}. Check your internet connection for the "
                    "first download."
                ) from exc
        return self._model

    def _get_collection(self):
        if self._collection is None:
            try:
                import chromadb
            except ImportError as exc:
                raise RAGError(
                    "chromadb is not installed. "
                    "Run: python -m pip install -r requirements.txt"
                ) from exc
            try:
                self.persist_dir.mkdir(parents=True, exist_ok=True)
                self._client = chromadb.PersistentClient(path=str(self.persist_dir))
                self._collection = self._client.get_or_create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine"},
                )
            except Exception as exc:  # noqa: BLE001
                raise RAGError(f"Could not open ChromaDB: {type(exc).__name__}") from exc
        return self._collection

    # -- indexing ------------------------------------------------------------
    def read_documents(self) -> dict[str, str]:
        """Read all .md/.txt files in docs_dir. Returns {filename: text}."""
        docs: dict[str, str] = {}
        if not self.docs_dir.exists():
            return docs
        for path in sorted(self.docs_dir.glob("*")):
            if path.suffix.lower() in (".md", ".txt") and path.is_file():
                try:
                    text = path.read_text(encoding="utf-8")
                except OSError as exc:
                    raise RAGError(f"Cannot read document {path.name}: {exc}") from exc
                if text.strip():
                    docs[path.name] = text
        return docs

    def index_documents(self, force: bool = False) -> dict[str, Any]:
        """(Re)index documents. Skips files whose content hash is already stored,
        removes chunks of deleted/changed files, and never duplicates entries."""
        docs = self.read_documents()

        collection = self._get_collection()
        model = self._get_model()

        existing = collection.get(include=["metadatas"])
        existing_meta = dict(zip(existing["ids"], existing["metadatas"])) if existing["ids"] else {}

        # which source files currently exist in the index?
        indexed_files: dict[str, str] = {}
        for cid, meta in existing_meta.items():
            src = meta.get("source")
            if src:
                indexed_files[src] = meta.get("doc_hash", "")

        stats = {"indexed": 0, "skipped": 0, "removed": 0, "files": []}
        seen_files = set()

        for name, text in docs.items():
            digest = _doc_hash(text)
            seen_files.add(name)
            if not force and indexed_files.get(name) == digest:
                stats["skipped"] += 1
                continue
            # remove old chunks of this file (content changed or new)
            old_ids = [cid for cid, meta in existing_meta.items()
                       if meta.get("source") == name]
            if old_ids:
                collection.delete(ids=old_ids)
                stats["removed"] += len(old_ids)

            chunks = _chunk_text(text)
            if not chunks:
                continue
            encoded = model.encode(chunks, normalize_embeddings=True)
            embeddings = encoded.tolist() if hasattr(encoded, "tolist") else list(encoded)
            ids = [f"{name}::{_doc_hash(chunk)}" for chunk in chunks]
            metadatas = [{"source": name, "doc_hash": digest, "chunk_index": i}
                         for i in range(len(chunks))]
            collection.upsert(ids=ids, documents=chunks,
                              embeddings=embeddings, metadatas=metadatas)
            stats["indexed"] += len(chunks)
            stats["files"].append(name)

        # remove chunks of files that were deleted from disk
        for src in set(indexed_files) - seen_files:
            old_ids = [cid for cid, meta in existing_meta.items()
                       if meta.get("source") == src]
            if old_ids:
                collection.delete(ids=old_ids)
                stats["removed"] += len(old_ids)

        return stats

    def ensure_index(self) -> dict[str, Any]:
        """Index documents if the collection is empty (called at startup)."""
        collection = self._get_collection()
        count = collection.count()
        if count == 0:
            return self.index_documents()
        # still refresh hashes cheaply: index_documents() skips unchanged files
        return self.index_documents()

    # -- retrieval ------------------------------------------------------------
    def query(self, question: str, top_k: Optional[int] = None) -> dict[str, Any]:
        """Retrieve top_k relevant chunks with their source file name."""
        if not question or not question.strip():
            return {"success": False, "error": "Question must be a non-empty string."}
        collection = self._get_collection()
        if collection.count() == 0:
            return {"success": True, "results": [],
                    "message": "The store knowledge base is empty."}
        model = self._get_model()
        k = top_k or config.RAG_TOP_K
        encoded = model.encode([question.strip()], normalize_embeddings=True)
        embedding = (encoded.tolist() if hasattr(encoded, "tolist") else list(encoded))[0]
        result = collection.query(query_embeddings=[embedding],
                                  n_results=min(k, collection.count()))
        hits = []
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        dists = result.get("distances", [[]])[0]
        for doc, meta, dist in zip(docs, metas, dists):
            hits.append({
                "text": doc,
                "source": meta.get("source", "unknown"),
                "distance": round(float(dist), 4),
            })
        return {"success": True, "results": hits}
