"""Tests for rag.py WITHOUT downloading any embedding model.

The embedding model and ChromaDB are replaced by fakes (mocks), so these
tests run offline and cost nothing. The real model download is only needed
when the actual agent runs.
"""
import unittest
from unittest import mock

import rag
from rag import StoreRAG, RAGError


class FakeCollection:
    """Minimal in-memory stand-in for a ChromaDB collection."""

    def __init__(self):
        self.docs = {}  # id -> {"document", "metadata"}

    def count(self):
        return len(self.docs)

    def get(self, include=None):
        return {
            "ids": list(self.docs.keys()),
            "metadatas": [m["metadata"] for m in self.docs.values()],
        }

    def delete(self, ids):
        for cid in ids:
            self.docs.pop(cid, None)

    def upsert(self, ids, documents, embeddings, metadatas):
        for cid, doc, meta in zip(ids, documents, metadatas):
            self.docs[cid] = {"document": doc, "metadata": meta}

    def query(self, query_embeddings, n_results):
        # naive: return the first n chunks (deterministic, good enough for tests)
        items = list(self.docs.items())[:n_results]
        return {
            "documents": [[v["document"] for _, v in items]],
            "metadatas": [[v["metadata"] for _, v in items]],
            "distances": [[0.1] * len(items)],
        }


class FakeModel:
    def encode(self, texts, normalize_embeddings=False):
        return [[float(len(t))] for t in texts]


def make_rag(tmp_docs_dir) -> StoreRAG:
    """A StoreRAG with fakes injected for model and collection."""
    rag_instance = StoreRAG(docs_dir=tmp_docs_dir)
    fake_collection = FakeCollection()
    rag_instance._get_collection = lambda: fake_collection
    rag_instance._get_model = lambda: FakeModel()
    return rag_instance


class TestChunking(unittest.TestCase):
    def test_empty_text(self):
        self.assertEqual(rag._chunk_text(""), [])

    def test_short_text_one_chunk(self):
        self.assertEqual(len(rag._chunk_text("Hello world")), 1)

    def test_long_text_many_chunks(self):
        text = "\n\n".join(f"Paragraph {i} " + "word " * 80 for i in range(10))
        chunks = rag._chunk_text(text, chunk_size=300, overlap=50)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 400)  # some slack for overlap

    def test_whitespace_only(self):
        self.assertEqual(rag._chunk_text("   \n\n  "), [])


class TestDocumentReading(unittest.TestCase):
    def test_read_documents_finds_md_files(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "a.md").write_text("# Doc A\n\nContent.", encoding="utf-8")
            (d / "b.txt").write_text("Doc B content", encoding="utf-8")
            (d / "ignored.json").write_text("{}", encoding="utf-8")
            rag_instance = StoreRAG(docs_dir=d)
            docs = rag_instance.read_documents()
            self.assertEqual(set(docs.keys()), {"a.md", "b.txt"})

    def test_empty_docs_dir(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            rag_instance = StoreRAG(docs_dir=Path(tmp))
            self.assertEqual(rag_instance.read_documents(), {})

    def test_missing_docs_dir(self):
        rag_instance = StoreRAG(docs_dir=None)
        # point at a path that does not exist
        rag_instance.docs_dir = rag.StoreRAG.__init__ and __import__("pathlib").Path("Z:/no/such/dir")
        self.assertEqual(rag_instance.read_documents(), {})


class TestIndexAndQuery(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        (self.dir / "shipping.md").write_text(
            "# Shipping\n\nStandard shipping costs EUR 4.90.", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_index_and_query(self):
        rag_instance = make_rag(self.dir)
        stats = rag_instance.index_documents()
        self.assertEqual(stats["indexed"], 1)
        self.assertEqual(stats["files"], ["shipping.md"])

        result = rag_instance.query("shipping cost")
        self.assertTrue(result["success"])
        self.assertEqual(len(result["results"]), 1)
        self.assertEqual(result["results"][0]["source"], "shipping.md")

    def test_no_duplicate_indexing(self):
        rag_instance = make_rag(self.dir)
        first = rag_instance.index_documents()
        second = rag_instance.index_documents()  # same content -> skipped
        self.assertEqual(first["indexed"], 1)
        self.assertEqual(second["indexed"], 0)
        self.assertEqual(second["skipped"], 1)

    def test_changed_document_reindexed(self):
        rag_instance = make_rag(self.dir)
        rag_instance.index_documents()
        (self.dir / "shipping.md").write_text(
            "# Shipping v2\n\nExpress shipping EUR 9.90.", encoding="utf-8")
        stats = rag_instance.index_documents()
        self.assertEqual(stats["indexed"], 1)
        self.assertGreaterEqual(stats["removed"], 1)
        result = rag_instance.query("express")
        self.assertIn("Express", result["results"][0]["text"])

    def test_deleted_document_removed_from_index(self):
        rag_instance = make_rag(self.dir)
        rag_instance.index_documents()
        (self.dir / "shipping.md").unlink()
        stats = rag_instance.index_documents()
        self.assertEqual(stats["removed"], 1)
        collection = rag_instance._get_collection()
        self.assertEqual(collection.count(), 0)

    def test_empty_question_rejected(self):
        rag_instance = make_rag(self.dir)
        rag_instance.index_documents()
        result = rag_instance.query("   ")
        self.assertFalse(result["success"])

    def test_query_on_empty_index(self):
        rag_instance = make_rag(self.dir)  # nothing indexed
        result = rag_instance.query("anything")
        self.assertTrue(result["success"])
        self.assertIn("empty", result.get("message", "").lower())


class TestUntrustedDocs(unittest.TestCase):
    def test_guard_text_exists(self):
        # prompts must contain the injection guard (agent uses it for RAG results)
        import prompts
        self.assertIn("untrusted", prompts.TOOL_RESULT_GUARD.lower())


if __name__ == "__main__":
    unittest.main()
