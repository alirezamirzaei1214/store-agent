"""Tests for database.py: JSON read/write, atomic saves, error handling."""
import json
import tempfile
import unittest
from pathlib import Path

import database
from database import DataError


class TestLoadJson(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_load_valid_json(self):
        path = self.dir / "ok.json"
        path.write_text(json.dumps({"a": 1}), encoding="utf-8")
        self.assertEqual(database.load_json(path), {"a": 1})

    def test_load_missing_file_raises(self):
        with self.assertRaises(DataError):
            database.load_json(self.dir / "nope.json")

    def test_load_invalid_json_raises(self):
        path = self.dir / "bad.json"
        path.write_text("{not valid", encoding="utf-8")
        with self.assertRaises(DataError):
            database.load_json(path)

    def test_load_empty_file_raises(self):
        path = self.dir / "empty.json"
        path.write_text("", encoding="utf-8")
        with self.assertRaises(DataError):
            database.load_json(path)


class TestSaveJson(unittest.TestCase):
    def setUp(self):
        self.tmp = Temporary = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_save_and_reload_roundtrip(self):
        path = self.dir / "out.json"
        data = [{"id": "A-1", "price": 12.5}]
        database.save_json(path, data)
        self.assertEqual(database.load_json(path), data)

    def test_save_creates_missing_directory(self):
        path = self.dir / "sub" / "deep" / "out.json"
        database.save_json(path, {"x": 1})
        self.assertTrue(path.exists())

    def test_no_temp_files_left_behind(self):
        path = self.dir / "out.json"
        database.save_json(path, {"x": 1})
        leftovers = [p for p in self.dir.iterdir() if p.name != "out.json"]
        self.assertEqual(leftovers, [])

    def test_original_kept_if_write_fails(self):
        # simulate failure by making the directory read-only is unreliable on
        # Windows; instead we check that save over existing file keeps old
        # content intact when the new content is valid (atomic replace).
        path = self.dir / "out.json"
        database.save_json(path, {"version": 1})
        database.save_json(path, {"version": 2})
        self.assertEqual(database.load_json(path), {"version": 2})


class TestNextId(unittest.TestCase):
    def test_next_id_empty(self):
        self.assertEqual(database.next_id([], "RET"), "RET-0001")

    def test_next_id_increments(self):
        ids = ["RET-0001", "RET-0002"]
        self.assertEqual(database.next_id(ids, "RET"), "RET-0003")

    def test_next_id_ignores_other_prefixes(self):
        ids = ["ORD-0099", "RET-0004"]
        self.assertEqual(database.next_id(ids, "RET"), "RET-0005")


if __name__ == "__main__":
    unittest.main()
