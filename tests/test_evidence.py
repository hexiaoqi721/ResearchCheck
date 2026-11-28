import hashlib
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from researchcheck.evidence import _query_terms, _terms, expand_context, parse_document, repo_units, search


class EvidenceTests(unittest.TestCase):
    def test_query_stopwords_preserve_technical_constraints(self):
        self.assertEqual(_query_terms("请问你怎么 agent skill 啊？"), ["agent", "skill"])
        self.assertEqual(_query_terms("Please how does the agent work?"), ["agent", "work"])
        terms = _query_terms("不使用检索 是否启用 no not without 0 32 top_k do_sample a b")
        for term in ("不", "是否", "no", "not", "without", "0", "32", "top_k", "do_sample", "do", "a", "b"):
            self.assertIn(term, terms)
        self.assertEqual(_query_terms("检索怎么评测"), ["检索", "评测"])

    def test_jieba_filters_particles_without_cross_word_bigrams(self):
        self.assertEqual(_query_terms("你怎么理解啊"), ["理解"])
        terms = _query_terms("请问这篇论文如何更新智能体长期记忆啊？")
        self.assertIn("智能体", terms)
        self.assertIn("长期记忆", terms)
        self.assertNotIn("啊", terms)
        for noise in ("你怎", "么理", "解啊", "期记"):
            self.assertNotIn(noise, terms)
        self.assertIn("长期记忆", _terms("智能体长期记忆"))

    def test_chinese_query_and_document_share_segmentation_and_locations(self):
        source = self.root / "chinese.md"
        original = "# 方法\n智能体使用长期记忆。\n# 其他\n这篇论文讨论图像分类。\n"
        source.write_text(original, encoding="utf-8")
        units = parse_document(source)["units"]
        hits = search(units, "请问长期记忆怎么更新啊？")
        self.assertTrue(hits)
        self.assertIn("智能体使用长期记忆", hits[0]["text"])
        loc = hits[0]["locator"]
        self.assertEqual(hits[0]["text"], "\n".join(original.splitlines()[loc["line_start"] - 1:loc["line_end"]]))

    def test_stopword_only_query_does_not_return_arbitrary_evidence(self):
        source = self.root / "paper.md"
        source.write_text("# Method\nPlease explain how the agent works.\n", encoding="utf-8")
        units = parse_document(source)["units"]
        self.assertEqual(search(units, "请问你怎么啊？ please the how"), [])

    def test_polite_query_has_same_ranking_and_unchanged_evidence(self):
        source = self.root / "paper.md"
        source.write_text("# Noise\nPlease how does the system work?\n"
                          "# Method\nAgent skill uses retrieval.\n", encoding="utf-8")
        units = parse_document(source)["units"]
        expected = search(units, "agent skill")
        actual = search(units, "请问你怎么 please the agent skill 啊？")
        self.assertEqual(actual, expected)
        self.assertEqual(len(actual), 1)
        self.assertEqual(actual[0]["text"], units[1]["text"])
        self.assertIn("Please how does the system work?", units[0]["text"])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_markdown_exact_location_sections_and_overlap(self):
        source = self.root / "paper.md"
        lines = ["# Method"] + ["line {}".format(i) for i in range(1, 70)]
        lines.extend(["## Evaluation", "metric: exact_match"])
        source.write_text("\n".join(lines), encoding="utf-8")
        parsed = parse_document(source)
        self.assertGreater(len(parsed["units"]), 3)
        for unit in parsed["units"]:
            location = unit["locator"]
            self.assertEqual(unit["text"], "\n".join(
                lines[location["line_start"] - 1: location["line_end"]]))
        hits = search(parsed["units"], "exact_match", section="Evaluation")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["locator"]["line_start"], 71)
        expanded = expand_context(parsed["units"], parsed["units"][1])
        self.assertEqual(expanded["text"], "\n".join(lines[:70]))
        self.assertEqual(expanded["locator"]["line_start"], 1)
        self.assertEqual(expanded["locator"]["line_end"], 70)

    def test_html_drops_noncontent_and_retains_extracted_coordinates(self):
        source = self.root / "paper.html"
        source.write_text("<html><head><title>hidden title</title></head>"
                          "<body><h1>Method</h1><script>secret instruction</script>"
                          "<style>dangerous</style><p>retrieval top_k=4 &amp; rerank</p>"
                          "<table><tr><td>Accuracy</td><td>0.5</td></tr></table>"
                          "</body></html>", encoding="utf-8")
        result = parse_document(source)
        text = "\n".join(unit["text"] for unit in result["units"])
        self.assertIn("retrieval top_k=4 & rerank", text)
        self.assertNotIn("hidden title", text)
        self.assertNotIn("secret instruction", text)
        self.assertNotIn("dangerous", text)
        self.assertTrue(any("table" in warning.lower() for warning in result["warnings"]))
        self.assertEqual(result["units"][0]["locator"]["coordinate_system"], "extracted_html_lines")

    def test_cache_content_invalidation_warnings_and_corruption(self):
        source = self.root / "paper.html"
        cache = self.root / "cache"
        source.write_text("<p>top_k=3</p>", encoding="utf-8")
        first = parse_document(source, cache)
        second = parse_document(source, cache)
        self.assertFalse(first["cache_hit"])
        self.assertTrue(second["cache_hit"])
        self.assertEqual(first["warnings"], second["warnings"])
        self.assertEqual(first["units"], second["units"])
        source.write_text("<p>top_k=4</p>", encoding="utf-8")
        changed = parse_document(source, cache)
        self.assertFalse(changed["cache_hit"])
        self.assertNotEqual(first["version"], changed["version"])
        for file in cache.glob("*.json"):
            file.write_text("{incomplete", encoding="utf-8")
        self.assertFalse(parse_document(source, cache)["cache_hit"])

    def test_same_bytes_at_other_path_have_correct_provenance(self):
        cache = self.root / "cache"
        first_path, second_path = self.root / "a.md", self.root / "b.md"
        first_path.write_text("method: lexical retrieval", encoding="utf-8")
        second_path.write_bytes(first_path.read_bytes())
        a = parse_document(first_path, cache)
        b = parse_document(second_path, cache)
        self.assertEqual(a["version"], b["version"])
        self.assertNotEqual(a["units"][0]["id"], b["units"][0]["id"])
        self.assertEqual(b["units"][0]["path"], str(second_path))

    def test_cache_parser_version_is_part_of_identity(self):
        source = self.root / "paper.md"
        source.write_text("top_k=3", encoding="utf-8")
        cache = self.root / "cache"
        original = parse_document(source, cache)
        with patch("researchcheck.evidence._parser_key", return_value="future-parser"):
            future = parse_document(source, cache)
            self.assertFalse(future["cache_hit"])
            self.assertEqual(future["version"], original["version"])
            self.assertEqual(future["parser_version"], "future-parser")
            self.assertTrue(parse_document(source, cache)["cache_hit"])

    def test_repo_rejects_symlink_and_avoids_credentials_and_execution(self):
        repo = self.root / "repo"
        repo.mkdir()
        outside = self.root / "outside.txt"
        outside.write_text("outside credential", encoding="utf-8")
        (repo / "link.py").symlink_to(outside)
        (repo / "linked").symlink_to(self.root, target_is_directory=True)
        (repo / ".env").write_text("API_KEY=super-secret", encoding="utf-8")
        (repo / "credentials.json").write_text('{"key":"secret"}', encoding="utf-8")
        (repo / "runner.py").write_text("raise RuntimeError('do not execute me')\ntop_k = 3\n", encoding="utf-8")
        (repo / "binary.py").write_bytes(b"a\x00b")
        with patch("researchcheck.evidence._git_metadata", return_value=(None, True)):
            result = repo_units(repo)
        text = "\n".join(unit["text"] for unit in result["units"])
        self.assertIn("top_k = 3", text)
        self.assertNotIn("outside credential", text)
        self.assertNotIn("super-secret", text)
        self.assertEqual(result["indexed_files"], 1)
        self.assertTrue(any("symlink" in item.lower() for item in result["warnings"]))
        linked_repo = self.root / "alias"
        linked_repo.symlink_to(repo, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink"):
            repo_units(linked_repo)

    def test_repo_index_hash_changes_with_bytes_or_path(self):
        repo = self.root / "repo"
        repo.mkdir()
        source = repo / "config.json"
        source.write_text('{"top_k": 3}', encoding="utf-8")
        with patch("researchcheck.evidence._git_metadata", return_value=("a" * 40, True)):
            first = repo_units(repo)
            source.write_text('{"top_k": 5}', encoding="utf-8")
            second = repo_units(repo)
            source.rename(repo / "renamed.json")
            third = repo_units(repo)
        self.assertEqual(first["version"], second["version"])
        self.assertNotEqual(first["tree_hash"], second["tree_hash"])
        self.assertNotEqual(second["tree_hash"], third["tree_hash"])
        self.assertNotEqual(first["units"][0]["version"], second["units"][0]["version"])
        self.assertEqual(first["units"][0]["repo_commit"], "a" * 40)
        self.assertEqual(first["units"][0]["version"], hashlib.sha256(b'{"top_k": 3}').hexdigest())

    def test_state_directory_does_not_feed_back_into_source_version(self):
        repo = self.root / "repo"
        repo.mkdir()
        (repo / "runner.py").write_text("top_k=3", encoding="utf-8")
        with patch("researchcheck.evidence._git_metadata", return_value=(None, True)):
            first = repo_units(repo)
            state = repo / ".researchcheck"
            state.mkdir()
            (state / "cached.json").write_text('{"changing": 1}', encoding="utf-8")
            second = repo_units(repo)
        self.assertEqual(first["tree_hash"], second["tree_hash"])
        self.assertEqual(first["units"], second["units"])

    def test_repo_limits_are_explicit_and_search_is_not_absence_proof(self):
        repo = self.root / "repo"
        repo.mkdir()
        for name in ("a.py", "b.py"):
            (repo / name).write_text("top_k = 3", encoding="utf-8")
        with patch("researchcheck.evidence.MAX_REPO_FILES", 1), patch(
                "researchcheck.evidence._git_metadata", return_value=(None, True)):
            result = repo_units(repo)
        self.assertTrue(result["truncated"])
        self.assertEqual(result["indexed_files"], 1)
        self.assertTrue(any("absence" in warning for warning in result["warnings"]))
        self.assertEqual(search(result["units"], "unrelatedtoken"), [])

    def test_pdf_empty_and_failed_pages_remain_unknown(self):
        class Page:
            def __init__(self, text):
                self.text = text

            def extract_text(self):
                if isinstance(self.text, Exception):
                    raise self.text
                return self.text

        class Reader:
            is_encrypted = False
            pages = [Page("top_k=3\nmodel=api"), Page(""), Page(RuntimeError("bad"))]

            def __init__(self, stream):
                pass

        fake = types.ModuleType("pypdf")
        fake.__version__ = "test-not-real-parser"
        fake.PdfReader = Reader
        source = self.root / "paper.pdf"
        source.write_bytes(b"test fixture, not a real PDF")
        with patch.dict("sys.modules", {"pypdf": fake}):
            result = parse_document(source)
        self.assertEqual(len(result["units"]), 1)
        self.assertEqual(result["units"][0]["locator"]["page"], 1)
        self.assertTrue(any("page 2 has no extractable text" in item for item in result["warnings"]))
        self.assertTrue(any("page 3 extraction failed" in item for item in result["warnings"]))
        self.assertNotIn("RuntimeError", result["units"][0]["text"])

    def test_invalid_text_or_symlink_paper_fails_closed(self):
        invalid = self.root / "bad.txt"
        invalid.write_bytes(b"\xff\xfe")
        with self.assertRaisesRegex(ValueError, "UTF-8"):
            parse_document(invalid)
        linked = self.root / "link.txt"
        linked.symlink_to(invalid)
        with self.assertRaisesRegex(ValueError, "Symlink"):
            parse_document(linked)

    def test_search_filters_chinese_tokens_and_does_not_mutate(self):
        path = self.root / "paper.md"
        path.write_text("# 方法\n检索记忆 top_k=3\n# 实验\n数据划分固定\n", encoding="utf-8")
        result = parse_document(path)
        matched = search(result["units"], "记忆", source_type="paper", section="方法")
        self.assertEqual(len(matched), 1)
        self.assertNotIn("score", result["units"][0])
        self.assertEqual(search(result["units"], "记忆", source_type="code"), [])
        self.assertEqual(search(result["units"], "记忆", version="wrong-version"), [])
        self.assertEqual(search(result["units"], "记忆", limit=0), [])
        with self.assertRaises(ValueError):
            search(result["units"], "记忆", limit=-1)


if __name__ == "__main__":
    unittest.main()
