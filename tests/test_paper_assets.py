import hashlib
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import Mock, patch

from researchcheck.evidence import parse_document
from researchcheck.paper_assets import export_paper, inspect_links, verify_repo
from researchcheck.store import Store


class PaperAssetsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.store = Store(self.root / "state")

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def paper(self, text, suffix=".md", source=None, units=None):
        path = self.root / ("input" + suffix)
        raw = text if isinstance(text, bytes) else text.encode("utf-8")
        path.write_bytes(raw)
        spec = {"question": "check links", "mode": "paper", "paper": str(path),
                "source": source or {}}
        tid = self.store.create(spec)["id"]
        parsed = parse_document(path) if units is None else {
            "version": hashlib.sha256(raw).hexdigest(), "units": units, "warnings": []}
        self.store.save(tid, "ingest", {"paper": parsed})
        return tid, path

    def test_hidden_href_is_found_with_exact_html_source_coordinates(self):
        text = ('<html><body>\n<p>Our code is released at\n'
                '<a\n href="https://github.com/ResearchOrg/Memory.git/tree/main">repository</a>.</p>\n'
                '<p>We use the baseline <a href="https://github.com/OtherOrg/Baseline">implementation</a>.</p>\n'
                '</body></html>')
        tid, path = self.paper(text, ".html")
        result = inspect_links(self.store, tid)
        by_url = {c["url"]: c for c in result["candidates"]}
        own = by_url["https://github.com/ResearchOrg/Memory"]
        self.assertEqual(own["relation"], "author_claimed")
        baseline = by_url["https://github.com/OtherOrg/Baseline"]
        self.assertEqual(baseline["relation"], "mentioned")
        evidence = own["evidence"][0]
        loc = evidence["locator"]
        self.assertEqual(loc["coordinate_system"], "html_source_lines")
        self.assertEqual(evidence["text"], "\n".join(text.splitlines()[loc["line_start"]-1:loc["line_end"]]))
        self.assertIn(evidence["raw_url"], evidence["text"])
        self.assertEqual(self.store.stage(tid, "paper_links")["source_sha"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertTrue(Path(result["artifact"]).is_file())

    def test_script_data_and_deceptive_host_paths_are_not_repository_links(self):
        text = ('<script>https://github.com/Hidden/Bad</script>'
                '<a href="https://evil.com/github.com/Bad/Repo">evil</a>'
                '<a href="javascript:open(\'https://github.com/Bad/Script\')">script</a>'
                '<p>https://github.com.evil.com/Bad/Host</p>')
        tid, _ = self.paper(text, ".html")
        self.assertEqual(inspect_links(self.store, tid)["status"], "not_found")

    def test_structured_paper_excludes_outer_navigation_and_tool_footer(self):
        text = ('<html><body>\n<nav><a href="https://github.com/Site/Feedback">feedback</a></nav>\n'
                '<article class="ltx_document ltx_authors_1line">\n'
                '<p>Our code is available at <a href="https://github.com/Authors/Method">code</a>.</p>\n'
                '<p>Baseline: https://github.com/Other/Baseline</p>\n'
                '<nav><a href="https://github.com/Site/EmbeddedTool">tool</a></nav>\n'
                '</article>\n<footer class="arxiv-html-footer">'
                '<a href="https://github.com/Tools/Renderer">renderer</a></footer>\n</body></html>')
        tid, _ = self.paper(text, '.html')
        result = inspect_links(self.store, tid)
        by_url = {c['url']: c for c in result['candidates']}
        self.assertEqual(set(by_url), {'https://github.com/Authors/Method', 'https://github.com/Other/Baseline'})
        self.assertEqual(result['scope'], 'ltx_document')
        self.assertEqual(by_url['https://github.com/Authors/Method']['relation'], 'author_claimed')
        self.assertNotEqual(by_url['https://github.com/Other/Baseline']['relation'], 'author_claimed')
        for candidate in by_url.values():
            for evidence in candidate['evidence']:
                loc = evidence['locator']
                self.assertEqual(evidence['text'], '\n'.join(text.splitlines()[loc['line_start']-1:loc['line_end']]))

    def test_generic_html_is_still_scanned_and_scope_limit_is_explicit(self):
        tid, _ = self.paper('<article><p>See https://github.com/Generic/Code</p></article>', '.html')
        result = inspect_links(self.store, tid)
        self.assertEqual(result['status'], 'candidates_found')
        self.assertEqual(result['scope'], 'html_visible_content')
        self.assertTrue(any('没有可确认的ltx_document' in warning for warning in result['warnings']))

    def test_minified_html_records_bounded_exact_character_offsets(self):
        text = '<article><p>' + 'padding ' * 3000 + 'Our code: '
        text += '<a href="https://github.com/Org/OwnRepo">code</a>'
        text += '</p><p>Baseline <a href="https://github.com/Other/Baseline">baseline</a></p>'
        text += 'trailing ' * 3000 + '</article>'
        tid, _ = self.paper(text, '.html')
        result = inspect_links(self.store, tid)
        for candidate in result['candidates']:
            for evidence in candidate['evidence']:
                locator = evidence['locator']
                self.assertEqual(locator['coordinate_system'], 'html_source_offsets')
                self.assertEqual(text[locator['char_start']:locator['char_end']], evidence['text'])
                self.assertLess(len(evidence['text']), 1000)
        baseline = next(c for c in result['candidates'] if 'Baseline' in c['url'])
        self.assertNotEqual(baseline['relation'], 'author_claimed')

    def test_text_link_punctuation_subpaths_case_dedup_and_uncertainty(self):
        tid, _ = self.paper('# Project\nSee (https://github.com/Org/Repo.git).\n'
                            'Reference: https://github.com/org/repo/tree/main.\n'
                            'Also github.com/Another/Package\n')
        result = inspect_links(self.store, tid)
        self.assertEqual(len(result["candidates"]), 2)
        self.assertEqual(result["candidates"][1]["url"], "https://github.com/Org/Repo")
        self.assertEqual(result["candidates"][1]["relation"], "uncertain")
        self.assertTrue(all(c["verification"] == "not_checked" for c in result["candidates"]))

    def test_absent_link_is_unknown_not_closed_source(self):
        tid, _ = self.paper("# Some paper\nNo repository location was supplied.\n")
        result = inspect_links(self.store, tid)
        self.assertEqual(result["status"], "not_found")
        self.assertEqual(result["candidates"], [])
        self.assertIn("未找到链接不等于未开源", " ".join(result["warnings"]))

    def test_later_author_claim_retains_supporting_evidence_after_cap(self):
        text = '\n\n'.join('Baseline %d: https://github.com/Org/Repo' % i for i in range(8))
        text += '\n\nOur code is available: https://github.com/Org/Repo\n'
        tid, _ = self.paper(text)
        candidate = inspect_links(self.store, tid)['candidates'][0]
        self.assertEqual(candidate['relation'], 'author_claimed')
        self.assertLessEqual(len(candidate['evidence']), 5)
        self.assertTrue(any(e['relation'] == 'author_claimed' and 'Our code' in e['text']
                            for e in candidate['evidence']))

    def test_pdf_text_location_preserves_page_and_line_offset(self):
        raw = b"%PDF-fixture-not-parsed"
        text = "A reference\nhttps://github.com/PdfOrg/PdfRepo\nEnd"
        version = hashlib.sha256(raw).hexdigest()
        units = [{"text": text, "version": version,
                  "locator": {"line_start": 9, "line_end": 11, "page": 4,
                              "coordinate_system": "pdf_extracted_lines"}}]
        tid, _ = self.paper(raw, ".pdf", units=units)
        evidence = inspect_links(self.store, tid)["candidates"][0]["evidence"][0]
        self.assertEqual(evidence["locator"]["page"], 4)
        self.assertEqual(evidence["locator"]["line_start"], 9)
        self.assertEqual(evidence["locator"]["coordinate_system"], "pdf_extracted_lines")

    def test_source_changes_refuse_link_and_export_reuse(self):
        tid, path = self.paper("https://github.com/Org/Repo")
        path.write_text("changed")
        with self.assertRaisesRegex(ValueError, "已变化"):
            inspect_links(self.store, tid)
        with self.assertRaisesRegex(ValueError, "已变化"):
            export_paper(self.store, tid, self.root / "exports")

    def test_original_export_keeps_format_hash_sidecar_and_no_overwrite(self):
        tid, source = self.paper("<article>Original bytes</article>", ".html",
                                 {"title": "../../dangerous title", "id": "1706.03762v7",
                                  "fulltext_url": "https://arxiv.org/html/1706.03762v7"})
        result = export_paper(self.store, tid, str(self.root / "chosen-folder"))
        target = Path(result["path"])
        self.assertEqual(target.suffix, ".html")
        self.assertEqual(target.read_bytes(), source.read_bytes())
        self.assertEqual(target.parent, self.root / "chosen-folder")
        self.assertNotIn("dangerous", target.name)
        metadata = json.loads(Path(result["metadata_path"]).read_text())
        self.assertEqual(metadata["sha256"], hashlib.sha256(target.read_bytes()).hexdigest())
        self.assertFalse(metadata["downloaded_pdf"])
        with self.assertRaisesRegex(ValueError, "已存在"):
            export_paper(self.store, tid, target.parent)
        self.assertEqual(target.read_bytes(), source.read_bytes())

    def test_write_failure_cleans_only_new_partial_exports(self):
        tid, _ = self.paper('original')
        destination = self.root / 'exports'
        destination.mkdir()
        protected = destination / 'unrelated.txt'
        protected.write_text('retain')
        with patch('researchcheck.paper_assets.os.fsync', side_effect=OSError('disk fault')):
            with self.assertRaises(OSError):
                export_paper(self.store, tid, destination)
        self.assertEqual(list(destination.iterdir()), [protected])

    def test_pdf_export_downloads_locked_version_and_checks_magic(self):
        tid, _ = self.paper("HTML snapshot", ".html", {"id": "1706.03762v7"})
        raw = b"%PDF-test-only-transport"
        with patch("researchcheck.discovery.fetch", return_value=(raw, "https://arxiv.org/pdf/1706.03762v7")) as fetch:
            result = export_paper(self.store, tid, self.root / "pdfs", format="pdf")
        fetch.assert_called_once_with("https://arxiv.org/pdf/1706.03762v7")
        self.assertEqual(Path(result["path"]).suffix, ".pdf")
        self.assertEqual(Path(result["path"]).read_bytes(), raw)
        self.assertTrue(result["downloaded_pdf"])

    def test_html_error_page_never_saved_as_pdf(self):
        tid, _ = self.paper("HTML snapshot", ".html", {"id": "1706.03762v7"})
        destination = self.root / "pdfs"
        with patch("researchcheck.discovery.fetch", return_value=(b"<html>denied</html>", "https://arxiv.org/pdf/1706.03762v7")):
            with self.assertRaisesRegex(ValueError, "不是 PDF"):
                export_paper(self.store, tid, destination, format="pdf")
        self.assertFalse(destination.exists())

    def test_unpinned_version_does_not_download_different_current_pdf(self):
        tid, _ = self.paper("HTML snapshot", ".html", {"id": "1706.03762"})
        with patch("researchcheck.discovery.fetch") as fetch:
            with self.assertRaisesRegex(ValueError, "锁定版本"):
                export_paper(self.store, tid, self.root / "pdfs", format="pdf")
            fetch.assert_not_called()

    def test_symlink_source_and_destination_are_rejected(self):
        tid, source = self.paper("source")
        actual = self.root / "actual"
        actual.mkdir()
        link = self.root / "linked"
        link.symlink_to(actual, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "符号链接"):
            export_paper(self.store, tid, link)
        backup = self.root / "original"
        source.rename(backup)
        source.symlink_to(backup)
        with self.assertRaisesRegex(ValueError, "符号链接"):
            export_paper(self.store, tid, actual)

    def test_public_repo_check_is_unauthenticated_and_not_official_proof(self):
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = json.dumps({"full_name": "Org/Repo", "private": False,
                                                "license": {"spdx_id": "MIT"}}).encode()
        with patch("urllib.request.OpenerDirector.open", return_value=response) as transport:
            result = verify_repo("https://github.com/Org/Repo")
        self.assertEqual(result["status"], "public_repository")
        self.assertEqual(result["license_spdx"], "MIT")
        self.assertEqual(result["official_implementation"], "unverified")
        self.assertIsNone(transport.call_args.args[0].get_header("Authorization"))

    def test_repo_http_errors_and_missing_license_remain_unknown(self):
        with patch("urllib.request.OpenerDirector.open", side_effect=urllib.error.HTTPError(
                "https://api.github.com", 404, "Not Found", {}, None)):
            result = verify_repo("https://github.com/Org/Repo")
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["license_status"], "unknown")
        for url in ("https://evil.com/github.com/Org/Repo", "https://github.com/Org/Repo/issues", "http://github.com/Org/Repo"):
            with self.assertRaises(ValueError):
                verify_repo(url)


if __name__ == "__main__":
    unittest.main()
