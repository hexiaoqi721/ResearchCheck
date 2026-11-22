import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from researchcheck.discovery import acquire, choose, discover, parse_feed, validate_url

FEED = b'''<feed xmlns="http://www.w3.org/2005/Atom"><entry>
<id>http://arxiv.org/abs/1706.03762v7</id><title>Attention Is All You Need</title>
<author><name>Author</name></author><summary>Abstract only</summary>
</entry></feed>'''


class DiscoveryTests(unittest.TestCase):
    def test_title_search_and_identity(self):
        with patch('researchcheck.discovery.fetch', return_value=(FEED, 'https://export.arxiv.org/api/query')):
            result = discover('Attention Is All You Need')
        self.assertEqual(choose(result)['id'], '1706.03762v7')
        self.assertIsNone(choose(dict(result, query='Some other paper')))
        self.assertEqual(choose(result, '1706.03762v7')['authors'], ['Author'])
        with self.assertRaises(ValueError):
            choose(result, '../../bad')

    def test_ambiguous_title_requires_selection(self):
        c = parse_feed(FEED, 'Attention Is All You Need')[0]
        self.assertIsNone(choose({'query': c['title'], 'candidates': [c, dict(c, id='1706.03762v6')]}))

    def test_untrusted_urls_and_xml_rejected(self):
        for url in ['http://arxiv.org/pdf/a', 'https://localhost/a', 'https://arxiv.org.evil/a',
                    'file:///etc/passwd', 'https://' + 'u:p' + '@arxiv.org/a', 'https://arxiv.org:8000/a']:
            with self.assertRaises(ValueError):
                validate_url(url)
        with self.assertRaises(ValueError):
            parse_feed(b'<!DOCTYPE a><feed/>', 'test')

    def test_abstract_never_substitutes_for_fulltext(self):
        c = parse_feed(FEED, 'Attention Is All You Need')[0]
        with tempfile.TemporaryDirectory() as temp, patch('researchcheck.discovery.fetch',
                return_value=(b'<html>Abstract only</html>', 'https://arxiv.org/abs/1706.03762v7')):
            with self.assertRaisesRegex(ValueError, 'unavailable.json'):
                acquire(c, Path(temp))
            self.assertTrue(list(Path(temp).rglob('unavailable.json')))
            self.assertFalse(list(Path(temp).rglob('source.json')))

    def test_acquisition_preserves_origin_hash_and_readable_units(self):
        c = parse_feed(FEED, 'Attention Is All You Need')[0]
        html = ('<article class="ltx_document"><h1>Title</h1><p>' +
                'Research methods and experimental evidence. ' * 80 + '</p></article>').encode()
        with tempfile.TemporaryDirectory() as temp, patch('researchcheck.discovery.fetch',
                return_value=(html, 'https://arxiv.org/html/1706.03762v7')):
            path, source = acquire(c, Path(temp))
            self.assertEqual(path.read_bytes(), html)
            self.assertEqual(len(source['sha256']), 64)
            self.assertIn('fulltext', source['coverage'])
