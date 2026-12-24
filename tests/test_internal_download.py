import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import sys
ROOT = Path(__file__).resolve().parents[1] / 'engine/xolotl'
sys.path.insert(0, str(ROOT))
from tools import keeference_fetch as fetch


class InternalFetchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dest = Path(self.tmp.name)
        self.data = b'verified test payload'
        self.item = {'path':'sub/model.gguf','size':len(self.data),'sha256':hashlib.sha256(self.data).hexdigest()}
        self.spec = {'repo':'owner/repo','revision':'a'*40,'files':[self.item]}

    def test_resumable_transfer_and_existing_verified_file(self):
        def download(url, partial, *, size, sha256, progress):
            self.assertIn('/owner/repo/resolve/' + 'a'*40 + '/sub/model.gguf', url)
            partial.write_bytes(self.data)
            progress(size, size)
            return partial
        with patch.object(fetch.transfer, 'download', side_effect=download) as transfer:
            fetch.run(self.spec, self.dest)
            self.assertEqual(transfer.call_count, 1)
            self.assertEqual((self.dest/'sub/model.gguf').read_bytes(), self.data)
            fetch.run(self.spec, self.dest)
            self.assertEqual(transfer.call_count, 1)

    def test_never_overwrites_an_existing_different_file(self):
        (self.dest/'sub').mkdir()
        (self.dest/'sub/model.gguf').write_bytes(b'user data')
        with self.assertRaisesRegex(ValueError, 'not overwriting'):
            fetch.run(self.spec, self.dest)
        self.assertEqual((self.dest/'sub/model.gguf').read_bytes(), b'user data')

    def test_rejects_traversal_unpinned_and_unknown_hash(self):
        for change in ({'path':'../outside'}, {'sha256':'wrong'}, {'size':0}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                fetch.run({**self.spec, 'files':[{**self.item, **change}]}, self.dest)
        with self.assertRaises(ValueError):
            fetch.run({**self.spec, 'revision':'main'}, self.dest)

    def test_per_file_source_and_local_name(self):
        """A drafter from the original model's repository; Unsloth's `*.gguf_file` saved under the name engines read."""
        other = {**self.item, 'repo': 'lab/drafter', 'revision': 'b' * 40, 'path': 'mtp.safetensors'}
        renamed = {**self.item, 'path': 'Old_Support/model.gguf_file', 'as': 'model.gguf'}
        urls = []

        def download(url, partial, *, size, sha256, progress):
            urls.append(url)
            partial.write_bytes(self.data)
            return partial
        with patch.object(fetch.transfer, 'download', side_effect=download):
            fetch.run({**self.spec, 'files': [renamed, other]}, self.dest)
        self.assertEqual(['https://huggingface.co/owner/repo/resolve/' + 'a' * 40 + '/Old_Support/model.gguf_file',
                          'https://huggingface.co/lab/drafter/resolve/' + 'b' * 40 + '/mtp.safetensors'], urls)
        self.assertEqual(self.data, (self.dest / 'model.gguf').read_bytes())
        self.assertFalse((self.dest / 'Old_Support').exists())
        self.assertTrue((self.dest / 'mtp.safetensors').is_file())

    def test_a_bad_later_file_stops_before_anything_is_fetched(self):
        with patch.object(fetch.transfer, 'download') as transfer:
            for bad in ({'revision': 'main'}, {'as': '../x.gguf'}, {'repo': 'not a repo'}):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    fetch.run({**self.spec, 'files': [self.item, {**self.item, 'path': 'b.gguf', **bad}]}, self.dest)
            transfer.assert_not_called()
