import hashlib
import json
from pathlib import Path
import tempfile
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from rc73_verify_frozen import blob_id, check


class VerificationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name).resolve()
        self.root = self.base / 'evidence'
        self.root.mkdir()
        self.file = self.root / 'audio.bin'
        self.file.write_bytes(b'abc')
        self.manifest = self.base / 'manifest.json'
        self.data = {'schema': 'rc72/frozen_evidence_manifest/1', 'total_files': 1,
                     'roots': [{'root': str(self.root), 'exists': True, 'files': 1,
                                'file_manifest': {'audio.bin': {'size': 3, 'sha256': hashlib.sha256(b'abc').hexdigest()}}}]}
        self.addCleanup(self.tmp.cleanup)

    def run_check(self, mapping=None):
        raw = json.dumps(self.data).encode()
        self.manifest.write_bytes(raw)
        return check(self.manifest, blob_id(raw), 1, mapping or {})

    def test_pristine(self):
        self.assertEqual(self.run_check()['verdict'], 'PASS')

    def test_tampered_same_length(self):
        self.file.write_bytes(b'xyz')
        self.assertEqual(self.run_check()['counts']['modified'], 1)

    def test_missing(self):
        self.file.unlink()
        self.assertEqual(self.run_check()['counts']['missing'], 1)

    def test_wrong_manifest(self):
        self.run_check()
        with self.assertRaises(ValueError):
            check(self.manifest, '0' * 40, 1, {})

    def test_wrong_total(self):
        self.data['total_files'] = 2
        with self.assertRaises(ValueError):
            self.run_check()

    def test_path_escape(self):
        row = self.data['roots'][0]['file_manifest']
        row['../outside'] = row.pop('audio.bin')
        self.assertEqual(self.run_check()['counts']['error'], 1)

    def test_relocated_root(self):
        dest = self.base / 'moved'
        self.root.rename(dest)
        self.assertEqual(self.run_check({str(self.root): str(dest)})['verdict'], 'PASS')

    def test_duplicate_json_key(self):
        raw = b'{"total_files":1,"total_files":1}'
        self.manifest.write_bytes(raw)
        with self.assertRaises(ValueError):
            check(self.manifest, blob_id(raw), 1, {})

    def test_symlink(self):
        dest = self.base / 'outside'
        self.file.rename(dest)
        self.file.symlink_to(dest)
        self.assertEqual(self.run_check()['counts']['error'], 1)

    def test_single_file_root(self):
        row = self.data['roots'][0]
        row['root'] = str(self.file)
        row['file_manifest']['.'] = row['file_manifest'].pop('audio.bin')
        self.assertEqual(self.run_check()['verdict'], 'PASS')


if __name__ == '__main__':
    unittest.main()
