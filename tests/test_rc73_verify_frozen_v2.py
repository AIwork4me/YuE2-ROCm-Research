import hashlib
import json
import os
from pathlib import Path
import tempfile
import sys
import unittest
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import rc73_verify_frozen_v2 as v2


class VerificationV2Tests(unittest.TestCase):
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
        self.stats = {'ctime_drift_events': [], 'retries': []}
        self.addCleanup(self.tmp.cleanup)

    def run_check(self, mapping=None, data=None):
        if data is not None:
            self.data = data
        raw = json.dumps(self.data).encode()
        self.manifest.write_bytes(raw)
        return v2.check(self.manifest, v2.blob_id(raw), self.expected_count(), mapping or {})

    def expected_count(self):
        return sum(len(r['file_manifest']) for r in self.data['roots'])

    def test_pristine(self):
        result = self.run_check()
        self.assertEqual(result['verdict'], 'PASS')
        self.assertEqual(result['counts']['verified'], 1)
        self.assertEqual(result['unique_physical_files'], 1)

    def test_tampered_same_length(self):
        self.file.write_bytes(b'xyz')
        result = self.run_check()
        self.assertEqual(result['counts']['modified'], 1)
        self.assertEqual(result['verdict'], 'FAIL')

    def test_missing(self):
        self.file.unlink()
        self.assertEqual(self.run_check()['counts']['missing'], 1)

    def test_wrong_manifest(self):
        self.run_check()
        with self.assertRaises(ValueError):
            v2.check(self.manifest, '0' * 40, 1, {})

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
            v2.check(self.manifest, v2.blob_id(raw), 1, {})

    def test_single_file_root(self):
        row = self.data['roots'][0]
        row['root'] = str(self.file)
        row['file_manifest']['.'] = row['file_manifest'].pop('audio.bin')
        self.assertEqual(self.run_check()['verdict'], 'PASS')

    def test_symlink_content_match(self):
        target = self.base / 'lib.bin'
        target.write_bytes(b'abc')
        self.file.unlink()
        self.file.symlink_to(target)
        result = self.run_check()
        self.assertEqual(result['counts']['verified_symlink'], 1)
        self.assertEqual(result['counts']['verified'], 0)
        self.assertEqual(result['verdict'], 'PASS')
        self.assertEqual(result['symlink_entries'][0]['detail']['resolved'], str(target))
        self.assertFalse(result['symlink_entries'][0]['detail']['resolved_inside_root'])
        self.assertEqual(result['unique_physical_files'], 1)

    def test_symlink_content_mismatch(self):
        target = self.base / 'lib.bin'
        target.write_bytes(b'xyz')
        self.file.unlink()
        self.file.symlink_to(target)
        result = self.run_check()
        self.assertEqual(result['counts']['modified'], 1)
        self.assertEqual(result['verdict'], 'FAIL')

    def test_symlink_to_directory_is_error(self):
        target = self.base / 'adir'
        target.mkdir()
        self.file.unlink()
        self.file.symlink_to(target)
        self.assertEqual(self.run_check()['counts']['error'], 1)

    def test_aliased_symlinks_dedupe_physical_files(self):
        target = self.root / 'real.bin'
        target.write_bytes(b'abc')
        row = self.data['roots'][0]
        row['files'] = 3
        row['file_manifest'] = {
            'real.bin': {'size': 3, 'sha256': hashlib.sha256(b'abc').hexdigest()},
            'alias1': {'size': 3, 'sha256': hashlib.sha256(b'abc').hexdigest()},
            'alias2': {'size': 3, 'sha256': hashlib.sha256(b'abc').hexdigest()},
        }
        (self.root / 'alias1').symlink_to(target)
        (self.root / 'alias2').symlink_to(target)
        self.data['total_files'] = 3
        result = self.run_check()
        self.assertEqual(result['counts']['verified_symlink'], 2)
        self.assertEqual(result['unique_physical_files'], 1)
        self.assertEqual(result['verdict'], 'PASS')

    def test_ctime_drift_is_advisory_not_failure(self):
        real_stat = os.stat
        counter = {'n': 0}

        def drifting_stat(p, *a, **kw):
            s = real_stat(p, *a, **kw)
            counter['n'] += 1
            class Wrapped:
                pass
            w = Wrapped()
            for attr in ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns',
                         'st_ctime_ns', 'st_atime_ns', 'st_mode'):
                setattr(w, attr, getattr(s, attr))
            w.st_ctime_ns = s.st_ctime_ns + counter['n'] * 1000
            return w

        with mock.patch('os.stat', side_effect=drifting_stat):
            result = self.run_check()
        self.assertEqual(result['counts']['verified'], 1)
        self.assertEqual(result['verdict'], 'PASS')
        self.assertEqual(len(result['ctime_drift_events']), 1)

    def test_transient_oserror_retry(self):
        real_fstat = os.fstat
        counter = {'n': 0}

        def flaky_fstat(fd):
            counter['n'] += 1
            if counter['n'] == 1:
                raise OSError('transient NFS hiccup')
            return real_fstat(fd)

        with mock.patch('os.fstat', side_effect=flaky_fstat), \
             mock.patch.object(v2.time, 'sleep', lambda s: None):
            result = self.run_check()
        self.assertEqual(result['counts']['verified'], 1)
        self.assertEqual(len(result['transient_retries']), 1)
        self.assertEqual(result['verdict'], 'PASS')


if __name__ == '__main__':
    unittest.main()
