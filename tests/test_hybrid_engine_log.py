from pathlib import Path
import os
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1] / 'engine' / 'xolotl'
sys.path.insert(0, str(ROOT))
from serve.engine_log import RotatingEngineLog


class EngineLogTests(unittest.TestCase):
    def test_rotation_retention_and_private_permissions(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'logs' / 'engine.log'
            log = RotatingEngineLog(str(path), max_bytes=100, backups=2)
            try:
                for i in range(20):
                    log.write(f'line {i} ' + 'x' * 30 + '\n')
                log.flush()
                self.assertLessEqual(len(list(path.parent.glob('engine.log*'))), 3)
                self.assertTrue((path.parent / 'engine.log.1').is_file())
                self.assertIn('line 19', path.read_text())
                self.assertEqual(0o600, path.stat().st_mode & 0o777)
            finally:
                log.close()

    def test_pipe_is_drained_and_flushed(self):
        with tempfile.TemporaryDirectory() as d:
            r, w = os.pipe()
            log = RotatingEngineLog(str(Path(d) / 'engine.log'))
            log.follow(os.fdopen(r, 'r'))
            os.write(w, b'conversation cache: parked 3 tokens; parked=1 bytes=42\n')
            os.close(w)
            log.close()
            self.assertIn('parked=1', Path(log.path).read_text())
