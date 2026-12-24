"""The deployment script must never overwrite live model configs."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class SyncTests(unittest.TestCase):
    def test_code_and_runtime_configs_are_separate(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / 'deploy').mkdir()
            (root / 'configs').mkdir()
            (root / 'bin').mkdir()
            (root / 'deploy/sync-remote.sh').write_bytes((ROOT / 'deploy/sync-remote.sh').read_bytes())
            (root / 'configs/keefer-live.json').write_text('{}')
            (root / 'source with spaces.py').write_text('pass')
            (root / 'untracked.py').write_text('pass')
            subprocess.run(['git', 'init', '-q', str(root)], check=True)
            subprocess.run(['git', '-C', str(root), 'add', 'deploy/sync-remote.sh', 'configs/keefer-live.json', 'source with spaces.py'], check=True)
            log = root / 'calls'
            (root / 'bin/rsync').write_text('''#!/usr/bin/env python3
import os,sys,json
with open(os.environ['SYNC_TEST_LOG'],'a') as f:
 f.write(json.dumps({'args':sys.argv[1:],'files':sys.stdin.buffer.read().decode().split('\\0')})+'\\n')
''')
            (root / 'bin/ssh').write_text('#!/bin/sh\nexit 0\n')
            for p in (root / 'bin').iterdir():
                p.chmod(0o755)
            env = {**os.environ, 'PATH': str(root / 'bin') + ':' + os.environ['PATH'], 'SYNC_TEST_LOG': str(log)}
            subprocess.run(['bash', str(root / 'deploy/sync-remote.sh'), 'testhost'], cwd=root, env=env, check=True, capture_output=True)
            import json
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual(len(calls), 2)
            self.assertIn('source with spaces.py', calls[0]['files'])
            self.assertNotIn('configs/keefer-live.json', calls[0]['files'])
            self.assertNotIn('untracked.py', calls[0]['files'])
            self.assertIn('--ignore-existing', calls[1]['args'])
            self.assertEqual([x for x in calls[1]['files'] if x], ['configs/keefer-live.json'])
            self.assertNotIn('--delete', calls[0]['args'] + calls[1]['args'])
