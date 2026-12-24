"""The KeeFerence API must remain available without any model files."""
from __future__ import annotations
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
import urllib.error

ROOT = Path(__file__).resolve().parents[1] / 'engine/xolotl'
try:
    import jinja2, regex  # noqa: F401
    AVAILABLE = True
except ImportError:
    AVAILABLE = False


@unittest.skipUnless(AVAILABLE, 'server dependencies unavailable')
class EmptyStart(unittest.TestCase):
    def test_launcher_creates_valid_server_profile_without_models_and_preserves_it(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            root = home / 'KeeFerence'
            (root / '.venv/bin').mkdir(parents=True)
            py = root / '.venv/bin/python'
            py.write_text('#!/bin/sh\nexec ' + __import__('shlex').quote(sys.executable) + ' "$@"\n')
            py.chmod(0o755)
            server = root / 'engine/xolotl/serve/server.py'
            server.parent.mkdir(parents=True)
            server.write_text('import sys; assert "--lazy" in sys.argv\n')
            key = home / '.config/keeference/front-token.txt'
            key.parent.mkdir(parents=True)
            key.write_text('test-key')
            script = ROOT.parent.parent / 'deploy/run-keeference.sh'
            env = {**os.environ, 'HOME': str(home), 'KEEFERENCE_HOME': str(root)}
            subprocess.run(['sh', str(script)], env=env, check=True, capture_output=True)
            config = root / 'configs/keeference-server.json'
            cfg = json.loads(config.read_text())
            self.assertTrue(cfg['keeference_empty_start'])
            self.assertTrue(cfg['switch_on_request'])
            self.assertEqual(cfg['args'], [])
            cfg['allowed_hosts'] = ['preserve.example']
            config.write_text(json.dumps(cfg))
            subprocess.run(['sh', str(script)], env=env, check=True, capture_output=True)
            self.assertEqual(json.loads(config.read_text())['allowed_hosts'], ['preserve.example'])

    def test_empty_registry_starts_and_never_advertises_a_fake_model(self):
        with tempfile.TemporaryDirectory() as d, socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
            sock.close()
            cfg = Path(d) / 'keeference-server.json'
            cfg.write_text(json.dumps({'exe': str(Path(d) / 'missing-strata'), 'args': [],
                'model_name': 'keeference-unloaded', 'switch_on_request': True,
                'keeference_empty_start': True, 'open_browser': False}))
            env = dict(os.environ)
            env.pop('STRATA_API_KEY', None)
            env.pop('KEEFERENCE_ENGINE_LOG', None)
            proc = subprocess.Popen([sys.executable, str(ROOT / 'serve/server.py'), '--engine', 'strata',
                                     '--config', str(cfg), '--lazy', '--host', '127.0.0.1', '--port', str(port)],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
            try:
                url = f'http://127.0.0.1:{port}'
                for _ in range(100):
                    if proc.poll() is not None:
                        self.fail(f'server exited: {proc.returncode}')
                    try:
                        with urllib.request.urlopen(url + '/v1/models', timeout=1) as r:
                            data = json.load(r)
                        break
                    except OSError:
                        time.sleep(.1)
                else:
                    self.fail('server never became ready')
                self.assertEqual(data['data'], [])
                with urllib.request.urlopen(url + '/v1/strata/models', timeout=2) as r:
                    self.assertEqual(json.load(r)['data'], [])
                body = json.dumps({'messages': [{'role':'user','content':'hi'}], 'max_tokens':8}).encode()
                req = urllib.request.Request(url+'/v1/chat/completions',data=body,headers={'Content-Type':'application/json'})
                with self.assertRaises(urllib.error.HTTPError) as err:
                    urllib.request.urlopen(req, timeout=5)
                self.assertIn(err.exception.code, (400, 404, 503))
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
