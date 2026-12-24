"""Managed llama.cpp runtime for the verified dual-CUDA Inkling text profile."""
from __future__ import annotations

import contextlib
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import tempfile
import time

RUNTIME = 'inkling-llama'
ARCH = 'inkling2_loop'
CONTEXT = 4096  # backward-compatible fallback for existing card configs
CONTEXTS = (4096, 8192, 16384, 32768, 65536, 131072, 262144)
CACHE_TYPES = ('auto', 'f16', 'q8_0')


def memory(cfg: dict) -> tuple[int, str, int]:
    ctx = cfg.get('inkling_context', CONTEXT)
    kv = cfg.get('inkling_kv', 'auto')
    if type(ctx) is not int or ctx not in CONTEXTS or kv not in CACHE_TYPES:
        raise ValueError('Invalid Inkling context or KV cache format')
    if kv == 'auto':
        kv = 'q8_0' if ctx >= 131072 else 'f16'
    return ctx, kv, 128 if ctx <= 8192 else 16

CHAT_FIELDS = frozenset("""
    messages stream stream_options max_tokens max_completion_tokens temperature top_p top_k min_p seed stop
    presence_penalty frequency_penalty repetition_penalty logprobs top_logprobs response_format
    tools tool_choice parallel_tool_calls reasoning_effort chat_template_kwargs
""".split())


EFFORTS = ('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max')
SAMPLING = {
    'temperature': ('Temperature', 0.8, 0.0, 2.0),
    'top_p': ('Top P', 0.95, 0.0, 1.0),
    'top_k': ('Top K', 40, 0, 200),
    'min_p': ('Min P', 0.05, 0.0, 1.0),
}


def options(cfg: dict) -> list[dict]:
    values = cfg.get('inkling_generation') or {}
    return [dict(name='thinking', label='Thinking', kind='choice', choices=list(EFFORTS),
                 default='high', value=values.get('thinking', 'high'),
                 help='Default reasoning effort when the request does not specify one')] + [
        dict(name=key, label=label, kind='integer' if isinstance(default, int) else 'decimal',
             min=lo, max=hi, default=default, value=values.get(key, default),
             help='Default when the request does not specify this parameter')
        for key, (label, default, lo, hi) in SAMPLING.items()
    ] + [
        dict(name='max_context', label='Context length', kind='integer', choices=list(CONTEXTS),
             choice_labels=[f'{ctx // 1024}K' for ctx in CONTEXTS],
             min=CONTEXTS[0], max=CONTEXTS[-1], default=262144, value=cfg.get('inkling_context', CONTEXT),
             help='Allocated tokens; changing this reloads the model'),
        dict(name='kv', label='KV cache precision', kind='choice', choices=list(CACHE_TYPES),
             default='auto', value=cfg.get('inkling_kv', 'auto'),
             help='Auto uses Q8 at 128K and above; F16 at shorter contexts. Both GPUs remain required.'),
    ]


def apply_options(cfg: dict, values: dict) -> dict:
    cfg = dict(cfg)
    out = dict(cfg.get('inkling_generation') or {})
    for key, value in values.items():
        if key in ('max_context', 'kv'):
            cfg['inkling_context' if key == 'max_context' else 'inkling_kv'] = value
            continue
        if key == 'thinking':
            if value not in EFFORTS:
                raise ValueError('Invalid Inkling reasoning effort')
        elif key in SAMPLING:
            label, default, lo, hi = SAMPLING[key]
            if (type(value) not in (int, float) or not lo <= value <= hi
                    or (isinstance(default, int) and type(value) is not int)):
                raise ValueError(f'{label} must be between {lo} and {hi}')
        else:
            raise ValueError(f'Unsupported Inkling option: {key}')
        out[key] = value
    memory(cfg)
    return {**cfg, 'inkling_generation': out}


def chat_payload(req: dict, name: str, defaults: dict) -> dict:
    payload = {k: defaults.get(k, spec[1]) for k, spec in SAMPLING.items()}
    payload.update({k: v for k, v in req.items() if k in CHAT_FIELDS})
    kwargs = payload.get('chat_template_kwargs', {})
    if not isinstance(kwargs, dict):
        raise ValueError('chat_template_kwargs must be an object')
    effort = payload.pop('reasoning_effort', defaults.get('thinking', 'high'))
    payload['chat_template_kwargs'] = {'reasoning_effort': effort, **kwargs}
    payload['model'] = name
    if payload.get('stream'):
        payload['timings_per_token'] = True  # real decode counts for the Monitor
    return payload


def validate_chat(req: dict, *, images: bool = False) -> None:
    messages = req.get('messages')
    if not isinstance(messages, list) or not messages:
        raise ValueError('Inkling requires a non-empty messages array')
    for msg in messages:
        if not isinstance(msg, dict):
            raise ValueError('Each Inkling message must be an object')
        content = msg.get('content')
        if content is None or isinstance(content, str):
            continue
        if not isinstance(content, list):
            raise ValueError('Invalid Inkling message content')
        for part in content:
            if isinstance(part, dict):
                if part.get('type') == 'text' and isinstance(part.get('text'), str):
                    continue
                image = part.get('image_url')
                url = image.get('url') if isinstance(image, dict) else None
                if images and part.get('type') == 'image_url' and isinstance(url, str) and re.fullmatch(
                    r'data:image/(?:png|jpeg|webp);base64,[A-Za-z0-9+/]+={0,2}', url
                ):
                    continue
            raise ValueError('Inkling accepts text and inline PNG, JPEG or WebP images' if images
                             else 'Inkling currently supports text input only')


class Backend:
    max_context = CONTEXT
    batch = 1

    def __init__(self, cfg: dict, *, lazy: bool):
        cwd = Path(cfg.get('cwd') or '.')
        self.exe = (cwd / cfg['exe']).resolve()
        args = cfg.get('args')
        if not isinstance(args, list) or len(args) != 2 or args[0] != '--model':
            raise ValueError('Inkling requires exactly one --model argument')
        self.model = (cwd / args[1]).resolve()
        if not self.model.is_file():
            raise ValueError(f'Inkling GGUF is missing: {self.model}')
        if not os.access(self.exe, os.X_OK):
            raise ValueError(f'Inkling executable is missing or not executable: {self.exe}')
        self.name = str(cfg['model_name'])
        self.generation = dict(cfg.get('inkling_generation') or {})
        self.max_context, self.kv, self.microbatch = memory(cfg)
        self.mmproj = (cwd / cfg['inkling_mmproj']).resolve() if cfg.get('inkling_mmproj') else None
        if self.mmproj and not self.mmproj.is_file():
            raise ValueError(f'Inkling projector is missing: {self.mmproj}')
        self.supports_images = self.mmproj is not None
        self.env = {k: v for k, v in os.environ.items() if not k.startswith('LLAMA_')}
        self.env['LD_LIBRARY_PATH'] = os.pathsep.join(map(str, cfg.get('lib_dirs') or []))
        self.env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        devices = cfg.get('inkling_cuda_devices') or ['0', '1']
        if (not isinstance(devices, list) or len(devices) != 2 or devices[0] == devices[1]
                or any(not isinstance(d, str) or not re.fullmatch(r'(?:[0-9]+|GPU-[a-fA-F0-9-]+)', d)
                       for d in devices)):
            raise ValueError('Inkling requires two distinct CUDA device indices or UUIDs')
        self.env['CUDA_VISIBLE_DEVICES'] = ','.join(devices)
        self.proc = None
        self.placement_mib = ()
        if not lazy:
            self.restart()

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def unload(self) -> None:
        proc, self.proc = self.proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

    close = unload

    def restart(self) -> None:
        self.unload()
        self.placement_mib = ()
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            self.port = sock.getsockname()[1]
        self.key = secrets.token_urlsafe(32)
        env = {**self.env, 'LLAMA_API_KEY': self.key}
        cmd = [str(self.exe), '--model', str(self.model), '--alias', self.name,
               '--host', '127.0.0.1', '--port', str(self.port), '--device', 'CUDA0,CUDA1',
               '--split-mode', 'layer', '--tensor-split', '40,60', '--n-gpu-layers', 'all',
               '--fit', 'off', '--ctx-size', str(self.max_context), '--parallel', '1',
               '--batch-size', str(self.microbatch), '--ubatch-size', str(self.microbatch),
               '--cache-type-k', self.kv, '--cache-type-v', self.kv,
               '--flash-attn', 'on' if self.kv == 'q8_0' else 'off', '--jinja',
               '--verbosity', '4']
        if self.mmproj:
            cmd.extend(['--mmproj', str(self.mmproj)])
        with tempfile.TemporaryFile() as output:
            self.proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=output, stderr=output)
            try:
                deadline = time.monotonic() + 160
                while self.alive() and time.monotonic() < deadline:
                    if self._healthy():
                        # pread does not change the offset shared with the child.
                        log = os.pread(output.fileno(), 1024 * 1024, 0).decode(errors='replace')
                        by_gpu = {int(i): float(size) for i, size in re.findall(
                            r'CUDA([01])\s+model buffer size\s*=\s*([\d.]+) MiB', log)}
                        layers = re.search(r'offloaded (\d+)/(\d+) layers to GPU', log)
                        if (set(by_gpu) != {0, 1} or min(by_gpu.values()) < 1024
                                or not layers or layers[1] != layers[2]):
                            raise RuntimeError('Inkling did not fully offload layers across both CUDA devices')
                        self.placement_mib = by_gpu[0], by_gpu[1]
                        print(f'[inkling] verified CUDA0/CUDA1 weight buffers: {self.placement_mib} MiB', flush=True)
                        return
                    time.sleep(0.25)
                length = os.fstat(output.fileno()).st_size
                tail = os.pread(output.fileno(), 4096, max(0, length - 4096)).decode(errors='replace')
                raise RuntimeError('Inkling did not start: ' + ' | '.join(tail.splitlines()[-5:]))
            except BaseException:
                self.unload()
                raise

    def _healthy(self) -> bool:
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=1)
        try:
            headers = {'Authorization': f'Bearer {self.key}'}
            conn.request('GET', '/health', headers=headers)
            health = conn.getresponse()
            health.read()
            if health.status != 200:
                return False
            conn.request('GET', '/v1/models', headers=headers)
            resp = conn.getresponse()
            return resp.status == 200 and any(m.get('id') == self.name for m in json.load(resp).get('data', []))
        except (OSError, ValueError, http.client.HTTPException):
            return False
        finally:
            conn.close()

    @contextlib.contextmanager
    def chat(self, req: dict):
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=120)
        try:
            body = json.dumps(chat_payload(req, self.name, self.generation)).encode()
            conn.request('POST', '/v1/chat/completions', body, {'Content-Type': 'application/json',
                         'Authorization': f'Bearer {self.key}'})
            yield conn.getresponse()
        finally:
            conn.close()
