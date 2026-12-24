"""Capture an Nsight Systems trace of warm native Inkling decode only.

The prefix is prefilled once outside the capture window, then `nsys start/stop`
brackets a single decode request.  No services or configs are changed.
"""
import argparse
import json
import random
import subprocess
from pathlib import Path

from serve import inkling, server

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('config', type=Path)
p.add_argument('--nsys', required=True)
p.add_argument('--out', type=Path, required=True, help='report path without extension')
p.add_argument('--prompt-size', type=int, default=30000)
p.add_argument('--max-tokens', type=int, default=128)
p.add_argument('--no-dspark', action='store_true')
p.add_argument('--env', action='append', default=[], help='extra KEY=VALUE for the engine')
a = p.parse_args()
cfg = json.loads(a.config.read_text())
tok, _, _ = server.model_tokenizer(cfg, strict=True)
flags = list(cfg['args'])
if a.no_dspark and '--dspark' in flags:
    at = flags.index('--dspark')
    del flags[at:at + 2]

r = random.Random(7)
words = 'oak boat hill grass cedar bird wall road stone lake dog cat mist leaf sky cloud rain sand berry lily'.split()
messages = [{'role': 'system', 'content': 'Ignore this padding. ' + ' '.join(r.choices(words, k=a.prompt_size))},
            {'role': 'user', 'content': 'Write a complete Python module that implements a thread-safe LRU cache with tests. Write code only.'}]
ids = tok.encode(inkling.render(messages, [], reasoning_effort=0.2), parse_special=True)

env = server.child_env(cfg)
env['XOLOTL_INKLING_PARK_PREFIXES'] = '0'
for kv in a.env:
    k, v = kv.split('=', 1)
    env[k] = v
session = 'inkprof'
a.out.parent.mkdir(parents=True, exist_ok=True)
cmd = [a.nsys, 'launch', f'--session-new={session}', '--trace=cuda,osrt', '--cuda-graph-trace=node',
       cfg['exe'], '--serve', *flags]
err = (a.out.parent / (a.out.name + '.engine.log')).open('w')
child = subprocess.Popen(cmd, env=env, cwd=cfg.get('cwd'), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=err, text=True)


def gen(limit):
    child.stdin.write(f'GEN {limit} temperature=1 top_k=64 top_p=1 seed=23 ' + ','.join(map(str, ids)) + '\n')
    child.stdin.flush()
    for line in child.stdout:
        if line.startswith('ERR '):
            raise RuntimeError(line.strip())
        if line.startswith('DONE '):
            f = line.split()
            return dict(output=int(f[1]), prompt=int(f[2]), prefill_ms=float(f[3]), decode_ms=float(f[4]),
                        reused=int(f[8]), tok_s=round(int(f[1]) * 1000 / max(float(f[4]), 0.01), 2))
    raise RuntimeError('missing DONE')


try:
    for line in child.stdout:
        if line.startswith('READY '):
            break
    else:
        raise RuntimeError('engine never ready')
    print('warm', json.dumps(gen(1)), flush=True)
    print('pre ', json.dumps(gen(a.max_tokens)), flush=True)  # lazy allocations/JIT outside capture
    subprocess.run([a.nsys, 'start', f'--session={session}', '-o', str(a.out), '--force-overwrite=true',
                    '--sample=none', '--cpuctxsw=none'], check=True)
    print('cap ', json.dumps(gen(a.max_tokens)), flush=True)
    subprocess.run([a.nsys, 'stop', f'--session={session}'], check=True)
finally:
    if child.poll() is None:
        child.stdin.close()
        try:
            child.wait(timeout=20)
        except subprocess.TimeoutExpired:
            child.terminate()
            child.wait(timeout=10)
    subprocess.run([a.nsys, 'shutdown', f'--session={session}'], check=False,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
