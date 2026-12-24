"""Create a native Xolotl Inkling lab config; never overwrite an existing card.

Upstream bb566744 uses one CUDA backend for Inkling. This config is a diagnostic
single-GPU profile, not a replacement for KeeFerence's required dual-GPU card.
"""
import argparse
import json
import os
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--engine', required=True, type=Path)
p.add_argument('--assets', required=True, type=Path)
p.add_argument('--out', required=True, type=Path)
p.add_argument('--gpu', type=int, default=0)
p.add_argument('--context', type=int, default=262144)
p.add_argument('--dspark', action='store_true')
a = p.parse_args()
engine, assets = a.engine.resolve(), a.assets.resolve()
weights = assets / 'Inkling-2-Mini-XQ-Uncensored.gguf'
projector = assets / 'mmproj-Inkling-2-Mini-XQ-Uncensored-F16.gguf'
draft = assets / 'Inkling-2-Mini-XQ-Uncensored-DSpark-BF16.gguf'
tok = assets / 'tokenizer'
for path in [engine, weights, projector, tok / 'vocab.json', tok / 'tokenizer.json',
             tok / 'merges.txt', tok / 'token_type.json', *([draft] if a.dspark else [])]:
    if not path.is_file():
        p.error(f'missing {path}')
if not os.access(engine, os.X_OK):
    p.error(f'not executable: {engine}')
if not 1024 <= a.context <= 524288:
    p.error('context must be between 1024 and 524288')
args = ['--native', str(weights), '--context', str(a.context), '--kv-type', 'k8v4', '--mmproj', str(projector)]
if a.dspark:
    args += ['--dspark', str(draft)]
cfg = dict(exe=str(engine), cwd=str(assets), args=args, tokenizer=str(tok), arch='inkling2_loop',
           model_name='inkling-2-mini-xq-native', gpu=a.gpu, image_pad='<|unused_200054|>',
           vision_start='<|content_image|>', vision=dict(in_engine=True, max_tokens=1024),
           sampling=dict(temperature=1.0, top_p=1.0, top_k=64))
fd = os.open(a.out, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
with os.fdopen(fd, 'w') as f:
    json.dump(cfg, f, indent=2)
    f.write('\n')
