"""Register a text-only Strata SQ-15 Inkling card with native two-GPU layer split."""
import argparse
import json
import os
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--engine', type=Path, required=True)
p.add_argument('--pack', type=Path, required=True)
p.add_argument('--tokenizer', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
p.add_argument('--context', type=int, default=262144)
p.add_argument('--gpus', nargs=2, type=int, default=[0, 1])
a = p.parse_args()
engine, pack, tok = (path.resolve() for path in (a.engine, a.pack, a.tokenizer))
if not engine.is_file() or not os.access(engine, os.X_OK):
    p.error(f'engine not executable: {engine}')
if not pack.is_file() or pack.suffix != '.strata':
    p.error(f'expected a local .strata pack: {pack}')
for file in ('vocab.json', 'merges.txt', 'token_type.json', 'tokenizer.json'):
    if not (tok / file).is_file():
        p.error(f'missing tokenizer file: {tok / file}')
if not 1024 <= a.context <= 524288 or min(a.gpus) < 0 or len(set(a.gpus)) != 2:
    p.error('choose two distinct GPU indices and a context of 1024–524288')
cfg = dict(exe=str(engine), cwd=str(pack.parent), tokenizer=str(tok), arch='inkling2_loop',
           model_name='inkling-2-mini-sq15', display_name='Inkling 2 Mini SQ-15 (Strata · 2 GPUs)',
           runtime='strata-inkling-native', gpu=a.gpus, layer_split='auto',
           args=['--native', str(pack), '--max-context', str(a.context), '--gpus', '2',
                 '--layer-split', 'auto', '--kv', 'k8v4', '--draft', 'off'],
           sampling=dict(temperature=1.0, top_p=1.0, top_k=64))
fd = os.open(a.out, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
with os.fdopen(fd, 'w') as f:
    json.dump(cfg, f, indent=2)
    f.write('\n')
