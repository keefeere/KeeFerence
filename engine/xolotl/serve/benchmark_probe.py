"""Measurements for restart benchmarks, independent of the tuning decision."""
import statistics
import time


def long_prompt(svc, ids, prompt, target):
    # Insert ordinary text tokens inside the user turn, leaving the template suffix intact.
    alt = svc.encode_prompt([{'role': 'user', 'content': 'Notes:\n' + prompt}], None, {'enable_thinking': False})
    split = next((i for i, (a, b) in enumerate(zip(ids, alt)) if a != b), None)
    filler = svc.tok.encode(''.join(f'Record {i}: the parcel arrived at noon.\n' for i in range(512)))
    pad = target - len(ids)
    if split is None or not filler or pad <= 0:
        raise ValueError('Cannot build long-context benchmark prompt')
    return ids[:split] + (filler * (pad // len(filler) + 1))[:pad] + ids[split:]


def generate(engine, ids, max_new, cancel):
    start = time.monotonic()
    first = None
    tokens = []
    for t in engine.generate(ids, max_new, {'temperature': 0, 'strata_checkpoint': False}, cancel):
        if t is not None:
            if first is None:
                first = time.monotonic()
            tokens.append(t)
    end = time.monotonic()
    last = engine.last or {}
    ms = last.get('prompt_ms') or 0
    read = last.get('prompt_read', len(ids) - (last.get('reused') or 0))
    return tokens, {'ttft_ms': (first-start)*1000 if first is not None else None,
                    'prompt_tok_s': read*1000/ms if read and ms > 0 else None,
                    'sustained_decode_tok_s': (len(tokens)-1)/(end-first) if len(tokens)>1 and end>first else None}


def summarize(rows):
    metrics = {k: statistics.median(values) for k in ('prompt_tok_s', 'ttft_ms', 'cold_ttft_ms', 'warm_ttft_ms', 'load_ms', 'warm_decode_tok_s', 'sustained_decode_tok_s')
               if (values := [t[k] for t in rows if t.get(k) is not None])}
    memory = dict(rows[0]['memory'])
    for key in ('ram_peak_bytes', 'vram_peak_bytes', 'ram_free_bytes', 'vram_free_bytes'):
        values = [t['memory'][key] for t in rows if key in t['memory']]
        if values:
            memory[key] = (max if 'peak' in key else min)(values)
    return {**metrics, 'memory': memory, 'prefix_pass': all(t['prefix_pass'] for t in rows)}
