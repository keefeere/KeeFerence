"""Compare native XQ draft settings on a free GPU; no services/configs are changed."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time

from serve import inkling, server

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('config', type=Path)
p.add_argument('--log-dir', type=Path, required=True)
p.add_argument('--prompt-size', type=int, default=8192)
p.add_argument('--max-tokens', type=int, default=384)
p.add_argument('--tasks', nargs='+', choices=['code', 'ukrainian'], default=['code', 'ukrainian'])
p.add_argument('--temperatures', type=float, nargs='+', default=[1.0])
p.add_argument('--warm', action='store_true', help='Prime the prefix once before measuring each task')
p.add_argument('--repeat', type=int, default=1, help='Repeat measured requests with the same seed')
p.add_argument('--profiles', nargs='+', default=['off', '7', '4', '4-adapt'])
a = p.parse_args()
cfg = json.loads(a.config.read_text())
tok, _, _ = server.model_tokenizer(cfg, strict=True)
args = list(cfg['args'])
draft_flag = '--dspark' if '--dspark' in args else '--draft'   # --draft: maya-ik2
if draft_flag not in args:
    p.error('config needs the installed --dspark / --draft file')


def prompt(task):
    r = random.Random(7)
    words = 'oak boat hill grass cedar bird wall road stone lake dog cat mist leaf sky cloud rain sand berry lily'.split()
    padding = ' '.join(r.choices(words, k=a.prompt_size))
    messages = [{'role': 'system', 'content': 'Ignore this padding. ' + padding}, {'role': 'user', 'content': task}]
    return tok.encode(inkling.render(messages, [], reasoning_effort=0.2), parse_special=True)


texts = {'code': 'Write a complete Python module that implements a thread-safe LRU cache with tests. Write code only.',
         'ukrainian': 'Explain in Ukrainian how an LRU cache works. Give examples, limitations, and common implementation mistakes.'}
tasks = [(task, prompt(texts[task])) for task in a.tasks]
a.log_dir.mkdir(parents=True, exist_ok=True)
for index, profile in enumerate(a.profiles):
    if index:
        time.sleep(3)  # give CUDA time to reclaim the preceding process's context
    env = server.child_env(cfg)
    env['XOLOTL_INKLING_PARK_PREFIXES'] = '0'
    env['XOLOTL_INKLING_PROFILE_DECODE'] = '1'
    env.pop('XOLOTL_DSPARK_ADAPT', None)
    env.pop('XOLOTL_DSPARK_MAXD', None)
    env.pop('XOLOTL_DSPARK_WINDOW', None)
    env.pop('XOLOTL_INKLING_DECATTN_MAXSPLIT', None)
    flags = args.copy()
    if profile in ('off', 'off-s128', 'off-s256'):
        if profile != 'off':
            env['XOLOTL_INKLING_DECATTN_MAXSPLIT'] = profile.split('-s')[1]
        at = flags.index(draft_flag)
        del flags[at:at + 2]
    elif profile == 'on':
        pass   # the drafter with the engine's own defaults
    else:
        depth, *options = profile.split('-')
        if not depth.isdigit() or not 1 <= int(depth) <= 7:
            p.error(f'invalid profile {profile}')
        env['XOLOTL_DSPARK_MAXD'] = depth
        for option in options:
            if option == 'adapt':
                env['XOLOTL_DSPARK_ADAPT'] = '1'
            elif option in ('w4096', 'w8192', 'w16384', 'w32768'):
                env['XOLOTL_DSPARK_WINDOW'] = option[1:]
            else:
                p.error(f'invalid profile {profile}')
    with (a.log_dir / (profile + '.log')).open('w') as err:
        child = subprocess.Popen([cfg['exe'], '--serve', *flags], env=env, cwd=cfg.get('cwd'),
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True)
        try:
            for line in child.stdout:
                if line.startswith('READY '):
                    break
            else:
                raise RuntimeError(f'{profile}: never ready; see {err.name}')
            if a.repeat < 1:
                p.error('--repeat must be positive')
            temperatures = [(t, False) for t in a.temperatures for _ in range(a.repeat)]
            if a.warm:
                temperatures.insert(0, (a.temperatures[0], True))
            cases = [(task, ids, temp, warmup) for task, ids in tasks for temp, warmup in temperatures]
            for task, ids, temp, warmup in cases:
                limit = 1 if warmup else a.max_tokens
                child.stdin.write(f'GEN {limit} temperature={temp} top_k=64 top_p=1 seed=23 ' + ','.join(map(str, ids)) + '\n')
                child.stdin.flush()
                out_ids = []
                for line in child.stdout:
                    if line.startswith('T '):
                        out_ids.append(int(line.split()[1]))
                        continue
                    if line.startswith('ERR '):
                        raise RuntimeError(line.strip())
                    if line.startswith('DONE '):
                        _, generated, length, pp, dec, finish, accepted, offered, reused = line.split()[:9]
                        print(json.dumps(dict(profile=profile, task=task,
                                              prompt=int(length), output=int(generated), prefill_ms=float(pp),
                                              decode_tok_s=round(int(generated) * 1000 / max(float(dec), 0.01), 2),
                                              accepted=int(accepted), offered=int(offered), reused=int(reused),
                                              temperature=temp, warmup=warmup, finish=finish,
                                              tokens_sha=hashlib.sha256(json.dumps(out_ids).encode()).hexdigest()[:12])), flush=True)
                        break
                else:
                    raise RuntimeError(f'{profile}: missing DONE; see {err.name}')
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            child.stdin.close()
            child.stdout.close()
