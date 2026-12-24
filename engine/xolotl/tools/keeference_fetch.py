"""Download pinned catalog files with Xolotl's resumable, hash-checking transfer.

This is a child process so the download controller can pause it without blocking
its HTTP threads. It writes only under --dest; existing completed files are never
overwritten. Progress is JSON, compatible with the KeeFerence controller.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
import urllib.parse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strata_control import transfer


def _source(repo, revision) -> tuple[str, str]:
    if not isinstance(repo, str) or not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repo):
        raise ValueError('invalid Hugging Face repository')
    if not isinstance(revision, str) or not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise ValueError('built-in downloader requires a pinned 40-character commit')
    return repo, revision


def _relative(value) -> PurePosixPath:
    rel = PurePosixPath(str(value))
    if rel.is_absolute() or not rel.parts or any(p in ('', '.', '..') for p in rel.parts) or '\\' in str(value):
        raise ValueError('unsafe catalog file path')
    return rel


def run(spec: dict, dest: Path) -> None:
    """Each file comes from the spec's repo/revision, or its own pinned `repo`/`revision` (a drafter kept in the
    original model's repository); `as` names it on disk (Unsloth's `Old_Support/*.gguf_file` -> `*.gguf`)."""
    files = spec.get('files')
    if not isinstance(files, list) or not files:
        raise ValueError('built-in downloader requires pinned catalog files')
    root = dest.resolve()
    plan = []
    for entry in files:                      # every file is checked before the first byte is fetched
        repo, revision = _source(entry.get('repo', spec.get('repo')), entry.get('revision', spec.get('revision')))
        rel = _relative(entry['path'])
        local = _relative(entry['as']) if entry.get('as') is not None else rel
        size = int(entry['size'])
        digest = str(entry['sha256']).lower()
        if size <= 0 or not re.fullmatch(r'[0-9a-f]{64}', digest):
            raise ValueError('built-in downloader needs file size and SHA-256')
        plan.append((repo, revision, rel, local, size, digest))
    total = sum(p[4] for p in plan)
    completed = 0
    for repo, revision, rel, local, size, digest in plan:
        target = root.joinpath(*local.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.resolve().is_relative_to(root):
            raise ValueError('catalog path leaves destination')
        if target.exists():
            if not target.is_file() or target.stat().st_size != size or transfer.sha256_file(target) != digest:
                raise ValueError(f'existing file is different; not overwriting {target.name}')
        else:
            partial = target.with_name(target.name + '.keeference.part')
            url = ('https://huggingface.co/' + repo + '/resolve/' + revision + '/'
                   + urllib.parse.quote(str(rel), safe='/'))
            def progress(done, _size):
                print(json.dumps({'downloaded': completed + done, 'totalBytes': total, 'path': str(local)}), flush=True)
            transfer.download(url, partial, size=size, sha256=digest, progress=progress)
            if target.exists():
                raise ValueError(f'target appeared during download; not overwriting {target.name}')
            os.replace(partial, target)
        completed += size
        print(json.dumps({'downloaded': completed, 'totalBytes': total, 'path': str(local)}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', required=True, help='JSON pinned repo, revision and files')
    parser.add_argument('--dest', required=True)
    args = parser.parse_args()
    try:
        run(json.loads(args.spec), Path(args.dest))
    except Exception as exc:
        print(f'download failed: {exc}', file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
