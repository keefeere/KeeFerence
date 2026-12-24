# Notes for agents and contributors

This repository is **public**. Everything committed here is visible to everyone and stays in history.

## Never commit

- Secrets: API keys, tokens, passwords, private keys. Only the *path* of a key file may appear, and it must be
  overridable through the environment (`deploy/keeference.env.example`).
- Personal data: real names, e-mail addresses, phone numbers, bank or identity details. Test fixtures use obviously
  synthetic values (`Example Bank`, `user@example.com`, zeros).
- Private infrastructure: host names, domains, LAN or public IP addresses, absolute home paths, the layout of other
  checkouts on a machine, names of private services, units or dashboards. Say "the test host" or "a GPU host"; use
  `gpu-host.example`, `192.0.2.x` and `/path/to/...` in examples.
- Host-owned files: model cards and server profiles (`configs/keefer-*.json`, `configs/keeference-server.json`,
  `configs/families.*.json` except the example), logs, raw benchmark output. They are in `.gitignore`; do not force-add.
- Assistant or session metadata: frontmatter with session, agent or model ids, links into private note vaults,
  conversational remarks addressed to the owner.
- Work journals of one machine (deployment status, "what runs where today"). Keep them outside the repository.

## Conventions

- English only in code, comments, commit messages and documentation. The only exception is deliberate test data
  (the Ukrainian items of `bench/quality/`, non-ASCII key tests).
- Anything a host needs to differ on goes into an environment variable with a safe default (loopback bind, paths
  relative to the checkout), documented in `deploy/keeference.env.example`.
- Measurements may name hardware (GPU models, link types). They must not name the machine or its owner.
- Code taken from another project keeps its licence and gets a line in `NOTICE.md`: source repository, commit,
  licence, which files. The repository is AGPL-3.0-only; do not add code under an incompatible licence.
- `engine/xolotl/` is a vendored copy of Xolotl with local changes. Keep its `LICENSE` and `CREDITS.md` intact and
  list files added or modified there in `NOTICE.md`.

## Before every commit

```bash
git diff --cached | grep -nP '\p{Cyrillic}' | head            # expect only deliberate test data
git diff --cached | grep -nE '(/home/|/var/home/|/Users/)[a-z]|[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+|@[a-z0-9-]+\.[a-z]{2,}' | head
```

Read what these print. If a private value was already pushed, removing it in a later commit is not enough: tell the
owner, because the history has to be rewritten.
