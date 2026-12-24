# Architecture of the dispatcher front (`keeference/`)

This document describes the original front: a thin dispatcher over unchanged engines. The current direction of the
project is the hybrid engine in `engine/xolotl`, see [HYBRID.md](HYBRID.md); the front stays as a console and a
fallback.

## Why another repository

There are several things worth combining, and none of them wants foreign code inside itself:

| What | Where it lives | What is taken from it |
| --- | --- | --- |
| Model selector / multi-model mode | M-Strata `dispatcher/` (`families.json` + `dispatch.py`) | the idea and the contract: one family = one resident engine, switching frees the GPU |
| Model list, downloader, queue, integrity | an external control panel | as an integration, not as code in this repository |
| The fastest engine in our lab | Xolotl | as the first family, `xolotl` |
| A fallback for models Xolotl does not take | llama.cpp (`llama-server`) | as the family `llama` |

That is why the front is thin: two engines are not merged into one binary. One front knows the model list and
which family answers for what, and the engines behind it are unchanged.

## The family contract

```jsonc
{
  "id": "xolotl",                 // equals the key
  "engine": "xolotl",             // what to show a human
  "model_name": "qwen...-iq3_s",  // what to show in the list if the engine is silent
  "argv": ["python3", "...", "--config", "{config}", "--port", "{port}"],
  "config_source": "~/engines/xolotl/configs/live.json",       // the engine's own config (may bind 0.0.0.0)
  "config": "~/KeeFerence/configs/generated/xolotl.json",      // our loopback copy
  "key_file": "~/.config/xolotl/api-key.txt",                  // for requests to the backend
  "key_files": {"STRATA_API_KEY": "~/.config/xolotl/api-key.txt"},   // into the process environment
  "lib_dirs": ["~/.../nvidia/cu13/lib64"],
  "port": 9938, "health_path": "/health", "models_path": "/v1/models",
  "unit": "xolotl.service",       // informational only: the unit is not switched from here
  "aliases": ["xol", "qwen"]
}
```

`{port}` is mandatory (the validator requires it); `{config}`, `{cwd}`, `{host}` and any `vars` are optional.
A working example with a fake backend is `configs/families.example.json`.

## Request life cycle

```
client --> front :8180 (OpenAI-compatible)
             │ model → family (exact / alias / id from the list / substring / active / default)
             │ ensure(family):
             │    this one is active and alive → use it
             │    otherwise → stop(previous, killpg) → start(new, session+group) → wait /health
             └--> proxy to 127.0.0.1:<port> (Authorization is substituted from key_file)
                   JSON as is; SSE chunked; Content-Length preserved
```

Control plane: `GET /dispatch/status`, `GET /dispatch/models`, `POST /dispatch/switch`,
`POST /dispatch/stop`. Without `--token-file` it is reachable from loopback only.

## Why not "bolt M-Strata on as a library"

Because the serving layers of M-Strata and Xolotl (8.7k and 11.3k lines of `serve/server.py`) are related forks that
diverged, with different quant lists and different configs; pushing one serving layer into the other would mean
maintaining a third fork. The dispatch layer in M-Strata is 290 lines and a JSON registry; that layer was
reimplemented here, adding three things it lacks: a mandatory check that a backend does not listen on the LAN, a
bearer token on the control plane, and deriving a config copy instead of editing someone else's file.

## What the front does not do

An `attach` mode instead of starting its own process, integration of a model list and downloader, and a `llama`
family for GGUFs that Xolotl does not take were planned for the front and superseded by the hybrid engine.
