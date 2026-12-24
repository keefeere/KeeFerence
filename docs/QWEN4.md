# Qwen4-35B-A3B in KeeFerence

KeeFerence serves the two-shard Unsloth GGUF directly with `strata-poly`. Only the engine executable is needed from PolyStrata; KeeFerence owns the web UI, tokenizer, chat template, model switching, and downloads. Unlike Flash Next, this card does not convert the GGUF into a pack of weights. The small generated tokenizer directory contains only metadata extracted from the first shard.

## Setup

1. Install a CUDA build of `strata-poly` with Qwen4 support (tested engine build: PolyStrata `v0.2.20-poly.10`, engine `0.1.66`). Supply its CUDA runtime libraries if they are not on the default loader path.
2. In the server's `configs` directory, create `qwen4-poly-runtime.json` with `exe` (absolute executable path), `lib_dirs` (list of CUDA library directories), and `gpu` (single CUDA PCI-order ordinal, default `0`). This is machine-local, not a model card.
3. In **Models → Downloads → Qwen4-35B-A3B**, choose **UD-IQ4_XS** and create the model card. Both shards (32.0 GB total) are pinned by commit, size, and SHA-256. With existing files named exactly as the two GGUF shards and placed in the variant's downloads folder, the downloader verifies and reuses them.
4. Open the card to choose sampling (including Top K and Min P), engine silence timeout, context, KV precision, BasinKV, VRAM reserve, prompt batch size, prompt checkpoints, the RAM budget for parked conversations, and embedded MTP. Contexts above 256K require BasinKV; the dense KV precision setting does not apply while BasinKV is on. The default is 256K with Q8 KV and embedded MTP; a standalone MTP file is not needed. This card uses one GPU from the runtime configuration. Vision, DFlash2, and Flash Next calibration are not enabled for it.

## RTX 3090 baseline

On one RTX 3090 with UD-IQ4_XS, a 261,632-token synthetic prompt read at 1,535 tok/s, then generated 96 tokens at 111 tok/s. MTP accepted 40/42 guesses. Peak sampled GPU-wide memory was 23,682 MiB; peak process RSS was 14.4 GiB.

At a limit of 1,048,576 tokens, BasinKV initialized on the same GPU with all experts resident. With a 1,048,064-token synthetic prompt the sampled VRAM peak was 21,378 MiB, peak process RSS was 22.9 GiB, and the engine reported 11,440 MiB of pinned host KV. The separate 24-minute wall-clock timeout ended the run before prefill finished; decode and completed prefill throughput at 1M were not measured. Keep 256K as the default. These runs are throughput probes, not retrieval or generation quality benchmarks.
