# PolyStrata poly.16: QSA-sparse prefill under BasinKV on CUDA

`polystrata-poly16-dynkv-qsa-prefill.patch` applies to PolyStrata `v0.2.20-poly.16` (tag `bb3381bda`), file
`engine/src/poly/qwen4.cpp`. Built on the test host into `~/KeeFerence-data/lab/polystrata-dynkv/engine/strata-poly`
(see its `PROVENANCE.txt` for the toolchain).

Why: with `--basinkv` a long prompt is read with exact attention over the whole history, re-copied from pinned RAM for
every 1,024-token chunk (`attn_basinkv_exact`). Measured on a 116K prompt (96 s): ~13 s copies, ~34 s attention over
the history, ~49 s the rest of the model. PolyStrata already has a QSA-sparse prefill for BasinKV
(`attn_basinkv_qsa_prefill`, needs `--basinkv-qsa`), but its buffers were allocated on Metal only.

What the patch does:
- allocates the QSA-sparse prefill buffers on CUDA too (`STRATA_BASINKV_QSA_PREFILL=0` turns it off);
- `STRATA_BASINKV_QSA_PROBES` (default 8): query rows that score the history for a chunk;
- `STRATA_BASINKV_STAGE_ROWS` (default 4096): rows of the prefill stage = how much selected history a chunk attends;
- `STRATA_BASINKV_QSA_DECODE=0`: indexer for prefill only, Quest lookahead in decode (no measured gain; not used);
- `STRATA_DYNKV_SKIP=1|2`: timing experiments only, wrong output.

Pi card (2026-12-24): `--basinkv --basinkv-qsa`, `PROBES=64`, `STAGE_ROWS=32768`, `parallel 4`, `--batch-mtp on`.

| | stock poly.16 | patched (64 / 32768) |
|---|---|---|
| cold read 116K | 1,240 tok/s (96 s) | 1,537 tok/s (77 s) |
| cold read ~200K | ~230 s | ~142 s |
| 6-needle retrieval, 60/120/200K | 46/48 + 34/36 | 47/48 + 12/12 |
| quality suite tools+agent, low, 3 repeats | 91% | 94% |
| decode solo / 4 together (short prompts) | 291–303 / 390 tok/s | 277 / 371–377 tok/s |

The default 8 probes / 4096 rows read 116K at 2,150 tok/s but found only 15/36 needles: not usable.
