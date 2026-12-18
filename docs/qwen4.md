# Qwen4-35B-A3B on 48 GB: what was measured on 2026-12-04

Machine: M5 Pro, 48 GB, `iogpu.wired_limit_mb=40960`, on mains power with the
battery between 93% and 99%. Stack: mlx 0.32.4, mlx-vlm 0.8.1 @ `25c51dd` with
patch `0051` (Qwen4 backport). Build: `Qwen4-35B-A3B-MLX-4bit`, the view with
the external PLE table, as `convert-qwen4.py` writes it. Server:
`start-mlx_qwen4.sh` with its defaults (`PREFILL_STEP=2048`, four APC entries,
`MLX_CACHE_LIMIT_GB=2`, f16 KV cache), on a throwaway `STATE_DIR` with
`MEM_PROBE_INTERVAL=1`.

Instruments: `measure-apc-warm-decode.py` (pairs of one cold request and the
same request again, 300 decoded tokens, temperature 0) and
`verify-apc-followup.py` (a long prompt, then the same conversation with 4,000
tokens appended). Both report a cold request that restores 26 or 27 tokens as
a "broken pair". For this model that is a false alarm: every prompt starts
with the same system block, `Reasoning effort is set to high.`, and the server
restores it. Those rows are used here.

The raw outputs are kept outside the repository, in
`~/src/mlx/qwen4-quality/timing/`.

## Decode rate over the context

Qwen4's sparse attention reads 2,048 selected tokens however long the context
is, so the decode rate should hardly depend on it. Measured, it fell in a
straight line:

| context | on an APC hit | right after a prefill |
|---|---|---|
| 1k | 71 t/s | 58–61 t/s |
| 20k | 53 t/s | 45–48 t/s |
| 40k | 44 t/s | 36–38 t/s |
| 62k | 37 t/s | 33–34 t/s |
| 96k | | 26 t/s |
| 128k | | 22 t/s |

That is about 0.2 ms more per token for every 1,000 tokens of context.

**Cause.** The server decodes through mlx-vlm's batch-invariant path, which
does use the indexed sparse kernel for a single token
(`Qwen4ExpBatchInvariantForward._qsa_attention`, `allow_sparse_decode=True`).
The kernel is fast. Its inputs are not: `KVCache.update_and_fetch` returns
`self.keys[..., :n, :]`, a prefix of a buffer that grows in steps of 256
tokens. With two KV heads such a prefix is not contiguous in memory, and
`qsa_sparse_attention` calls `mx.contiguous()` on it. Every generated token
therefore copied all keys and all values of the context, once in each of the
ten attention layers.

Synthetic arrays in the model's shapes (`[1, 2, n, 256]` bf16, 512 selected
blocks, one query token), milliseconds per layer:

| context | kernel on a contiguous array | kernel on the prefix slice | append to the indexer keys |
|---|---|---|---|
| 1k | 0.34 | 0.35 | 0.15 |
| 20k | 0.25 | 0.70 | 0.18 |
| 62k | 0.20 | 1.19 | 0.27 |
| 128k | 0.19 | 2.17 | 0.40 |

**Fix: patch `0053`.** `dispatch_qsa_attention` hands the kernel the cache's
own buffers instead of the slices. The kernel finds a row through `k_size`,
which becomes the capacity of the buffer, and never reads at or past
`query_end`, so it reads the same values at the same places. Checked: the
attention output is bit-identical on synthetic `KVCache` and `BatchKVCache`
objects at 9k and 62k, and the greedy text of a 30k-token request is the same
with and without the patch (hash `87fdbc8dedc5`, cold and on a hit).

| context | on an APC hit, before → after | right after a prefill, before → after |
|---|---|---|
| 1k | 71 → 68–70 t/s | 58–61 → 55–61 t/s |
| 20k | 53 → 62 t/s | 45–48 → 52 t/s |
| 40k | 44 → 60 t/s | 36–38 → 48–51 t/s |
| 62k | 37 → 56–57 t/s | 33–34 → 48–49 t/s |
| 96k | | 26 → 42 t/s |
| 128k | | 22 → 39 t/s |

What is left of the slope is mostly the indexer, which appends to its raw keys
by concatenation on every step (third column above).

@@STAGE_D_DECODE@@

## Prefill and time to first token

| context | prefill, cold | first token, cold | first token on an APC hit |
|---|---|---|---|
@@PREFILL_TABLE@@

A follow-up turn that appends 4,000 tokens to a cached conversation waits 6.5 s
at 96k and 7.7–9.0 s at 128k.

@@STAGE_D_PREFILL@@

## Memory up to 128k

mlx's own counters, sampled once a second; the Metal working set is 40 GiB.

| request | active | buffer cache | peak |
|---|---|---|---|
| 62k cold | 26.0–26.1 GiB | 2.0 GiB | 27.0 GiB |
| 92k cold, then 96k follow-up | 27.4–28.2 GiB | 2.0 GiB | 29.0 GiB |
| 124k cold, then 128k follow-up | 27.5–28.3 GiB | 2.0–2.9 GiB | 29.3 GiB |

Both follow-up turns were admitted and served from the snapshot (92,052 and
124,052 cached tokens). Swap did not grow during these runs.

@@STAGE_D_MEMORY@@

## Control strings in message data (patch `0052`)

The release's reference encoder (`encoding_qwen4.py`) builds a prompt from
segments and tokenizes the data segments (content, reasoning, tool-call
bodies, tool schemas) with special tokens switched off. That code needs the
release's own tokenizer, which is remote code, and is not run here. mlx-vlm
uses the Jinja template from `tokenizer-compat/` instead, renders one string
and tokenizes it. Every `<think>`, `<|im_end|>` or `<tool_call>` in a tool
result then becomes the control token. The template's header says so itself:
"no anti-injection: the encoder tokenizes data with allow_special=false, so
message text can never become a control token. A flat string cannot express
that".

For an agent this is not a corner case. 12 of the 88 text files of this
repository contain such strings, and a model that reads one of them through a
tool gets a turn boundary in the middle of the tool result.

`0052` marks every control string in the data fields before the template is
rendered (U+FDD0 after its first character) and lets the tokenizer's
normalizer remove the mark. Added tokens are matched before normalization, so
the marked string never matches, and BPE sees the original characters.

- The example in the release's `README-tokenizer.md`, a user message ending in
  ` <think>`, now gives the reference encoder's 36 token ids. Stock
  tokenization gives a different sequence.
- A tool conversation without control strings gives the ids of the untouched
  tokenizer.
- With hostile strings in every data field, the prompt holds the template's 20
  control tokens. Stock tokenization of the same prompt holds 111.
- All 88 repository files, sent as user content, tokenize to "plain BPE
  between two template control tokens".
- On the server, a user line with four control strings costs 67 prompt tokens
  instead of 60, and the 30k greedy fingerprint is unchanged.

Two things it does not solve:

1. **Output.** The server splits reasoning from content and parses tool calls
   on the decoded text. A model that reads `</think>` as text can also write
   it as text, and the splitter cuts there. In the smoke test the model quoted
   the line while reasoning, and the rest of its reasoning arrived as content.
   A fix has to split on token ids.
2. **Segment boundaries.** The reference encoder tokenizes each data field on
   its own. In a flat string BPE merges across the edge, for example the last
   line break of a tool result with the template's line break after it, or
   the closing brace of a tool schema with the line break between schemas.
   Those ids still differ from the ones the model was trained on.

@@QUALITY@@

## Open

- The output side of `0052`, and reference-exact segment boundaries.
- The indexer's per-step concatenation, the rest of the decode slope.
- The release carries a 2B multi-token-prediction head. `mlx_vlm.convert` can
  split it off (`mtp=True`) and mlx-vlm has a `qwen4_exp_mtp` drafter, but
  that drafter's target check only accepts `qwen4_exp*` model types, not
  `qwen4_moe`. Not tried.
- Image input and the upstream test suites of `#2897` / `#2901`.
- `start-mlx_qwen3.6.sh` waits for `/v1/models` before its warm-up request,
  like `start-mlx_qwen4.sh` did until today; that endpoint answers while the
  model still loads.
