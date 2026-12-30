# local-sovereign-mlx

Setup and start scripts for running open-weight models as a local,
OpenAI-compatible server (`mlx-vlm`) on an Apple Silicon Mac. No cloud, no
API key, nothing leaves the machine.

| model | weights | machine | decode | start |
|---|---|---|---|---|
| **Qwen3.8-27B** (dense, 4 bit) | 15.0 GiB | 32 GB and up | 17.5–41.5 t/s | `./start-mlx_qwen3.8.sh` |
| **Kolibri 1** (Aleph Alpha, 78B-A3.5B MoE, 3/6 bit) | 32.8 GiB | 48 GB | ~70 t/s | `./start-mlx_kolibri.sh` |
| **Qwen4-35B-A3B** (MoE, text + image, 4 bit) | 19.2 GiB, plus an 11.9 GiB n-gram table read from disk | 48 GB | 49–55 t/s | `./start-mlx_qwen4.sh` |
| **Muse Glimmer 1.5 30B** (Meta, dense, text + image + video, 4 bit) | 16.2 GiB, plus a 1.7 GiB drafter | 48 GB | not benchmarked yet | `./start-mlx_glimmer.sh` |
| **Mistral 5 Nano** preview (95B-A7B MoE, Q8/Q2 GGUF, on `ds4`) | 36.8 GiB file, 19 GB footprint with SSD streaming | 48 GB | 32–39 t/s | `./start-ds4_mistral5-nano.sh` |
| **Neutrino-2** (Fermion, compressed Inkling-2-Mini, closed runtime) | 4.8 GB, 7.2 GB footprint | 48 GB | 62–118 t/s | `./start-fermion_neutrino2.sh` |
| **Apertus 1.5 8B** (swiss-ai, text + image + audio, 8 bit) | 9.4 GB | 16 GB and up | 30–33 t/s | `./start-mlx_apertus.sh` |
| **Apertus 1.5 70B** (swiss-ai, text, 3/6 bit with AWQ) | 30.4 GiB | 48 GB | ~8.7 t/s | `./start-mlx_apertus70b.sh` |

Qwen3.8, Kolibri, Qwen4, Muse Glimmer and Mistral 5 Nano serve on `127.0.0.1:8888`,
Apertus on `:8890`, **one at a time** -- they do not fit into memory together.
Neutrino-2 has its own port `:8889` and can run next to one of them if about 8 GB
stay free. Mistral 5 Nano and Neutrino-2 do not use `mlx-vlm`; engine, setup and
licence notes are in the headers of their scripts. Most of this README
is about Qwen3.8-27B, the setup's original and most-tuned model; Kolibri,
Qwen4 and Apertus have their own sections ([Kolibri 1](#kolibri-1),
[Qwen4-35B-A3B](#qwen4-35b-a3b), [Apertus 1.5](#apertus-15)).

---

## Qwen3.8-27B: memory

The weights (14.95 GiB) are not the problem. The bottleneck is the KV cache at
**64 KiB per token**, paid once per copy (the running sequence plus every
prefix-cache snapshot). It decides how much context is left, and therefore
whether this is usable as an agent backend. The start script computes that
budget at runtime from the machine's real values and prints it.

| profile | target machine | peak RAM | `context_length` |
|---|---|---|---|
| `lean` | 32 GB **without** `sudo` | ~18.8 GiB | 32768 |
| `balanced` | 32 GB with `wired_limit 26624` | ~25.0 GiB | 49152 |
| `roomy` | 48 GB with `wired_limit 40960` | ~33 GiB | 65536 |

`PROFILE=auto` (default) picks one from the Metal working set. Tested on
macOS 26.

---

## Requirements

| | |
|---|---|
| Hardware | Apple Silicon (arm64), ≥ 32 GB unified memory; Kolibri 1: 48 GB; Qwen4: tested on 48 GB only |
| macOS | current, with Xcode Command Line Tools (`xcode-select --install`) |
| Disk | Qwen ~20 GB for model + drafter, Kolibri ~36 GB, Qwen4 31 GiB for the build and 106 GiB for the bf16 release it is converted from; plus up to 80 GB for the SSD prefix cache |
| Network | one-off download from HuggingFace: Qwen ~15 GB, Kolibri ~35 GB, Qwen4 106 GiB (the bf16 release) |

Xcode.app plus the Metal toolchain is needed **only** for the optional mlx source
build ([docs/build-mlx.md](docs/build-mlx.md)). Everything runs without it.

---

## Installation

```sh
git clone https://github.com/here-be-dragons-ai/local-sovereign-mlx.git
cd local-sovereign-mlx

# 1. Software + model weights (idempotent, downloads resume)
./install-prereqs.sh                  # Qwen3.8-27B (default)
./install-prereqs.sh --model kolibri  # Kolibri 1 (48 GB only)
./install-prereqs.sh --model all      # both

# 2. Raise the GPU wired limit -- the most important step
sudo ./set-iogpu-wired-limit.sh

# 3. Start the server (127.0.0.1:8888)
./start-mlx_qwen3.8.sh                # or ./start-mlx_kolibri.sh
```

Kolibri needs step 2 on any machine (48 GB, 40960). On 32 GB, for Qwen, step 2
is the difference between ~23k and ~48k usable context. Qwen runs without
it -- `PROFILE=auto` detects that and switches to `lean`.

`install-prereqs.sh` creates or verifies: Xcode CLT → [uv](https://astral.sh/uv)
→ venv under `~/src/mlx/.venv` (Python 3.12) → mlx-vlm + dependencies → Metal
self-test → patches → model + drafter → `~/.mlx-qwen38/{logs,apc}`
(Kolibri: `~/.mlx-kolibri/{logs,apc}`).

| option | effect |
|---|---|
| `--model qwen\|kolibri\|all` | which weights to download (default `qwen`) |
| `--check` | verify only, change nothing |
| `--skip-model` | software yes, model download no |
| `--latest` | newest instead of the pinned versions |

Paths via env: `MLX_HOME` (default `~/src/mlx`), `MLX_MODELS`, `PYTHON_VERSION`.

**Pinned, verified state (2026-12-21):** `mlx 0.33.0`, `mlx-lm 0.31.3`,
**`mlx-vlm` 0.8.6 + main @ `3786ac2` + Apertus 1.5, @ `220faa9`** (reports `0.8.6`), `transformers 5.15.1`,
`numpy 2.5.2`, `huggingface-hub 1.27.0`, `pillow 12.3.0`, Python 3.12.

> `220faa9` is upstream **`main` @ `3786ac2`** (the `v0.8.6` release plus three commits, among them the DFlash2 greedy fix `#2674`) plus the three Apertus 1.5 commits,
> branch `apertus1p5-on-main-3786ac2` of our fork
> [here-be-dragons-ai/mlx-vlm](https://github.com/here-be-dragons-ai/mlx-vlm/tree/apertus1p5-on-main-3786ac2)
> (upstream now lives at `Neywa-Labs/mlx-vlm`).
> They touch only `models/apertus1p5/`, the `apertus` tool parser and one line
> each in four shared files, so the Qwen3.8 and Kolibri path is the release's
> (greedy output identical), and one venv serves all four models. A plain
> `mlx-vlm==0.8.5` runs everything but Apertus 1.5. Back to the plain release
> when Apertus 1.5 lands upstream. 12-06 to 12-17 the pin was `f724b3c`
> (`v0.8.3` + Apertus), 11-25 to 12-06 `25c51dd`
> (`v0.8.1` + Apertus), 11-16 to 11-25 `0dad872`
> (`v0.8.0` + Apertus), 11-06 to 11-16 `63e2fe6`
> (`v0.7.12` + Apertus), 10-29 to 11-06 `a5cfdcf` (`v0.7.11` + Apertus),
> 10-20 to 10-29 `60d4005` (`v0.7.9` + Apertus).
>
> **Since 0.7.12 a request whose prefill does not fit the APC memory budget is
> rejected** (`APCAdmissionError`) instead of prefilled cold; the planner is
> unchanged in 0.8.0 and 0.8.1. 0.8.1 (`#2806`) drops a prefill step's lazy
> logits before the admission, so a checkpoint is no longer refused for
> buffers that were about to be freed. Kolibri with the default reserve 1.5 GB: the follow-up
> turn at 96k fails; `APC_RESERVE_GB=0.5` lets it through. See
> [docs/upstream-2026-11-06.md](docs/upstream-2026-11-06.md). 0.8.0 adds the
> `/v1/embeddings` buffer-cache clear (bge-m3), the tool-streaming
> `SyntaxError` guard and model-loading progress under `/health`:
> [docs/upstream-2026-11-16.md](docs/upstream-2026-11-16.md). 0.8.1 reworks
> the tool-call handling in `server/openai.py` and shares one generation
> stream between ordinary and speculative decoding:
> [docs/upstream-2026-11-25.md](docs/upstream-2026-11-25.md). 0.8.2 imports a
> checkpoint's `model_file` only with `trust_remote_code` (`#2863`), so the
> Kolibri 1.1 and Hy-MT3 start scripts export `MLX_TRUST_REMOTE_CODE=true`;
> 0.8.3 ships Qwen4 (`#2897`, `#2901`) and patch `0051` is gone:
> [docs/upstream-2026-12-06.md](docs/upstream-2026-12-06.md). 0.8.5 keeps the
> generation worker alive after an out-of-memory prefill (`#2917`):
> [docs/upstream-2026-12-17.md](docs/upstream-2026-12-17.md).
>
> **History: 2026-10-17 to 10-20 the pin was main @ `b8bf04c`**, because Three fixes on this setup's
> path landed after the `0.7.8` tag: **`#2525`** (a finished speculative batch kept
> its whole prompt cache resident through the next prefill -- peak with
> DFlash 2 at 28k tokens 27.4 -> 25.5 GiB here), **`#2510`** (Qwen3.5 ragged
> decode copied the KV cache every step) and **`#2527`** (bf16 parity of the
> fused quantized projections under `mlx 0.32.4`; with the tag, `mlx 0.32.4`
> fails 111 upstream tests). `0.7.9` (2026-10-19) contains all three and
> requires `mlx>=0.32.4`.
>
> ```sh
> uv pip install --python ~/src/mlx/.venv/bin/python "mlx==0.33.0" \
>   "mlx-vlm @ git+https://github.com/here-be-dragons-ai/mlx-vlm@220faa9edfaca0b5e05e899ebd300a1d06053ee5"
> ```
>
> Install both in **one** resolution (`install-prereqs.sh` does): a separate
> git install lets uv reconsider `mlx`. And read the version with its origin:
> the commit reports `0.8.6` exactly like the tag, so `install-prereqs.sh
> --check` and the start banner append `(git 220faa9)` -- a bare `0.8.6` is
> the tag, without Apertus 1.5. Measured: [docs/upstream-2026-12-21.md](docs/upstream-2026-12-21.md).
>
> **`0.7.1` stays the one release this setup cannot run.** It carries the APC
> redesign `#2182` without its fix `#2262` (upstream issue **`#2259`**): one
> short prompt on this hybrid model disables exact APC for the rest of the
> process, silently. The start script tests for that **mechanism**
> (`_bytes_per_token` in `apc.py`), not the version.
>
> `mlx-lm` stays at `0.31.3`: mlx-vlm no longer imports it, nothing in `0.32.x`
> is on our path, and the quality tools are measured against it.

0.6.16 removed two long-standing constraints that still hold: DFlash 2 ships
upstream (PR #2014), and the ArraysCache buffer leak that killed generations at
~10.3k tokens is fixed (#1972 via PR #1984) -- verified here with 11,436 tokens
in one response, peak 18.56 GiB. `max_tokens` no longer needs the old 8192 cap.

`mlx` comes from PyPI including `mlx-metal`, so **no source build is
required** for the fused `head_dim 256` path -- see
[docs/build-mlx.md](docs/build-mlx.md) for the history.

### Making the wired limit persistent

`sysctl -w` does not survive a reboot. Permanently:

```sh
sudo ./install-wired-limit-daemon.sh
```

The value is computed at boot from `hw.memsize` -- RAM minus 6 GiB (≤ 32 GB) or
8 GiB (above):

| RAM | `wired_limit_mb` | reserve |
|---|---|---|
| 32 GB | 26624 | 6 GiB |
| 48 GB | **40960** | 8 GiB |
| 64 GB | 57344 | 8 GiB |

The script clamps upwards, including for hand-passed values. **Do not set 45056
on 48 GB**: that leaves macOS ~2 GiB and produced a kernel panic on 2026-08-21,
without any warning beforehand -- macOS' `memoryPressure` evaluates the
compressor, not wired memory, and there is no jetsam for GPU wired memory.

Verify with `sysctl iogpu.wired_limit_mb`; preview with
`sudo /usr/local/libexec/set-iogpu-wired-limit.sh --dry-run`. Remove with
`--uninstall`.

> Without the limit set, `roomy` falls back to `PREFILL_STEP=512`, and the NAX
> path (which needs `qL >= 1024`) stops engaging. The start script says so
> explicitly.

---

## Qwen3.8-27B: operation

```sh
./start-mlx_qwen3.8.sh                        # PROFILE=auto
PROFILE=lean ./start-mlx_qwen3.8.sh           # minimal RAM, no sudo needed
PORT=8899 ./start-mlx_qwen3.8.sh              # lab instance
ENABLE_SPEC_DECODE=0 ./start-mlx_qwen3.8.sh   # without drafter
./watchdog-mlx_qwen3.8.sh                     # restarts before memory fills up
```

A profile sets *defaults* only; individual env variables still win.

| | `lean` | `balanced` | `roomy` |
|---|---|---|---|
| `APC_ENTRIES` | 1 | 2 | 2 |
| `KV_BITS` | 8 (from 8k tokens) | — (f16) | — (f16) |
| `PREFILL_STEP` | 512 | 1024 | 2048 |
| `VISION_CACHE` | 1 | 4 | 20 |
| `APC_DISK_MAX_GB` | 40 | 40 | 80 |
| `context_length` | 32768 | 49152 | 65536 |

| variable | default | effect |
|---|---|---|
| `PROFILE` | `auto` | `lean` / `balanced` / `roomy` |
| `KV_BITS` | per profile | `8` halves 64 → 32 KiB/token, doubles the context |
| `APC_ENTRIES` | per profile | prefix-cache snapshots = conversations kept warm |
| `APC_NS_KEEP_DAYS` | `3` | GC for inactive APC namespaces; `0` cleans now |
| `ENABLE_SPEC_DECODE` | `1` | drafter, +58…132% decode |
| `DRAFT_KIND` | `dflash` | `mtp` switches back ([docs/drafter.md](docs/drafter.md)) |
| `BIND_HOST` / `PORT` | `127.0.0.1` / `8888` | bind address |
| `MODEL_ALIAS` | `Qwen3.8-27B-local` | **must** match the model name in the request |
| `STATE_DIR` | `~/.mlx-qwen38` | log and SSD prefix cache |
| `MLX_CACHE_LIMIT_GB` | `2` | cap on mlx's buffer cache (freed Metal buffers, still wired); empty = mlx default, no cap. −6.3 GiB at a 64k follow-up turn, see [docs/memory.md](docs/memory.md) |

> **`ENABLE_SPEC_DECODE=0` is an operating mode** (since patch `0035` on
> 2026-09-24, upstream itself since `0.7.11`). Without a drafter, a warm
> exact-APC hit used to decode at two thirds of the cold rate (upstream issue
> `#2210`): Qwen3.5's single-row shortcut ran `extract()` + `merge()` on every
> full-attention cache, i.e. copied the whole KV prefix on every decode token.
> `0035` (upstream PR `#2336`) borrowed the arrays instead: warm/cold
> **0.658 -> 0.998** at 26,690 tokens. `0.7.11` (`08d552a2`) keeps decode out
> of the shortcut altogether, and `0035`/`0036` are retired: measured
> 2026-10-29 at 28,035 tokens, warm/cold **0.966** (cold 15.3-15.5, warm
> 14.9 tok/s). The last ~3.5% were accepted rather than carried as a patch
> that undoes `08d552a2` -- see [docs/upstream-2026-10-29.md](docs/upstream-2026-10-29.md).
> With the drafter nothing changes: every verify pass carries
> `capture_layer_ids`, which skips that shortcut entirely.
> Instrument: `./measure-apc-warm-decode.py`.

On start the script prints the computed budget of this machine. The
`CONTEXT BUDGET` line is an **upper bound, not a promise** -- the `mem` lines in
the log are authoritative. Details in [docs/memory.md](docs/memory.md).

> With mlx-vlm the `model` string from the request **is** the load path -- there
> is no `--alias`. On a mismatch the server discards the loaded model and starts
> a HuggingFace download (→ 401, even though the model is local). The script
> creates a symlink and warns on mismatch.

---

## Qwen3.8-27B: client configuration

OpenAI chat completions on `http://localhost:8888/v1`. Two rules: **model name =
alias** and **context ≤ budget**.

| setting | value | why |
|---|---|---|
| model name | `Qwen3.8-27B-local` | must match the symlink name |
| `base_url` | `http://localhost:8888/v1` | |
| `context_length` | `lean` 32768 · `balanced` 49152 · `roomy` 65536 | ≤ the budget from the start banner |
| `max_tokens` | 16384 | matches the client's response reserve, see below |
| `reasoning_effort` | `low` | only `low\|medium\|xhigh`, or `none`/`off` to disable thinking; anything else → HTTP 500 |

```yaml
model:
  default: Qwen3.8-27B-local
  base_url: http://localhost:8888/v1
  api_key: sk-local
  context_length: 65536
  max_tokens: 16384
  extra_body:
    enable_thinking: true
    reasoning_effort: low
compression:
  threshold: 0.85
```

**Why `max_tokens` is not simply maximised:** many clients trigger compaction at
`(context_length − max_tokens) × threshold`, so a larger `max_tokens` moves the
trigger down and wastes context. Pick the value your client reserves for a
response and no more.

**Size what the client keeps after a compaction against its fixed prefix.**
The first prompt after a compaction is the fixed prefix (system prompt, tool
definitions) + the summary + the turns kept verbatim, and it is a cold prefill:
the summary sits in front of everything a snapshot could have matched.
Measured 2026-11-21 on one long pi session (`contextWindow` 65536,
`reserveTokens` 16384, `keepRecentTokens` 20000, fixed prefix 9.3k tokens):
the six prompts after a compaction were 35.6k-39.1k tokens against a trigger
of 49,152, so the next compaction came 2-4 turns later. The summary requests
and the cold prefills after them (87-95 s each) took 25.4 of 118.8 min of
server time. A smaller window makes that worse: at 49152 the trigger (32768)
lies below the prompt a compaction leaves behind. The pi instances run
`keepRecentTokens` 10000 since then; the effect is not measured yet.

The old hard cap of 8192 came from an upstream bug (#1972) that killed
generations at ~10.3k tokens; it is fixed since mlx-vlm 0.6.16.

The start script can cross-check a YAML config for you:

```sh
CLIENT_CONFIG=~/path/to/config.yaml ./start-mlx_qwen3.8.sh
```

It then warns when `model.context_length` exceeds the budget or `model.default`
does not match the alias. Without the variable the check is inert.

> **All clients must agree on `context_length`.** The overbooking guard sizes
> `APC_ENTRIES` from it; raising one client without lowering `APC_ENTRIES`
> silently caps the snapshot count to 1 and every client loses its warm slot.

---

## Qwen3.8-27B: speed to expect

Dense: every decode step reads ~15 GiB, so this is memory bandwidth.

| | M5 Pro / 48 GB (measured) | M5 base / 32 GB (estimated) |
|---|---|---|
| decode raw | 17.5–18.4 t/s | ~8–10 t/s |
| decode with spec-dec | 26.9–41.5 t/s | ~13–20 t/s |
| prefill | 420–470 t/s | ~180–250 t/s |

Those figures are short-context. At 28,590 tokens the same machine measured
15.5–16.0 tok/s without the drafter and 20.1–21.0 with it (`temperature 0`, 300
decoded tokens, 2026-09-10) — the drafter is worth about a third there, not the
+58…132% it is worth on short prompts, because acceptance drops to ~47%.

A **cold** 30k prefill takes 2–3 minutes. That is why the prefix cache and the
SSD tier are a precondition rather than an optimisation: measured 89,630 ms →
350 ms for a 36k prompt after a restart.

---

## Kolibri 1

[Aleph-Alpha/Kolibri-1](https://huggingface.co/Aleph-Alpha/Kolibri-1): a
78B-parameter mixture-of-experts reasoning model for German and English, 3.5B
parameters active per token, Apache 2.0. Checkpoint:
[`here-be-dragons-ai/Kolibri-1-MLX-3bit`](https://huggingface.co/here-be-dragons-ai/Kolibri-1-MLX-3bit),
made by `convert-kolibri.py` from the FP8 release -- routed experts 3 bit,
attention / shared expert / embedding / LM head 6 bit, router bf16. 3.61 bits
per weight, 33 GiB. Uniform 4 bit would be ~44 GB and does not fit.

The server runs mlx-vlm's own `kolibri1` (upstream `#2423`, in the pinned
commit). This repository's implementation -- ported from Aleph Alpha's vLLM
plugin, checked against a numpy forward of the vLLM semantics to 1e-5 on CPU,
formerly patch `0050` -- lives on in [`kolibri1/`](kolibri1/): on the 3-bit
checkpoint both give bit-identical logits, but only ours dequantizes the FP8
release, and the conversion and quality tools are written against its
parameter names. `convert-kolibri.py` and `measure-quality.py` load it in
place of the upstream module for their own process (`use_local_kolibri1()`).

**Requirements:** 48 GB and `iogpu.wired_limit_mb=40960`. The start script
refuses below that: the macOS default working set (32 GiB) cannot hold the
weights.

```sh
./install-prereqs.sh --model kolibri   # 33 GiB download
sudo ./set-iogpu-wired-limit.sh        # 40960 on 48 GB
./start-mlx_kolibri.sh                 # server, 127.0.0.1:8888
./chat-kolibri.sh                      # or: terminal chat, no server
```

To build the checkpoint yourself from the FP8 release instead of downloading
it:

```sh
./download-mlx-model.sh Aleph-Alpha/Kolibri-1 ~/src/mlx/models/Kolibri-1-FP8
./convert-kolibri.py ~/src/mlx/models/Kolibri-1-FP8 ~/src/mlx/models/Kolibri-1-MLX-3bit
```

**Memory.** Only the 10 full-attention layers grow with the context, ~20 KiB
per token in f16; the 40 sliding-window layers hold 513 tokens each. 96k
tokens of context cost ~1.9 GiB, so the context is not the constraint here --
the weights are. Measured peak: 35.3 GB on short prompts, 38.0 GiB at 96k.

**Quality** against the FP8 release (`measure-kolibri-quality.py`,
2026-10-09; method in [`docs/quality-method.md`](docs/quality-method.md),
details and raw data in [`docs/kolibri-quality/`](docs/kolibri-quality/README.md)).
Kolibri is numerically sensitive: the FP8 release run against itself with a
different prefill chunking already differs by mean KL 0.036 (p99.9 5.7) on
German and English Wikipedia, because tiny rounding differences tip its
expert routing. Against that floor the 3/6-bit build sits at 2 to 3 times the
noise on Wikipedia (mean KL 0.114), Calibration v5, tool calling and 23 EU
languages, but clearly further out on chat (mean KL 0.40 against a floor of
0.011, 73% same top token). On Belebele and Global-MMLU-Lite (de/en,
multiple choice without reasoning) no difference to the original is
detectable (+0.2 to −1.8 points); equivalence within ±1 point cannot be shown
at these sample sizes. A uniform 3-bit control is worse on every set and
loses significantly on two of them, which is what the 6-bit parts are for.

**Speed** (M5 Pro / 48 GB, mlx-vlm 0.7.4, mlx 0.32.2; decode 2026-10-03,
time to first token 2026-10-08 with `measure-kolibri-ttft.py`):

| context | decode | prefill | first token, cold | first token, APC hit |
|---|---|---|---|---|
| 1k | ~70 t/s | 1620 t/s | 0.8 s | 0.35 s |
| 8k | | 1590 t/s | 5.3 s | 0.4 s |
| 23k | 57 t/s | ~1570 t/s | | |
| 32k | | 1380 t/s | 24 s | 0.6 s |
| 64k | | 1090 t/s | 59 s | 1.4 s |
| 96k | 40 t/s | 885 t/s | **109 s** | – |

No drafter exists for this model, and at 3.5B active parameters decode is
not the bottleneck -- the prefill is. Exact APC works on its mixed
full/sliding cache, with two limits measured on 2026-10-08:

- Snapshots stay in memory only while free RAM covers a reserve on top of the
  prefill reserve and the snapshot. mlx-vlm's automatic reserve (4 GiB here)
  is too large next to 33 GB of weights: follow-up turns from ~32k tokens up
  missed the cache. The script sets `APC_RESERVE_GB=1.5`; with it 8k, 32k and
  64k hit (96k not re-measured).
- With **`reasoning_effort: none`**, a follow-up turn misses the final snapshot:
  the template's empty `<think></think>` in the generation prompt is not
  rendered for earlier turns. Use `low` or higher for multi-turn work.

| variable | default | effect |
|---|---|---|
| `MODEL_ALIAS` | `Kolibri-1-local` | **must** match the model name in the request |
| `ENABLE_APC` / `APC_ENTRIES` | `1` / `2` | prefix cache, snapshots kept warm |
| `APC_RESERVE_GB` | `1.5` | free RAM kept back before a snapshot is stored; empty = mlx-vlm's automatic 4 GiB |
| `APC_DISK_MAX_GB` | `40` | SSD tier cap |
| `KV_BITS` | empty (f16) | the KV cache is small; not needed |
| `PREFILL_STEP` | `2048` | |
| `BIND_HOST` / `PORT` | `127.0.0.1` / `8888` | |
| `STATE_DIR` | `~/.mlx-kolibri` | log and SSD prefix cache |

**Client configuration:**

```yaml
model:
  default: Kolibri-1-local
  base_url: http://localhost:8888/v1
  api_key: sk-local
  context_length: 98304
  max_tokens: 16384
  extra_body:
    reasoning_effort: low
```

- `reasoning_effort` is `none` / `low` / `medium` / `high`, or
  `enable_thinking`, both on the **top level** of the request. Inside
  `chat_template_kwargs` the server ignores them. A request with neither does
  not think. The thinking comes back in `reasoning`, separate from `content`.
- Sampling per the model card: `temperature 1.0`, `top_p 0.97`, `top_k 128`.
- Tool calls go through the `json_tools` parser (`<tool_call>` + JSON).
  Verified: single and parallel calls, nested and boolean arguments, the
  tool-result round trip, streaming. Unprompted, the model prefers one call
  per turn.
- `context_length` 98304 is what was measured (needles found at 23k and
  96k). The model's limit is 262144; beyond 96k is untested here.

`chat-kolibri.sh` loads the model into its own process: `/think
none|low|medium|high`, `/show on|off`, `/temp`, `/system`, `/reset`, `"""` for
multi-line input. The KV cache is kept across turns; changing `/think`
re-prefills the conversation, because the effort is part of Kolibri's system
prompt.

---

## Qwen4-35B-A3B

[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B): a
mixture-of-experts model for text and images, Apache 2.0, with a native
context of 1,048,576 tokens. It has 35B parameters, 3B of them active per
token (256 experts, 8 routed and one shared), in 40 layers: ten groups of
three Gated DeltaNet layers and one sparse-attention layer. It also has a
27-layer vision tower and a 20.5B-parameter n-gram embedding table (PLE),
which is read by row lookup and never multiplied. The release also carries a
2B multi-token-prediction head; the model loader drops it.

**Model code.** mlx-vlm ships `qwen4_moe` since 0.8.3 (upstream `#2897` and
`#2901`); from 2026-12-04 to 12-06 patch `0051` backported both onto 0.8.1.
The local patches `0052` (control strings in message data stay text) and
`0053` (QSA decode without a copy of the KV cache) still apply on top: run
`./patches/apply-patches.sh` after every reinstall of mlx-vlm.

**Checkpoint.** No converted build is published and `install-prereqs.sh`
does not cover this model. The build is made locally from the bf16 release
(106 GiB). The three steps are recorded in the header of `start-mlx_qwen4.sh`;
a conversion script is not in the repository yet.

1. A hard-linked view of the release that uses the plain Hugging Face
   tokenizer and Jinja template from the release's `tokenizer-compat/`. The
   release's main tokenizer is remote code (`tokenization_qwen4.py`) and is
   never run here.
2. Conversion with the model's own quantization predicate: affine 4 bit with
   group size 64, the router gates 8 bit, and the PLE table forced to affine
   4 bit with group size 32, which is the only affine layout the external PLE
   store reads.
3. `ple_storage.prepare_external_ple_model(full, view)` writes a second
   directory of hard links without the PLE tensors, plus a `ple-store.json`
   that points into the full build.

The result is `Qwen4-35B-A3B-MLX-4bit-full` (31 GiB) and the view
`Qwen4-35B-A3B-MLX-4bit`, which is what the server loads. The view reads its
PLE rows from the shards of the full build, so do not delete that one.
Conversion took 42 s with a peak of 34 GB.

**Memory.** 19.2 GiB of weights are active after load. The PLE table
(11.9 GiB) stays in the page cache and is read through mmap, so it does not
count towards the Metal working set. The KV cache costs ~20 KiB per token in
f16 (ten sparse-attention layers with two KV heads each); 64k tokens are
~1.3 GiB. Over a session that included a cold 62k prompt, mlx's peak was
27.2 GiB of a 40 GiB working set.

**Speed** (M5 Pro / 48 GB on mains power, mlx-vlm 0.8.1 with `0051`, mlx
0.32.4). These figures come from the server log of the first session on
2026-12-04, one request per row, and are not a timing series:

| context | prefill, cold | first token, cold | first token, APC hit |
|---|---|---|---|
| 5k | 1240 t/s | 4.1 s | |
| 20k | 990 t/s | 20.6 s | 0.3 s |
| 38k | 1230 t/s | 30.9 s | 0.4 s |
| 62k | 1110 t/s | 56.6 s | 1.5 s |

Decode ran at 49–55 t/s on twelve replies of 105 to 392 tokens, all below
6k tokens of context. At 38k and 62k the log only holds replies of 9 and 10
tokens (41 and 29–33 t/s), which is too short to quote as a rate. A decode
series over the context length has not been measured yet.

**Reasoning.** The template thinks by default, at effort `high`. It accepts
`reasoning_effort` `xhigh`, `high`, `low` and `off` and nothing else:
`medium` or `minimal` raise inside the template and the server answers
HTTP 500, so a client has to map its own levels onto these four. A request
without the field thinks at `high`. `preserve_thinking` defaults to true:
earlier turns keep their reasoning, the prompt prefix stays stable and
follow-up turns hit the prefix cache.

**Sampling** per the model card: `temperature 1.0`, `top_p 0.95`, `top_k 20`
when thinking; `temperature 0.7`, `top_p 0.80`, `top_k 20`,
`presence_penalty 1.5` with thinking off.

| variable | default | effect |
|---|---|---|
| `MODEL_ALIAS` | `Qwen4-35B-A3B-local` | **must** match the model name in the request |
| `ENABLE_APC` / `APC_ENTRIES` | `1` / `4` | prefix cache, snapshots kept warm (~1.3 GiB each at 64k) |
| `APC_DISK_MAX_GB` | `10` | SSD tier cap |
| `APC_SYSTEM_RAM` | `0` | patch `0016`: APC admission budgets against the Metal working set; `1` restores upstream |
| `MLX_CACHE_LIMIT_GB` | `2` | cap on mlx's cache of freed buffers; empty = mlx default |
| `THINKING_BUDGET` | empty | no cap on reasoning tokens |
| `KV_BITS` | empty (f16) | the KV cache is small; not needed |
| `PREFILL_STEP` | `2048` | |
| `WARMUP` / `WARMUP_TOKENS` | `1` / `4500` | one throwaway prompt right after start |
| `BIND_HOST` / `PORT` | `127.0.0.1` / `8888` | |
| `STATE_DIR` | `~/.mlx-qwen4` | log and SSD prefix cache |

**Client configuration:**

```yaml
model:
  default: Qwen4-35B-A3B-local
  base_url: http://localhost:8888/v1
  api_key: sk-local
  context_length: 65536
  max_tokens: 16384
  extra_body:
    reasoning_effort: high    # xhigh | high | low | off
```

`context_length` 65536 is what has been run here (a 62k prompt, cold and as a
follow-up turn). Anything beyond that is untested on this machine.

**What has not been checked.**

- Quality compared with the bf16 release: no KL figures and no benchmark
  yet. `measure-quality.py` has no profile for this architecture.
- The upstream test suites of `#2897` and `#2901` were not run with the
  backport. The import, a load with real weights, generation, and server
  smoke tests with tool calls and the prefix cache were verified.
- No check of image input is recorded.
- The `tokenizer-compat` tokenizer does not distinguish control tokens from
  the same characters in ordinary text. `<think>`, `<|im_end|>` or `<tool_call>` inside
  a user message or a tool result become control-token IDs (checked on
  2026-12-04 with the build's `tokenizer.json`). According to the model card
  the reference encoder tokenizes them as plain text. This matters for agent
  work on files that contain such strings, like chat templates or server
  logs.

---

## Apertus 1.5

[swiss-ai/Apertus-v1.5-8B](https://huggingface.co/swiss-ai/Apertus-v1.5-8B) and
[-70B](https://huggingface.co/swiss-ai/Apertus-v1.5-70B): the fully open
multilingual models of the Swiss AI Initiative (ETH Zurich, EPFL, CSCS),
Apache 2.0 plus the Apertus Acceptable Use Policy, gated on Hugging Face. The
8B reads images and audio as discrete tokens. mlx-vlm does not carry Apertus
1.5 yet (`#1847` waits for `transformers#47662`); the shared venv installs our
fork's branch `apertus1p5-on-v0.7.11`, so the start scripts need no venv of
their own since 2026-10-17. The builds below were made, and are reproduced
byte for byte, with `apertus1p5` @ `ec86ea21` on `mlx 0.32.3` -- point
`MLX_VENV_PY` at such a venv (here `~/src/mlx/.venv-apertus`) for
`verify-build.py`. On `mlx 0.32.4` image and audio codes and long-text logits
are unchanged; greedy text can part on exact bf16 ties.

Both builds are private until swiss-ai decides how converted Apertus 1.5 weights
may be shared under the AUP; until then, convert locally from the gated release.

| build | recipe | quality against the original |
|---|---|---|
| `Apertus-v1.5-8B-MLX-8bit` (private) | 8 bit, image and audio tokenizers in float32 | mean KL 0.002 on every text set (3–7× the noise floor); MMLU 5-shot 66.9% like bf16, equivalent within ±1 point; same 32 greedy tokens as bf16 on 64% of 300 prompts |
| `Apertus-v1.5-70B-MLX-3bit` (private) | text only, decoder 3 bit with AWQ scales, embedding and head 6 bit (`awq-apertus-scales.py`, `convert-apertus-3bit.py`) | not measured against bf16 yet |

Plain round-to-nearest 3 bit breaks Apertus (`up_proj` in front of the xIELU
activation carries large outliers); the 70B therefore gets AWQ scales,
computed layer by layer so the 140 GB bf16 model never has to fit in memory.
Both builds are reproducible byte for byte with the recorded tools
(`verify-build.py`). Details and raw data:
[docs/apertus-quality/](docs/apertus-quality/README.md).

```sh
# 8B: text, image (image_url) and audio (input_audio); thinking per request with "enable_thinking": true
./start-mlx_apertus.sh            # 127.0.0.1:8890
# 70B: text only, 8-bit KV cache by default; clients should stay at 32k context
./start-mlx_apertus70b.sh
```

Thinking is marked `<|inner_prefix|>` … `<|inner_suffix|>`, not `<think>`.
Time to first token is still to be measured on stable mains power.

---

## Patches

Fourteen patches against `site-packages`, applied by `patches/apply-patches.sh`
(idempotent, `--check` / `--revert`). **They vanish on every
`pip install -U mlx-vlm`** -- run it again afterwards.

Eight are **local work** for Qwen3.8-27B, two (`0052`, `0053`) for Qwen4, one
(`0042`) for every DFlash 2 drafter with a sliding window, one (`0043`) for
streaming tool calls over `/v1/responses`, one (`0044`) for Muse Glimmer, one
(`0045`) for structured output on servers with a drafter.
No open foreign PR is carried since 2026-10-29.

What changed on 2026-12-30 (mlx-vlm unchanged, `220faa9`):

- **`0045` is new.** With a drafter loaded, mlx-vlm rejected every request that
  asked for JSON output (`response_format`, or `text.format` on
  `/v1/responses`): "Structured response_format is not supported with
  speculative decoding". Such requests now decode without the drafter; all
  others keep it. For Muse Glimmer the JSON grammar starts only after the
  header of the answer channel (`to=user<|message|>`), because the model
  writes its reasoning and that header first. `test_server`,
  `test_tool_streaming` and `test_generate` pass with the patch.

What changed on 2026-12-29 (mlx-vlm unchanged, `220faa9`):

- **`0044` is new.** Beyond 2048 tokens of context, Muse Glimmer verified
  drafted blocks with an array mask, which excludes mlx's split attention
  kernel for short queries. The full-attention layers now pass the `"causal"`
  mask on and reach that kernel. The effect on speed has not been measured.

What changed on 2026-12-27 (mlx-vlm unchanged, `220faa9`):

- **`0042` is new.** With a DFlash 2 drafter, a follow-up turn of a prompt over
  2047 tokens could fail with HTTP 500 "[full] Negative dimensions not
  allowed": the drafter's empty sliding cache is set to the prompt position,
  and a one-token update then computed a negative buffer size. Seen with Muse
  Glimmer 1.5; the Qwen3.8 drafter has used the same code since 2026-12-21.
  `test_cache`, `test_speculative` and `test_generate` pass with the patch.
- **`0043` is new.** On `/v1/responses` with `stream: true`, tool-call arguments
  that the parser cannot stream (Muse Glimmer's `atem` format) arrived only in
  `function_call_arguments.done`. Clients that collect the deltas, such as the
  Wingman gateway image of June 2026, saw a call without arguments. The server
  now sends them as one delta before `done`. `test_server` and
  `test_tool_streaming` pass with the patch.

What changed on 2026-12-21 (mlx-vlm `c70531e` -> `220faa9`, i.e. 0.8.6 + main @ `3786ac2`):

- **Nothing in the patches.** All ten apply without fuzz; the upstream suites
  pass in full with and without them. [docs/upstream-2026-12-21.md](docs/upstream-2026-12-21.md).

What changed on 2026-12-18 (mlx-vlm `2bec808` -> `c70531e`, upstream `main` @ `ec9a754`; mlx 0.32.4 -> 0.33.0):

- **Nothing in the patches.** All ten apply without fuzz or offset; the
  upstream suites pass in full with and without them under `mlx 0.33.0`.
  [docs/upstream-2026-12-18.md](docs/upstream-2026-12-18.md).

What changed on 2026-12-17 (mlx-vlm `f724b3c` -> `2bec808`, i.e. 0.8.5):

- **Nothing in the patches.** All ten apply to 0.8.5 without fuzz, though
  upstream rewrote much of `server/generation.py` and `generate/ar.py` to
  recover the generation worker after an out-of-memory prefill (`#2917`).
  The upstream suites pass in full with and without them; the greedy hashes
  of Qwen3.8 and Qwen4 are unchanged.
  See [docs/upstream-2026-12-17.md](docs/upstream-2026-12-17.md).

What changed on 2026-12-06 (mlx-vlm `25c51dd` -> `f724b3c`, i.e. 0.8.3):

- **`0051` is gone.** 0.8.3 ships Qwen4 / Qwen4-MoE; 18 of the patch's 20
  files are byte-identical to the release, and the greedy hash of a 2k
  request on Qwen4 is the same on both stacks. The other nine apply without
  fuzz, and the upstream suites pass in full with and without them.
- **`apply-patches.sh` tells leftovers from upstream files.** A file a patch
  created survives a reinstall (it is not in the wheel's `RECORD`), and the
  old check took it for upstream's and skipped the patch: it happened to
  `0052`'s `data_marker.py`. Now such a file is removed and the patch applied.
  See [docs/upstream-2026-12-06.md](docs/upstream-2026-12-06.md).

What changed on 2026-12-04 (mlx-vlm unchanged at `25c51dd`):

- **`0051` is new.** Qwen4 and Qwen4-MoE from upstream `bb224121` (`#2897`)
  and `f7fcdbe3` (`#2901`): the five model directories taken whole, three
  small hunks in shared files (`qwen3_5/speculative_verifier.py`,
  `qwen3_vl/vision.py`, `prompt_utils.py`) and no tests. Upstream's
  `trust_remote_code` gate (`#2863`) and the other `base.py` / `utils.py`
  changes since `0.8.1` are not taken. The patch creates files, so the apply
  script skips it as soon as mlx-vlm ships `qwen4_moe` itself. Verified by
  import, a load with real weights, generation and server smoke tests; the
  upstream suites were not run with it. See
  [Qwen4-35B-A3B](#qwen4-35b-a3b).

What changed on 2026-11-21 (mlx-vlm unchanged at `0dad872`):

- **`0016` is new.** Since `0.7.12` a follow-up turn that fails APC memory
  admission is answered with HTTP 500 (*"The request cannot fit the APC
  prefill memory budget even alone"*). The check reads `free + inactive` from
  `vm_stat`, and that value drops by about the size of the model once the GPU
  runs, because the server's own weights are only counted as available while
  idle (21.6 GiB idle, 8.5-9.5 GiB during a request that allocated under
  1 GiB). A pi session was rejected at 48k tokens with 16-18 GiB of the Metal
  working set free. `0016` adds `QWEN38_APC_SYSTEM_RAM=0`, which turns that
  probe off; `start-mlx_qwen3.8.sh` sets it (`APC_SYSTEM_RAM=1` restores
  upstream). Same two requests back to back: 47,908-token follow-up HTTP 500
  before, 14.1 s with 43,919 cached tokens after; a 63,998-token follow-up
  passes too.
- **64k was the edge of this machine**, patch or not: wired peaked at 40.4 GiB,
  `free + inactive` fell to 1.07 GiB and swap grew by 3.7 GB during that
  follow-up, with a VM and Safari running. Measurements and what the patch
  gives up are in `patches/apply-patches.sh`. 8.4 GiB of that peak were freed
  buffers in mlx's cache; the start script caps the cache at 2 GiB since the
  same evening (`MLX_CACHE_LIMIT_GB`), which leaves wired at 33.5 GiB and swap
  where it was.
- **`verify-apc-followup.py` is the check for it** after every mlx-vlm update:
  two turns back to back at 44k → 48k and 60k → 64k on a throwaway server,
  about six minutes. The suites, the greedy hash and the cold/warm timing at
  28k passed on `0.7.12` and on `0.8.0`; none of them sends a second turn at
  that size.

What changed on 2026-10-29, moving to the `0.7.11` release (+ Apertus 1.5):

- **`0035` and `0036` are gone.** `08d552a2` (in `0.7.11`) keeps single-token
  decode out of Qwen3.5's single-row shortcut, so `0035`'s borrow never ran
  and `0036` no longer applied. Without a drafter, warm decode is 0.966 of
  cold (was 1.001 with both); putting them back gains ~5% warm but undoes
  `08d552a2` and fails its new upstream test, so the 3.5% were accepted.
- The other seven apply without fuzz; upstream suites 2965 passed with and
  without them. Qwen3.8 greedy hash unchanged (`8b8a02630fcd`, cold and
  warm), Apertus 1.5 8B text and tool call ok. `0.7.10`/`0.7.11` bring the
  compaction and hybrid-checkpoint work (`#2602`, `#2612`, `#2613`, `#2617`);
  whether the new checkpoints interact with `0010` is not measured yet.
  Details in [docs/upstream-2026-10-29.md](docs/upstream-2026-10-29.md).

What changed on 2026-10-20, moving to the `0.7.9` release (+ Apertus 1.5):

- **Nothing in the patch set.** All nine apply without fuzz; upstream suites
  pass with and without them. `0.7.9` over `b8bf04c` is `#2545` (sampling
  defaults from `generation_config` in the Python API) and `#2548`
  (`RotatingKVCache` after the buffer wraps). Kolibri's 513-token sliding
  window wraps on every longer prompt: re-checked at 2,000 tokens in chunks,
  bit-identical to `b8bf04c`. Qwen3.8 greedy output unchanged.
  Details in [docs/upstream-2026-10-20.md](docs/upstream-2026-10-20.md).

What changed on 2026-10-17, moving to main @ `b8bf04c` with `mlx 0.32.4`:

- **`0050` is gone.** mlx-vlm ships `kolibri1` since `#2423`; logits on our
  checkpoint are bit-identical. The implementation moved to `kolibri1/` for
  the FP8 tools (see [Kolibri 1](#kolibri-1)).
- **`0036` is new.** `#2273` added `int(offset[0].item())` to the Qwen3.5
  single-row decode path -- a device sync on every step of an exact-APC warm
  hit. Without a drafter warm decode fell to 0.954 of cold; with `0036`, which
  reads the same answer from `_idx` and `left_padding`, it is 1.00 again.
- The other eight apply without fuzz; none is covered upstream. `0013` now only
  matters below `qL 1024`: since `mlx 0.32.3` (`#4416`) the default dispatch
  runs `head_dim 256` with an array mask fused from `qL >= 1024`.
- Re-measured at 28,035 tokens against the old stack on the same day: decode
  without a drafter 15.6 -> 16.0 t/s (cold and warm), DFlash 2 unchanged
  within noise, peak memory with DFlash 2 27.4 -> 25.5 GiB. Greedy output
  differs from `0.7.4`/`mlx 0.32.2` at token 12 on an exact bf16 tie.
  Details in [docs/upstream-2026-10-17.md](docs/upstream-2026-10-17.md).

The set shrank from eleven on 2026-08-28 when the APC redesign landed: `0021`
became obsolete (the separate generation loop it worked around is gone) and
`0030` was replaced by a start-script guard. `0040` went earlier, when DFlash 2
landed upstream.

What changed over 2026-09-02 to 09-04:

- `0013` (fused `head_dim 256`) had **never once fired on the server**. It
  declined array masks, and the batching generator's `BatchKVCache` passes down
  nothing else -- so the start banner read `fused` while all 16 full-attention
  layers ran unfused. Measured per layer at `qL=2048 / kL=22747`: 2362 MiB
  unfused against 205 MiB fused, 83.9 ms against 68.7 ms. The `FUSED_OK` probe
  was rewritten with it; it used to ask only whether mlx knows the `force_fused`
  argument, which says nothing about whether the path is taken.
- `0032` (upstream PR `#2096`, drafter priming under chunked prefill) came in on
  09-02 and went out again on 09-04. It does what it says -- acceptance 48.2% ->
  54.7% over 24 measured runs -- but decode throughput did not move and it held
  1.5-3 GiB of per-chunk hidden captures on long prompts. On a machine at 95% of
  its working set that is the wrong trade. `./measure-drafter-acceptance.py` is
  the instrument, and it stays.
- `0033` (upstream PR `#2072`) was added on 09-04 against three OOMs in two
  days: the exact-APC snapshot store cloned the live prompt cache, and that
  clone -- not the prefill -- was the call site. `APC_ENTRIES` on `roomy` went
  3 -> 2 alongside it.
- `0031` and `0034` are **gone** since `0.7.0` (2026-09-07): the release carries
  `#2152` and `#2090`, which do what they did.
- The same release carries `#1822`, and that one matters. Until it, `--kv-bits`
  was **silently ignored** on any server running a drafter with a single
  sequence -- which is this setup. Confirmed here from the safetensors headers
  of our own APC snapshots: all 16 full-attention layers stored dense while the
  banner advertised 32 KiB/token (upstream issue `#2093`). KV quantisation only
  became measurable with `0.7.0`, and it is still off by default -- see
  `docs/memory.md`.

What changed on 2026-09-17, moving to main @ `548b09b`:

- `0033` is **gone**. `#2072`, the PR it carried, was closed unmerged upstream
  on 2026-09-10, and `#2182` plus `#2262`
  bound the same peak from the other end: the manager sizes a snapshot before
  deciding, keeps at most `memory_max_bytes` resident and spills anything larger
  straight to disk, explicitly without a second clone. The rejects made the call
  -- 2 of 13 hunks fail against the `0.7.1` tag, **5 of 13 against main**, across
  all four files, and the `ar.py` hunk fails because upstream now contains it
  verbatim. Reanchoring five hunks onto a planner being rewritten weekly, for a
  peak the rewrite already bounds, is the wrong trade. What is genuinely lost:
  `#2072`'s per-layer requantise-on-restore and the no-copy promotion of a
  consumed single `KVCache` row.
- `0015` was **reanchored into another file**. Upstream lifted
  `_decode_quantized_linears_fused` out of `models/qwen3_5/language.py` into the
  shared `speculative/ops/linear.py` and dropped the `_qwen3_5_` prefix from the
  module attribute. The body is unchanged, so the patch is the same two lines in
  a new place -- but against the **old** anchor hunk 1 still applies while hunk 2
  does not, which would leave a tree that looks patched and has an inert switch.
  There is still no opt-out upstream, so the 9 GiB floor remains the default.
  Re-verified in production after the move: `mem active` 17.07 GiB after five
  requests with the drafter, against the 26.00 GiB the fusion costs.
- The other six applied unchanged, `0013` included -- re-probed through the
  patched entry point with the real server mask, fused at `qL` 512/1024/2048.
- New in the banner: **`APC resident cap`**. Since `#2182` a snapshot above
  `min(8 GiB, working_set/10)` is not kept in RAM but on SSD -- 4.0 GiB here,
  i.e. ~32,768 tokens per snapshot at two entries, *below* the `roomy`
  `context_length`. It is reported, not fed into the budget arithmetic; the long
  note above `budget()` in the start script records why that was tried and
  reverted.

What changed on 2026-09-29, moving to the `0.7.4` release:

- **Nothing in the patch set.** All eight apply to `v0.7.4` without rejects;
  dependencies are unchanged. On this setup's path the release brings `#2357`
  (Qwen3.5 left-padding info is recomputed per decode step instead of cached),
  `#2358` (temperature clamp and a rewritten top-p in the verify sampler) and
  the tool-call fixes `#2344` / `#2365` / `#2369` -- a `qwen3_coder` call whose
  schema has a boolean property (`"x": true`) was silently dropped before.
- Re-measured, 26,690 tokens: with DFlash 2 cold 22.2 / 22.9 t/s, warm/cold
  0.96; without a drafter 16.0 / 16.1 t/s, warm/cold 1.00. Greedy output
  unchanged (`31b90e180e38`, checked cold on a fresh `STATE_DIR`). `#2210` is
  still upstream; `0035` stays.
- **`mlx 0.32.3` measured and not adopted.** Its D256 memory fix (`#4505`) is
  for the non-NAX kernel (M4 and older); `#4416` makes default dispatch fused
  only from `qL >= 1024`, so `0013` is still needed. Throughput unchanged,
  greedy output shifts on a near-tie. The pin stays at `0.32.2`.
  Details in [docs/upstream-2026-09-29.md](docs/upstream-2026-09-29.md).

What changed on 2026-09-25, moving to the `0.7.3` release:

- **Nothing in the patch set.** All eight apply to `573562d` without rejects;
  the files they touch are unchanged since `0.7.2`. The release brings `#2328`
  (the `#2310` fix) and new models; it also raises `mlx-audio` to `>=0.5.2`.
- Re-measured, 26,690 tokens: with DFlash 2 cold 21.6 / 22.5 t/s, warm/cold
  0.98; without a drafter warm/cold 1.00 with `0035` and 0.655 without it, so
  `#2210` is still upstream in `0.7.3`. Greedy output unchanged from `0.7.2`.
  Details in [docs/upstream-2026-09-25.md](docs/upstream-2026-09-25.md).

What changed on 2026-09-24:

- **`0035` added** (upstream PR `#2336`, open). Fixes `#2210` for runs without
  a drafter; a no-op with one. See the `ENABLE_SPEC_DECODE=0` note above and
  [docs/upstream-2026-09-24.md](docs/upstream-2026-09-24.md).

What changed on 2026-09-21, moving to the `0.7.2` release:

- **Nothing in the patch set.** The same seven patches, applied to `a74c7de`
  without fuzz. The files they touch are byte-identical to main @ `548b09b`,
  so the 09-17 verification still stands and none of it was re-measured.
- The install got simpler: plain version pin, no separate `--no-deps` step.

```sh
./patches/apply-patches.sh --check
```

Each patch is documented in the header of that script: origin, the measurement
that justifies it, and its rollback switch. That is the authoritative place; it
is not duplicated here.

---

## Diagnostics

```sh
# Is the prefix cache hitting? (turn 2 must show cached_tokens > 0)
rg "Prefill completed" ~/.mlx-qwen38/logs/server.log | tail -5

# Memory over time (WARNING from 85%)
rg "mem active" ~/.mlx-qwen38/logs/server.log | tail -20

# Patch status
./patches/apply-patches.sh --check

# Did the cache get REUSED, not just written? (new since upstream #2270)
curl -s localhost:8888/metrics | python3 -m json.tool | rg "stored_tokens|restored_tokens|memory_skips"

# APC disk tier, per namespace
du -sh ~/.mlx-qwen38/apc/*/

# Kolibri and Qwen4: same commands, log and APC under ~/.mlx-kolibri and ~/.mlx-qwen4

# Did the machine fall asleep mid-request?
pmset -g log | grep -E "Entering Sleep state|Wake Requests" | tail -5
```

| symptom | cause |
|---|---|
| `cached_tokens=0` in turn 2 | mlx-vlm < 0.6.13, or the snapshot was evicted (`APC_ENTRIES`) |
| `cached_tokens=0` from the first short prompt onwards, `memory_skips` rising | a downgrade to the `0.7.1` **tag** (upstream #2259) -- needs `0.7.2`, see above |
| `cached_tokens=1` on large prompts | mlx-vlm < 0.6.14 (short-prompt bug, PR #1901) |
| HTTP 401 / HF download on a request | model name ≠ alias symlink |
| HTTP 500 on every request | `reasoning_effort` outside the accepted set (Qwen4: only `xhigh`, `high`, `low`, `off`) |
| `[METAL] Insufficient Memory` | context over budget → lower `context_length` or set `KV_BITS=8` |
| `APC_ENTRIES N -> capped to M` | `context_length` too high for the working set |

**On battery the Mac falls asleep mid-generation.** The log then reports
plausible `elapsed`/`rate` values while the wall clock jumps by minutes. Put
`caffeinate -dimsu` in front of measurements and long agent runs.

A `[METAL] Insufficient Memory` stack trace shows the **location** of the next
allocation, never the cause. Diagnostic order: `ENABLE_APC=0` to isolate, then
clear the SSD tier, and only then touch `APC_ENTRIES` or `context_length`.

---

## Documentation

| | |
|---|---|
| [docs/memory.md](docs/memory.md) | sizing, the memory investigation, what was ruled out and why |
| [docs/drafter.md](docs/drafter.md) | DFlash 2 vs MTP, measurements, patch dependency |
| [docs/build-mlx.md](docs/build-mlx.md) | building mlx 0.32.2 for fused `head_dim 256` |
| [docs/flash-next.md](docs/flash-next.md) | Qwen3.8-Flash-Next (177B) on 48 GB: how to spot a broken conversion, external PLE, expert offloading, why it lands at 4 tok/s |
| `docs/upstream-*.md` | each upstream check and upgrade, with the measurements behind it |
| [docs/quality-method.md](docs/quality-method.md) | how we measure a quantized build against its original (KL distribution, noise floor, equivalence tests, MMLU 5-shot, Divergence @32) |
| [docs/kolibri-quality/](docs/kolibri-quality/README.md), [docs/apertus-quality/](docs/apertus-quality/README.md) | results and raw data per model |
| `patches/apply-patches.sh` | the patch set, each with its measurement |

---

## Files

| file | purpose |
|---|---|
| `install-prereqs.sh` | complete setup from a fresh macOS, idempotent |
| `start-mlx_qwen3.8.sh` | Qwen3.8-27B server start, profiles, live budget calculation |
| `start-mlx_kolibri.sh` | Kolibri 1 server start |
| `chat-kolibri.sh` | Kolibri 1 terminal chat, no server |
| `start-mlx_qwen4.sh` | Qwen4-35B-A3B server start; needs the checkpoint built by `convert-qwen4.py` |
| `start-mlx_glimmer.sh` | Muse Glimmer 1.5 30B server start with its DFlash 2 drafter; download commands in the header |
| `start-ds4_mistral5-nano.sh` | Mistral 5 Nano server start on `ds4`, with SSD streaming of the experts |
| `patches/ds4/0001-sse-keepalive-switch.patch` | lets `ds4-server` turn off its SSE keepalive comments, which break the Wingman gateway; made against ds4 `f2593ef`, apply with `patch -p1` in the ds4 checkout and rebuild (`apply-patches.sh` does not cover it) |
| `start-fermion_neutrino2.sh` | Neutrino-2 server start on Fermion's runtime |
| `convert-qwen4.py` | Qwen4-35B-A3B bf16 release → 4-bit MLX checkpoint with external PLE table; `--other-bits 8` for the mixed 4/8-bit recipe, `--compat-view` for the reference view the quality tool loads |
| `convert-kolibri.py` | Kolibri 1 FP8 release → mixed 3/6-bit MLX checkpoint |
| `kolibri1/` | our Kolibri 1 model package (formerly patch `0050`), loaded by the conversion and quality tools in place of mlx-vlm's |
| `measure-quality.py` | quantization loss of a build vs its original, layer-streamed: KL distribution, noise floor, multiple choice with equivalence tests (profiles `kolibri`, `kolibri11`, `apertus`, `qwen4`) |
| `measure-kolibri-quality.py`, `measure-apertus-quality.py` | the same with the profile fixed |
| `measure-mmlu.py` | MMLU 5-shot, Hendrycks format, shared prefix, validated harness |
| `measure-divergence.py` | Divergence @32: greedy 32-token trajectories against the original |
| `quality-tables.py`, `quality-summary.py` | doc tables and verified-label summary from a result |
| `start-mlx_apertus.sh`, `start-mlx_apertus70b.sh` | Apertus 1.5 8B / 70B server start |
| `awq-apertus-scales.py`, `convert-apertus-3bit.py` | Apertus 1.5 AWQ scales layer by layer, 3/6-bit conversion |
| `verify-build.py`, `strip-prefix.py`, `rename-keys.py` | reproduce and compare a build with the published one; key-layout tools |
| `power-guard.sh` | pauses long measurement runs while the battery is low |
| `aider-polyglot.sh` | Aider Polyglot benchmark in Docker against the local server |
| `measure-greedy-hash.py` | greedy-output fingerprint of a running server, before/after an upgrade |
| `measure-kolibri-ttft.py` | Kolibri 1 time to first token, cold and on an exact-APC hit |
| `watchdog-mlx_qwen3.8.sh` | restarts the server before memory fills up |
| `download-mlx-model.sh` | resumable HuggingFace downloader, with size check |
| `convert-dflash2-drafter.py` | quantizes the DFlash 2 drafter (bf16 → 4bit) |
| `measure-drafter-acceptance.py` | acceptance rate across the chunked-prefill boundary (patch `0032`) |
| `measure-batch-cache-retention.py` | idle GPU-memory floor between requests -- does a finished request give its KV cache back? (upstream #2310) |
| `measure-apc-warm-decode.py` | decode rate on an exact-APC warm hit against a cold request (issue `#2210`) |
| `verify-apc-followup.py` | two turns back to back at 44k → 48k and 60k → 64k: is the follow-up admitted and served from the snapshot (patch `0016`); run after every mlx-vlm update |
| `set-iogpu-wired-limit.sh` | computes `iogpu.wired_limit_mb` from `hw.memsize`, clamps |
| `install-wired-limit-daemon.sh` | installs helper + LaunchDaemon, idempotent |
| `patches/apply-patches.sh` | apply / check / revert patches |

---

## Where the numbers come from

All values marked "measured" come from an **M5 Pro / 48 GB** machine (mlx-vlm
0.6.13/0.6.15, Qwen3.8-27B-4bit, `temperature=0`; Kolibri 1 with mlx-vlm 0.7.4;
Qwen4 with mlx-vlm 0.8.1 and patch `0051`, from the log of one server session). The memory calculation is
arithmetic from `config.json` and the file sizes and holds on any machine; the
throughput figures for 32 GB are estimates scaled via memory bandwidth, and
marked as such.

---

## License

[MIT No Attribution](LICENSE) (SPDX: `MIT-0`) -- copy, adapt and reuse without
attribution.
