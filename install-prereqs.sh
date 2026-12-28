#!/usr/bin/env zsh
# ─────────────────────────────────────────────────────────────────────────────
# Prerequisites for local-sovereign-mlx  -  Apple Silicon, 32 GB and up
#
# Sets up everything start-mlx_qwen3.8.sh and start-mlx_kolibri.sh need,
# starting from a fresh macOS: Xcode CLT -> uv -> venv (Python 3.12) ->
# mlx-vlm + patches -> model weights -> directories. Idempotent: re-runnable,
# completed steps are skipped, downloads resume.
#
# Usage:
#   ./install-prereqs.sh                 # Qwen3.8-27B + drafter, pinned versions
#   ./install-prereqs.sh --model kolibri # Kolibri 1 instead (48 GB, 33 GiB download)
#   ./install-prereqs.sh --model all     # both
#   ./install-prereqs.sh --skip-model    # software only, no download
#   ./install-prereqs.sh --latest        # newest versions instead of the pinned ones
#   ./install-prereqs.sh --check         # verify only, change nothing
#
# Env overrides:  MLX_HOME (default ~/src/mlx), MLX_MODELS, PYTHON_VERSION
#
# WHAT THIS SCRIPT DOES NOT DO: sudo. The wired limit (iogpu.wired_limit_mb) is
# the most important tuning step but changes system state -- the necessary
# commands are only PRINTED at the end, see also README.md.
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

BUNDLE_DIR="${0:A:h}"
MLX_HOME="${MLX_HOME:-$HOME/src/mlx}"
MLX_MODELS="${MLX_MODELS:-$MLX_HOME/models}"
VENV_DIR="$MLX_HOME/.venv"
VENV_PY="$VENV_DIR/bin/python"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"

SKIP_MODEL=0
PINNED=1
CHECK_ONLY=0
WANT_MODEL=qwen
_next_is_model=0
for a in "$@"; do
  if (( _next_is_model )); then WANT_MODEL="$a"; _next_is_model=0; continue; fi
  case "$a" in
    --model)      _next_is_model=1 ;;
    --model=*)    WANT_MODEL="${a#--model=}" ;;
    --skip-model) SKIP_MODEL=1 ;;
    --latest)     PINNED=0 ;;
    --check)      CHECK_ONLY=1 ;;
    -h|--help)    sed -n '2,23p' "$0"; exit 0 ;;
    *) echo "Unknown option: $a"; exit 1 ;;
  esac
done
case "$WANT_MODEL" in
  qwen|kolibri|all) ;;
  *) echo "--model must be qwen, kolibri or all (got: '$WANT_MODEL')"; exit 1 ;;
esac
WANT_QWEN=0; WANT_KOLIBRI=0
[[ "$WANT_MODEL" == kolibri ]] || WANT_QWEN=1
[[ "$WANT_MODEL" == qwen ]]    || WANT_KOLIBRI=1

# Pinned state, VERIFIED as working on an M5 Pro / macOS 26 (2026-12-21).
#
# 2026-12-28: no release since 2026-12-21. This machine runs a local build of
# mlx main @ 5cb41f97 (reports "0.34.0.dev20261228+5cb41f97"), installed by
# hand over the pinned wheel. PINS stays at the released 0.33.0, so a run of
# this script puts 0.33.0 back. mlx-vlm is unchanged (220faa9, twelve
# patches). Build, checks and rollback: docs/upstream-2026-12-28.md.
#
# 2026-12-21: mlx-vlm 0.8.6 (tagged 2026-12-21 at aaa362c) plus three later
# commits on main, among them #2674 (a DFlash2 drafter's candidate selector
# now also runs under greedy decoding). The pin is 220faa9 on our fork, branch
# apertus1p5-on-main-3786ac2 = main @ 3786ac2 + the same three Apertus 1.5
# commits (no conflict). Reports "0.8.6". mlx stays 0.33.0. The ten patches
# apply without fuzz; the upstream suites pass in full with and without them
# (docs/upstream-2026-12-21.md).
#
# 2026-12-18: mlx 0.33.0 (released 2026-12-18) and mlx-vlm main @ ec9a754 (no
# release after 0.8.5). The pin is c70531e on our fork, branch
# apertus1p5-on-main-ec9a754 = main + the same three Apertus 1.5 commits (no
# conflict). Main reason: mlx 0.33.0 carries the allocation-failure fixes we
# waited for (#5009, #5084, #5128, #5162). mlx-audio rises 0.6.3 -> 0.6.12
# (0.6.3 pins mlx==0.32.4). The ten patches apply without fuzz; the upstream
# suites pass in full with and without them (docs/upstream-2026-12-18.md).
#
# 2026-12-17: mlx-vlm 0.8.5 (tagged 2026-12-15 at 17b6dd1). The pin is 2bec808 on
# our fork, branch apertus1p5-on-v0.8.5 = the v0.8.5 tag + the same three
# Apertus 1.5 commits (no conflict). Reports "0.8.5" like the tag; the
# "<- git 2bec808" suffix below tells the two apart. Main reason: the
# generation worker survives an out-of-memory prefill (#2917, fixes #2916).
# The ten patches apply without fuzz (details in docs/upstream-2026-12-17.md).
# mlx stays 0.32.4.
#
# 2026-12-06: mlx-vlm 0.8.3 (tagged 2026-12-04 at d3effe6). The pin is f724b3c on
# our fork, branch apertus1p5-on-v0.8.3 = the v0.8.3 tag + the same three
# Apertus 1.5 commits (no conflict). Reports "0.8.3" like the tag; the
# "<- git f724b3c" suffix below tells the two apart. 0.8.3 ships Qwen4 /
# Qwen4-MoE (#2897, #2901), so patch 0051 is gone; 0.8.2 brought the
# trust_remote_code gate for a checkpoint's model_file (#2863), so the
# Kolibri 1.1 and Hy-MT3 start scripts export MLX_TRUST_REMOTE_CODE=true.
# Ten patches apply without fuzz; the upstream suites pass in full with and
# without them, the 95 Inkling failures of 11-25 included (counts in
# docs/upstream-2026-12-06.md). mlx stays 0.32.4 (0.32.5 still waits for a
# timing run).
#
# 2026-11-25: mlx-vlm 0.8.1 (tagged 2026-11-23 at 36494b4). The pin is 25c51dd on
# our fork, branch apertus1p5-on-v0.8.1 = the v0.8.1 tag + the same three
# Apertus 1.5 commits (no conflict). Reports "0.8.1" like the tag; the
# "<- git 25c51dd" suffix below tells the two apart. 0.8.1 brings #2806 (the
# prefill step drops its lazy logits before the APC admission; found on a
# 48 GB M5 Pro serving Qwen3.8-27B), one generation stream for ordinary and
# speculative decoding (#2753), the tool-call rework of server/openai.py
# (#2784/#2786/#2817) and the CLI thinking default of #2747 (the server still
# sends enable_thinking explicitly). Eight patches apply without fuzz; the
# upstream suites give the same counts with and without them (counts in
# docs/upstream-2026-11-25.md). The 95 red tests are Inkling response-template
# server tests that need a newer transformers than 5.15.1 (green with 5.23.0;
# none of our checkpoints has a response template). mlx 0.32.5 (released
# 2026-11-25) passes the same suites in the test venv but stays uninstalled
# until a timing run on AC power.
#
# 2026-11-16: mlx-vlm 0.8.0 (tagged 2026-11-16 at 2d80954). The pin is 0dad872 on
# our fork, branch apertus1p5-on-v0.8.0 = the v0.8.0 tag + the same three
# Apertus 1.5 commits (no conflict this time). Reports "0.8.0" like the tag;
# the "<- git 0dad872" suffix below tells the two apart. 0.8.0 brings the
# /v1/embeddings buffer-cache clear (#2665, NOT in 0.7.12 despite the 11-06
# note), the tool-streaming SyntaxError guard (#2711), drafter calls on the
# generation stream plus Metal copy kernels for the hybrid state cache
# (#2708/#2738, Qwen3.8 + MTP), and model-loading progress under /health
# (#2732/#2735). Seven patches apply without fuzz; upstream suites pass with
# and without (counts in docs/upstream-2026-11-16.md).
#
# 2026-11-06: mlx-vlm 0.7.12 (tagged 2026-11-04 at 7230940; upstream moved to
# Neywa-Labs/mlx-vlm, the Blaizzy URL redirects). The pin is 63e2fe6 on our
# fork, branch apertus1p5-on-v0.7.12 = the v0.7.12 tag + the same three
# Apertus 1.5 commits (one conflict, the MODEL_CONFIG entry next to upstream's
# mistral_large4 in prompt_utils.py). Reports "0.7.12" like the tag; the
# "<- git 63e2fe6" suffix below tells the two apart. 0.7.12 brings APC memory
# admission (#2645/#2646: a memory-refused restore waits instead of turning
# into a cold prefill) and bounded prefill (#1630). Seven patches apply without
# fuzz; upstream suites 4070 passed with and without. docs/upstream-2026-11-06.md.
#
# 2026-10-29: mlx-vlm 0.7.11 (tagged 2026-10-28 at 527c513). The pin is
# a5cfdcf on our fork, branch apertus1p5-on-v0.7.11 = the v0.7.11 tag + the
# same three Apertus 1.5 commits (one test-only conflict in test_processors.py,
# upstream's "atem" wire example). Reports "0.7.11" like the tag; the
# "<- git a5cfdcf" suffix below tells the two apart. 0.7.10/0.7.11 bring the
# compaction and hybrid-checkpoint work (#2602, #2612, #2613, #2617) and
# 08d552a2, which retires patches 0035/0036 (warm decode without a drafter
# 0.966 of cold, was 1.001 -- accepted, see patches/apply-patches.sh DONE).
# mlx-audio rises to >= 0.6.2 (0.6.3 resolved). Seven patches, upstream suites
# 2965 passed with and without; Qwen3.8 greedy hash 8b8a02630fcd unchanged,
# Apertus 1.5 8B text and tool call ok. docs/upstream-2026-10-29.md.
#
# 2026-10-20: the RELEASE is back. mlx-vlm 0.7.9 (tagged 2026-10-19 at
# 9527f2d) is b8bf04c + #2545 + #2548 and carries #2525/#2510/#2527. The pin
# is 60d4005 on our fork, branch apertus1p5-on-v0.7.9 = the v0.7.9 tag + the
# same three Apertus 1.5 commits; everything outside models/apertus1p5 and
# four one-line additions is the release. Reports "0.7.9" like the tag, so the
# "<- git 60d4005" suffix below is what tells the two apart. A plain
# "mlx-vlm==0.7.9" works for Qwen3.8 and Kolibri but has no Apertus 1.5.
#   #2545  CLI/Python generate() take temperature/top_p/top_k from the
#          checkpoint's generation_config when the caller passes none (they
#          decoded greedily before). Our tools pass them explicitly; new
#          scripts that want greedy must say temperature=0.
#   #2548  RotatingKVCache chunked prefill and positions after the buffer
#          wraps. Kolibri's sliding window is 513, so every longer prompt
#          wraps: re-checked at 2,000 tokens in 512-token chunks, logits and
#          16 decode tokens bit-identical to b8bf04c, upstream and our
#          kolibri1/ alike. BatchKVCache (0036's invariant) is untouched.
# All nine patches apply without fuzz; upstream suites 2594 passed with and
# without them. Qwen3.8 greedy hash unchanged. docs/upstream-2026-10-20.md.
#
# 2026-10-17: mlx-vlm is on a GIT COMMIT again, main @ b8bf04c (reports
# "0.7.8", the same string as the 0.7.8 tag, which lacks the three PRs below).
# Not a release because the fixes that matter here landed after v0.7.8:
#   #2525  a finished SpeculativeGenerationBatch kept its whole prompt cache
#          resident until the next prefill completed -- with a drafter, the
#          previous context sat in memory through the next request's prefill.
#   #2510  qwen3_5 ragged decode read K/V through mx.contiguous, copying each
#          full-attention layer's KV cache on every decode step (B > 1).
#   #2527  bf16 parity of the fused quantized projections under mlx 0.32.4.
# Plus, from the 0.7.5-0.7.8 releases: #2498 (tool schemas rendered with
# sorted keys, so equivalent tool lists hit the same APC prefix), #2442
# (packed gated-delta kernel for Qwen3.5 prefill), #2273, #2423 (Kolibri 1
# upstream, which replaces patch 0050 for serving).
# main requires mlx>=0.32.4; 0.32.4 is what it is tested against. With the
# v0.7.8 TAG, mlx 0.32.4 fails 111 speculative parity tests (fixed by #2527),
# so tag and mlx version must not be mixed. All patches but 0050 apply to
# b8bf04c without fuzz; the upstream suites for cache/generate/speculative/
# server/gated_delta/tool_streaming pass with and without them (1831).
# The git requirement sits INSIDE PINS together with the exact mlx pin, so uv
# resolves both at once and cannot slide mlx down (the 09-17 --no-deps trap).
# Move back to a plain version pin with the first release that contains
# #2525 (done 2026-10-20, see above). Measured: docs/upstream-2026-10-17.md.
#
# Same day, later: the commit is 1381242 on OUR fork, branch
# apertus1p5-on-b8bf04c = upstream b8bf04c + the three Apertus 1.5 commits
# (models/apertus1p5, the apertus tool parser, one line each in
# models/apertus, prompt_utils, utils, tools/registry). Nothing on the Qwen3.8
# or Kolibri path differs from b8bf04c, all patches apply to it, and the
# Apertus start scripts no longer need a venv of their own. Back to upstream
# once Apertus 1.5 lands there (#1847, waiting for transformers#47662).
# ~/src/mlx/.venv-apertus (mlx 0.32.3, apertus1p5 @ ec86ea21) stays: the
# published Apertus builds are reproduced bit for bit in exactly that state.
#
# 0.7.4 (2026-09-28, tagged at 0009367) over 0.7.3: on this setup's path #2357
# (Qwen3.5 left padding), #2358 (sampler clamp / top-p) and the tool-call fixes
# #2344/#2365/#2369. No dependency changes; all eight patches apply without
# rejects. mlx stays 0.32.2: 0.32.3 was measured on the same day and brings
# nothing for M5 / NAX / head_dim 256 that patch 0013 does not already cover.
# Re-measured: docs/upstream-2026-09-29.md.
#
# 0.7.3 (2026-09-24, tagged at 573562d) over 0.7.2: for this setup it adds only
# #2328 (the #2310 closure-cycle fix, measured harmless here). apc*.py,
# speculative/, models/qwen3_5/, models/cache.py, server/generation.py and
# tools/ are unchanged; all eight patches apply without rejects. It raises
# mlx-audio to >=0.5.2 (uv moved 0.4.8 -> 0.5.6, `uv pip check` clean) and keeps
# mlx>=0.32.2. Re-measured after the move: docs/upstream-2026-09-25.md.
#
# mlx-vlm is back on a PLAIN VERSION PIN. Between 2026-09-17 and 2026-09-21 it
# was pinned to a git commit (main @ 548b09b) because the 0.7.1 tag carried
# #2182 (the APC memory planner) without its fix #2262, and on a HYBRID model
# that combination silently kills exact APC: Qwen3.8-27B carries 48 GDN layers
# whose recurrent state does not scale with tokens, so one short prompt sets a
# bytes/token ratio ~10x too high, every later prefill over-reserves, and the
# manager stops storing AND restoring for the rest of the process (#2259). This
# server's traffic is short agent turns, so the tag would have lost the prefix
# cache within minutes of every start, without an error in the log.
#
# 0.7.2 (2026-09-21, tagged at a74c7de) ends that. Checked before switching, by
# diffing the tag against the commit that had been running:
#     apc.py  apc_adapters.py  apc_coordinator.py
#     models/base.py  speculative/  server/generation.py
#   -> no differences at all.
# The entire APC and speculative-decoding surface -- everything the seven
# patches touch, and everything #2259 was about -- is byte-identical to
# 548b09b. This upgrade is therefore administrative: the same code, from a
# release instead of a commit. All seven patches apply to a74c7de without fuzz.
#
# What the tag adds on top of the commit: #2291 (Anthropic tool-call turns with
# no text no longer crash the chat template), #2260 (Chat/Responses parity),
# #2320 (400 instead of a TypeError when a chat model is sent to /v1/audio/*),
# #2286 (a named error instead of AttributeError for caches that cannot batch),
# plus new models. One behaviour change to know about: model discovery now runs
# by DEFAULT, so /v1/models also lists what is in the HF cache, and the
# --model-discovery flag is gone (--model-dir replaces it; we use neither).
# What it does NOT add: #2310, the KV-cache leak in
# GenerationBatch._eval_pending_state, is still present in 0.7.2.
#
# NEVER go back to 0.7.1 -- it is the one release this setup cannot run. The
# start script tests for the MECHANISM (_bytes_per_token in apc.py) rather than
# the version string, and warns.
#
# mlx 0.32.2 is on PyPI since 2026-08-25, including mlx-metal and
# macosx_26_0_arm64 wheels -- the source build documented in docs/build-mlx.md
# is no longer needed. Patch 0013 is still required (the default dispatch still
# does not route to force_fused) and applies unchanged; re-verified on
# 548b09b through the patched entry point with the real server mask, fused at
# qL 512/1024/2048.
#
# UPGRADE CAREFULLY: every install wipes the patches out of site-packages --
# run ./patches/apply-patches.sh afterwards.
# --latest gets you something newer; apply-patches.sh may then report "CONFLICT"
# (meaning: merged upstream -> delete the patch) and the measured values in the
# start script no longer hold unexamined.
# mlx-vlm is inside PINS since 0.7.2, and stays there as a git requirement:
# resolved together with the exact mlx pin below, uv keeps mlx where it is.
# The --no-deps install of 09-17 existed because a SEPARATE git install let uv
# reconsider mlx, drop it to 0.32.1, and silently disable patch 0013.
# mlx-lm stays 0.31.3: nothing in 0.32.x is on our path (no Kolibri, no
# Apertus 1.5; mlx-vlm no longer imports mlx-lm at all, it vendors the gated
# delta kernel), and the quality tools' numbers are measured against it.
PINS=(
  "mlx==0.33.0"
  "mlx-lm==0.31.3"
  "mlx-vlm @ git+https://github.com/here-be-dragons-ai/mlx-vlm@220faa9edfaca0b5e05e899ebd300a1d06053ee5"
  "transformers==5.15.1"
  "numpy==2.5.2"
  "huggingface-hub==1.27.0"
  "pillow==12.3.0"
)

MODEL_REPO="mlx-community/Qwen3.8-27B-4bit"
MODEL_DIR="$MLX_MODELS/Qwen3.8-27B-MLX-4bit"
DRAFT_REPO="mlx-community/Qwen3.8-27B-MTP-4bit"
DRAFT_DIR="$MLX_MODELS/Qwen3.8-27B-MTP-4bit"
MODEL_ALIAS="${MODEL_ALIAS:-Qwen3.8-27B-local}"
# Kolibri 1: experts 3 bit, rest 6 bit, router bf16 -- made by
# convert-kolibri.py from Aleph-Alpha/Kolibri-1 (FP8) and published as-is.
# Served by mlx-vlm's own kolibri1 (#2423, on main since 2026-10-06); the
# conversion and quality tools use this repository's kolibri1/ instead.
KOLIBRI_REPO="here-be-dragons-ai/Kolibri-1-MLX-3bit"
KOLIBRI_DIR="$MLX_MODELS/Kolibri-1-MLX-3bit"
KOLIBRI_ALIAS="Kolibri-1-local"
# Download size: Qwen model ~15.0 GiB (3 shards + tokenizer), drafter
# ~0.25 GiB; Kolibri ~33 GiB.
NEEDED_GB=$(( WANT_QWEN * 20 + WANT_KOLIBRI * 36 ))

ok()   { echo "  ✓ $*" }
info() { echo "  · $*" }
warn() { echo "  ⚠️  $*" >&2 }
die()  { echo "  ✗ $*" >&2; exit 1 }

echo "──────────────────────────────────────────────────────────────"
echo "  local-sovereign-mlx  -  setup for Apple Silicon (32 / 48 GB)"
echo "  Selection   : --model $WANT_MODEL"
echo "  Target venv : $VENV_DIR"
echo "  Models      : $MLX_MODELS"
echo "──────────────────────────────────────────────────────────────"

# ── 1. Hardware/OS ────────────────────────────────────────────────────────────
echo
echo "[1/8] Hardware & macOS"
[[ "$(uname -s)" == "Darwin" ]] || die "Not macOS."
[[ "$(uname -m)" == "arm64" ]]  || die "Not Apple Silicon (uname -m = $(uname -m)). MLX needs arm64."
CHIP=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "?")
RAM_GB=$(( $(sysctl -n hw.memsize) / 1073741824 ))
ok "$CHIP · ${RAM_GB} GB RAM · macOS $(sw_vers -productVersion)"
# Wired-limit recommendation: RAM minus a reserve for macOS, computed in
# absolute terms (6 GiB up to 32 GB of RAM, 8 GiB above). Same rule as in
# set-iogpu-wired-limit.sh -- the rationale lives there.
#
# CAREFUL, A DANGEROUS VALUE USED TO LIVE HERE: until 2026-08-24 this branch
# suggested 45056 for RAM >= 44 GB. On a 48 GB machine that is only 4 GiB of
# reserve, and that exact value is what drove the test machine into a kernel
# panic on 2026-08-21 (watchdog timeout, see README). It also contradicted the
# plist, which set 26624 -- two different wrong values in one set of
# instructions. Both now come from the same script.
if (( RAM_GB <= 32 )); then
  WIRED_SUGGEST=$(( RAM_GB * 1024 - 6144 ))
else
  WIRED_SUGGEST=$(( RAM_GB * 1024 - 8192 ))
fi
# Below the macOS default (2/3 of RAM) the intervention would be a REGRESSION.
# Only affects very small machines (16 GB: 10240 < 10922), which per the warning
# below do not carry this model anyway. set-iogpu-wired-limit.sh refuses such
# values -- otherwise there would be a suggestion here that the script then
# rejects.
_WIRED_FLOOR=$(( RAM_GB * 1024 * 2 / 3 ))
(( WIRED_SUGGEST < _WIRED_FLOOR )) && WIRED_SUGGEST=$_WIRED_FLOOR
if   (( RAM_GB >= 44 )); then PROFILE_HINT="roomy"
elif (( RAM_GB >= 32 )); then PROFILE_HINT="balanced"
else                          PROFILE_HINT="lean"
fi
if (( RAM_GB < 32 )); then
  warn "Only ${RAM_GB} GB of RAM. The weights alone occupy 15.2 GiB -- below 32 GB"
  warn "no usable context is left. Choose a smaller model/quant."
elif (( RAM_GB == 32 )); then
  info "32 GB: tight but viable -- profile '$PROFILE_HINT'. See README.md."
else
  info "Profile '$PROFILE_HINT' fits this machine (PROFILE=auto picks it by itself)."
fi
# Kolibri's weights alone are 32.8 GiB; they need wired_limit 40960, i.e. a
# 48 GB machine. Below that the start script refuses, so do not download.
if (( WANT_KOLIBRI && RAM_GB < 44 )); then
  warn "Kolibri 1 needs 48 GB (32.8 GiB of weights, wired_limit 40960);"
  warn "this machine has ${RAM_GB} GB. Skipping it."
  WANT_KOLIBRI=0
  NEEDED_GB=$(( NEEDED_GB - 36 ))
fi
FREE_GB=$(( $(df -k "$HOME" | awk 'NR==2{print $4}') / 1048576 ))
info "Free disk space: ${FREE_GB} GB (needed: ~${NEEDED_GB} GB for the weights,"
info "plus up to 40 GB for the APC SSD cache -- the cap lives in the start script)"
(( SKIP_MODEL == 1 || FREE_GB > NEEDED_GB )) || die "Not enough disk space."

# ── 2. Xcode Command Line Tools ───────────────────────────────────────────────
echo
echo "[2/8] Xcode Command Line Tools"
if xcode-select -p &>/dev/null; then
  ok "present ($(xcode-select -p))"
else
  warn "missing. The Metal toolchain is required. Install with:"
  echo "      xcode-select --install"
  (( CHECK_ONLY == 1 )) || die "Install the CLT first, then run this script again."
fi

# ── 3. uv ─────────────────────────────────────────────────────────────────────
echo
echo "[3/8] uv (package/venv manager)"
if command -v uv &>/dev/null; then
  ok "uv $(uv --version | awk '{print $2}')"
elif (( CHECK_ONLY == 1 )); then
  warn "uv missing"
else
  info "installing uv into ~/.local/bin (official installer from astral.sh)"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
  command -v uv &>/dev/null || die "uv installation failed. Alternative: brew install uv"
  ok "uv $(uv --version | awk '{print $2}')"
  info "PATH entry for new shells:  export PATH=\"\$HOME/.local/bin:\$PATH\""
fi

# ── 4. venv ───────────────────────────────────────────────────────────────────
echo
echo "[4/8] Virtualenv (Python $PYTHON_VERSION)"
if (( CHECK_ONLY == 1 )); then
  [[ -x "$VENV_PY" ]] && ok "$($VENV_PY -V)" || warn "venv missing: $VENV_DIR"
else
  mkdir -p "$MLX_HOME" "$MLX_MODELS"
  if [[ -x "$VENV_PY" ]]; then
    ok "present: $($VENV_PY -V)"
  else
    uv venv --python "$PYTHON_VERSION" "$VENV_DIR"
    ok "created: $($VENV_PY -V)"
  fi
fi

# ── 5. Pakete ─────────────────────────────────────────────────────────────────
echo
echo "[5/8] mlx-vlm & dependencies"
if (( CHECK_ONLY == 1 )); then
  [[ -x "$VENV_PY" ]] && "$VENV_PY" - <<'PY' || warn "venv missing"
import importlib.metadata as m
import json


def origin(pkg):
    """Where did this come from -- PyPI or a git commit?

    A git install is invisible in the version string: main @ 548b09b
    reported "0.7.1", the SAME string as the PyPI 0.7.1 tag that loses exact
    APC after the first short prompt (#2259), and our 220faa9 reports
    "0.8.6" like the tag, which has no Apertus 1.5. Since 2026-12-21 mlx-vlm
    SHOULD show "<- git 220faa9"; a plain "0.8.6" is the tag, not the pin.
    """
    try:
        dist = m.distribution(pkg)
        raw = dist.read_text("direct_url.json")
        if not raw:
            return ""
        data = json.loads(raw)
        vcs = data.get("vcs_info") or {}
        rev = vcs.get("commit_id") or vcs.get("requested_revision") or ""
        if rev:
            return f"  <- git {rev[:7]}"
        return f"  <- {data.get('url', 'local')}"
    except Exception:
        return ""


for p in ("mlx", "mlx-lm", "mlx-vlm", "transformers", "numpy", "huggingface-hub", "pillow"):
    try:
        print(f"  · {p:18s} {m.version(p)}{origin(p)}")
    except Exception:
        print(f"  ⚠️  {p:18s} MISSING")
PY
else
  if (( PINNED == 1 )); then
    info "pinned state (--latest for the newest versions)"
    VIRTUAL_ENV="$VENV_DIR" uv pip install --python "$VENV_PY" "${PINS[@]}"
  else
    info "newest versions"
    VIRTUAL_ENV="$VENV_DIR" uv pip install --python "$VENV_PY" -U mlx mlx-lm mlx-vlm transformers pillow
    echo "  ⚠️  --latest resolves mlx-vlm freely. 0.7.1 is the one release that"
    echo "      cannot run here (exact APC dies after the first short prompt,"
    echo "      upstream #2259); 0.7.2 and later are fine. A new release can"
    echo "      still move the APC planner -- see the PINS block in this script."
  fi
  ok "mlx-vlm $("$VENV_PY" -c 'import importlib.metadata as m;print(m.version("mlx-vlm"))')"
fi

# ── 6. Metal-Check ────────────────────────────────────────────────────────────
echo
echo "[6/8] Metal / MLX self-test"
if [[ -x "$VENV_PY" ]]; then
  "$VENV_PY" - <<'PY'
import mlx.core as mx

GiB = 1 << 30
a = mx.ones((512, 512), dtype=mx.float16)
mx.eval(a @ a)                       # forces a real Metal kernel execution
info = mx.device_info()
ws = info["max_recommended_working_set_size"] / GiB
ram = info["memory_size"] / GiB
print(f"  ✓ {info['device_name']} ({info['architecture']}), matmul on {mx.default_device()} ok")
print(f"  · RAM {ram:.0f} GiB, Metal working set {ws:.1f} GiB")
# 15.2 GiB of weights + 1.5 GiB reserve; below that practically nothing is left for KV.
if ws < 18:
    print("  ⚠️  Working set < 18 GiB -- model + reserve do not fit. Raise wired_limit!")
elif ws < 24 and ram >= 30:
    print("  ⚠️  Working set is the macOS default (2/3 of RAM). With")
    print("      sudo sysctl -w iogpu.wired_limit_mb=26624")
    print("      the context budget doubles. Details: README.md")
PY
else
  warn "skipped (no venv)"
fi

# ── 7. Patches ────────────────────────────────────────────────────────────────
echo
echo "[7/8] Patches (site-packages)"
if [[ -x "$BUNDLE_DIR/patches/apply-patches.sh" && -x "$VENV_PY" ]]; then
  if (( CHECK_ONLY == 1 )); then
    MLX_VENV_PY="$VENV_PY" "$BUNDLE_DIR/patches/apply-patches.sh" --check
  else
    MLX_VENV_PY="$VENV_PY" "$BUNDLE_DIR/patches/apply-patches.sh"
  fi
else
  warn "patches/apply-patches.sh not executable or venv missing"
fi

# ── 8. Modelle ────────────────────────────────────────────────────────────────
echo
echo "[8/8] Model weights"
have_model() { [[ -f "$1/config.json" ]] }
if (( SKIP_MODEL == 1 )); then
  info "skipped (--skip-model)"
elif (( CHECK_ONLY == 1 )); then
  if (( WANT_QWEN )); then
    have_model "$MODEL_DIR" && ok "model: $(du -shL "$MODEL_DIR" | cut -f1)" || warn "model missing: $MODEL_DIR"
    have_model "$DRAFT_DIR" && ok "drafter: $(du -shL "$DRAFT_DIR" | cut -f1)" || warn "drafter missing: $DRAFT_DIR"
  fi
  if (( WANT_KOLIBRI )); then
    have_model "$KOLIBRI_DIR" && ok "Kolibri 1: $(du -shL "$KOLIBRI_DIR" | cut -f1)" || warn "Kolibri 1 missing: $KOLIBRI_DIR"
  fi
else
  if (( WANT_QWEN )); then
    if have_model "$MODEL_DIR"; then
      ok "model present ($(du -shL "$MODEL_DIR" | cut -f1))"
    else
      info "downloading $MODEL_REPO (~15 GiB, resumable, Ctrl-C safe at any time)"
      "$BUNDLE_DIR/download-mlx-model.sh" "$MODEL_REPO" "$MODEL_DIR"
    fi
    if have_model "$DRAFT_DIR"; then
      ok "MTP drafter present ($(du -shL "$DRAFT_DIR" | cut -f1))"
    else
      info "downloading $DRAFT_REPO (~0.25 GiB) -- worth +58..132% decode"
      "$BUNDLE_DIR/download-mlx-model.sh" "$DRAFT_REPO" "$DRAFT_DIR"
    fi
    # Alias symlink: with mlx-vlm the request model name IS the load path.
    ln -sfn "$MODEL_DIR" "$MLX_MODELS/$MODEL_ALIAS"
    ok "alias symlink: $MLX_MODELS/$MODEL_ALIAS -> $MODEL_DIR"
  fi
  if (( WANT_KOLIBRI )); then
    if have_model "$KOLIBRI_DIR"; then
      ok "Kolibri 1 present ($(du -shL "$KOLIBRI_DIR" | cut -f1))"
    else
      info "downloading $KOLIBRI_REPO (~33 GiB, resumable, Ctrl-C safe at any time)"
      "$BUNDLE_DIR/download-mlx-model.sh" "$KOLIBRI_REPO" "$KOLIBRI_DIR"
    fi
    ln -sfn "$KOLIBRI_DIR" "$MLX_MODELS/$KOLIBRI_ALIAS"
    ok "alias symlink: $MLX_MODELS/$KOLIBRI_ALIAS -> $KOLIBRI_DIR"
  fi
fi

# ── Directories ───────────────────────────────────────────────────────────────
if (( CHECK_ONLY == 0 )); then
  if (( WANT_QWEN )); then
    mkdir -p "${STATE_DIR:-$HOME/.mlx-qwen38}/logs" "${STATE_DIR:-$HOME/.mlx-qwen38}/apc"
  fi
  if (( WANT_KOLIBRI )); then
    mkdir -p "$HOME/.mlx-kolibri/logs" "$HOME/.mlx-kolibri/apc"
  fi
fi

echo
echo "──────────────────────────────────────────────────────────────"
echo "  Done. Next steps:"
echo
echo "  1) Raise the wired limit (MOST IMPORTANT step, needs sudo):"
echo "       sudo $BUNDLE_DIR/set-iogpu-wired-limit.sh          # ${RAM_GB} GB -> $WIRED_SUGGEST"
echo "     Persistent (survives reboots -- sysctl itself does NOT):"
echo "       sudo $BUNDLE_DIR/install-wired-limit-daemon.sh"
echo "     The daemon computes the value from hw.memsize at every boot -- no"
echo "     RAM-specific value is hardcoded anywhere. One call instead of four"
echo "     sudo lines: those broke when pasted and half-completed."
echo
echo "  2) Start a server (one at a time -- both do not fit into memory):"
if (( WANT_QWEN )); then
  echo "       $BUNDLE_DIR/start-mlx_qwen3.8.sh   # prints the context budget"
fi
if (( WANT_KOLIBRI )); then
  echo "       $BUNDLE_DIR/start-mlx_kolibri.sh   # or chat-kolibri.sh, no server"
fi
echo
echo "  3) Configure the client to the budget (context_length,"
echo "     max_tokens=16384) -- values and rationale in README.md."
echo "──────────────────────────────────────────────────────────────"
