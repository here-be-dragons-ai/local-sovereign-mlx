#!/usr/bin/env zsh
# ─────────────────────────────────────────────────────────────────────────────
# mlx-vlm server start script  -  Muse Glimmer 1.5 30B (dense, text + image +
# video, MLX 4bit) with its DFlash 2 drafter
# TARGET HARDWARE:  Apple Silicon, 48 GB (32 GB should fit, not tested)
#
# Purpose: local agent model. Same port as the Qwen3.8 / Qwen4 / Kolibri
# servers; run only one of them at a time.
#
# ── MODEL CODE ──────────────────────────────────────────────────────────────
#   muse_glimmer ships with mlx-vlm; 0.8.6 added what 1.5 needs (#3022: ij
#   position encoding, video, the DFlash 2 assistant; #3026: no double start
#   token). No remote code.
#   Local patch 0042 is REQUIRED with the drafter: without it a follow-up turn
#   of a prompt over 2047 tokens can die with HTTP 500 "[full] Negative
#   dimensions not allowed" (2026-12-27, mlx-vlm 220faa9). Run
#   ./patches/apply-patches.sh after every reinstall of mlx-vlm.
#   Local patch 0043 is needed for tool calls through the Wingman gateway
#   (image of June 2026): without it the gateway passes on empty arguments.
#   Local patch 0044 is optional: it shortens the verification of drafted
#   blocks beyond 2048 tokens of context.
#   Local patch 0045 is needed for JSON output (response_format, text.format)
#   with the drafter: without it the server rejects those requests. They
#   decode without the drafter and still reason first.
#
# ── CHECKPOINT ──────────────────────────────────────────────────────────────
#   Meta trained the model for 4-bit use (quantization-aware distillation) and
#   publishes those weights as Muse-Glimmer-1.5-30B-INT4, in a packed format
#   mlx-vlm cannot load. The build used here is a repack of exactly these
#   weights: per its model card the 4-bit codes are unchanged, only the scale
#   per 256 weights is repeated for groups of 64. Converting the BF16 release
#   to 4-bit instead would discard that training.
#   DOWNLOAD (17.4 GB + 1.9 GB):
#     ./download-mlx-model.sh seudonym/Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit \
#         ~/src/mlx/models/Muse-Glimmer-1.5-30B-MLX-4bit
#     ./download-mlx-model.sh seudonym/Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit \
#         ~/src/mlx/models/Muse-Glimmer-1.5-30B-DFlash2-4bit
#     then `shasum -a 256 -c SHA256SUMS` in both directories.
#   Licence: Apache-2.0 plus Meta's USAGE_POLICY.md.
#
# ── MEMORY (computed from config.json) ──────────────────────────────────────
#   weights     16.2 GiB model + 1.7 GiB drafter
#   KV cache    only 13 of 52 layers keep the full context: 13 KiB/token in
#               16 bit, i.e. 0.8 GiB at 64k and 1.6 GiB at 128k. The other 39
#               layers see a 2048-token window, ~80 MiB per sequence in total.
#
# ── REASONING ───────────────────────────────────────────────────────────────
#   The template knows reasoning_effort low | medium | high | xhigh and
#   defaults to xhigh. There is no "off", and any other value makes the
#   template raise (HTTP 500, also for "none" and "minimal"). Clients have to
#   map their levels onto these four.
#
# ── SAMPLING (model card) ───────────────────────────────────────────────────
#   temperature 1.0, top_p 0.95, top_k 64. The server takes these from
#   generation_config.json when a request sets none.
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

# ── Paths (all overridable via env) ──────────────────────────────────────────
VENV_PY="${MLX_VENV_PY:-$HOME/src/mlx/.venv/bin/python}"
MODELS_ROOT="${MLX_MODELS:-$HOME/src/mlx/models}"
MODEL_DIR="${MODEL_DIR:-$MODELS_ROOT/Muse-Glimmer-1.5-30B-MLX-4bit}"
# mlx-vlm has no --alias: the request's model string is the load path. Symlink
# with the alias name + relative preload, same as start-mlx_qwen3.8.sh.
MODEL_ALIAS="${MODEL_ALIAS:-Muse-Glimmer-1.5-30B-local}"
STATE_DIR="${STATE_DIR:-$HOME/.mlx-glimmer}"
LOG_FILE="${LOG_FILE:-$STATE_DIR/logs/server.log}"

# Not $HOST: zsh sets it to the host name.
BIND_HOST="${BIND_HOST:-127.0.0.1}"
PORT="${PORT:-8888}"

# ── Server parameters ────────────────────────────────────────────────────────
PREFILL_STEP="${PREFILL_STEP:-2048}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
VISION_CACHE="${VISION_CACHE:-2}"
LOG_PROGRESS="${LOG_PROGRESS:-10}"
KV_BITS="${KV_BITS:-}"            # empty = 16 bit; the cache is small anyway
# Speculative decoding with Meta's DFlash 2 drafter. ENABLE_SPEC_DECODE=0 turns
# it off.
# DRAFT_BLOCK_SIZE counts the last accepted token plus the drafted ones.
# mlx-vlm treats it as a ceiling only: its adaptive rule falls back to 3
# whenever fewer than 2 drafted tokens per round are accepted. For this model
# extra rows are cheap, so DRAFT_BLOCK_FIXED=1 switches the rule off. A fixed 6
# was 10-36 % faster than the adaptive default in all eight cases (2026-12-29,
# one run each, 1k to 40k context); 8 was faster still up to 12k but slower at
# 40k. Do not go above 8: the verifier then needs a second full pass.
# Rollback: DRAFT_BLOCK_FIXED=0 DRAFT_BLOCK_SIZE=
ENABLE_SPEC_DECODE="${ENABLE_SPEC_DECODE:-1}"
DRAFT_MODEL="${DRAFT_MODEL:-$MODELS_ROOT/Muse-Glimmer-1.5-30B-DFlash2-4bit}"
DRAFT_BLOCK_SIZE="${DRAFT_BLOCK_SIZE-6}"
DRAFT_BLOCK_FIXED="${DRAFT_BLOCK_FIXED:-1}"
# At temperature > 0 mlx-vlm draws the draft at random, independently of the
# target's draw. 1 = propose the most likely candidate instead. The target
# still samples every emitted token, so the distribution does not change.
# 4-9 % fewer rounds at temperature 1.0 (four prompts). Rollback: 0
DRAFT_ARGMAX="${DRAFT_ARGMAX:-1}"
# Prefill with activations quantized to 8 bit (mlx's opt-in
# MLX_ENABLE_INT8_QMM; decoding is unaffected). Upstream reports 1.21x for the
# matmul on an M5 Pro, but leaves it off by default because of the added error,
# which "can be as large as the error of 8-bit weights". Neither speed nor
# quality has been measured here. Rollback: INT8_PREFILL=0
INT8_PREFILL="${INT8_PREFILL:-1}"
[[ "$ENABLE_SPEC_DECODE" == "0" ]] && DRAFT_MODEL=""
_MEM_PROBE_INTERVAL="${MEM_PROBE_INTERVAL:-5}"
# Cap mlx's cache of freed buffers, which is wired memory (see Qwen3.8 script).
MLX_CACHE_LIMIT_GB="${MLX_CACHE_LIMIT_GB-2}"

# APC (prefix cache): follow-up turns reuse the history they share.
ENABLE_APC="${ENABLE_APC:-1}"
APC_ENTRIES="${APC_ENTRIES:-4}"
# The int8 prefill computes slightly different KV contents, so each mode has its
# own directory.
if [[ "$INT8_PREFILL" == "1" ]]; then
  APC_DISK="${APC_DISK:-$STATE_DIR/apc-int8}"
else
  APC_DISK="${APC_DISK:-$STATE_DIR/apc}"
fi
APC_DISK_MAX_GB="${APC_DISK_MAX_GB:-10}"
APC_MIN_FREE_RAM_GB="${APC_MIN_FREE_RAM_GB:-3.0}"
# Local patch 0016: budget APC admission against the Metal working set, not
# free+inactive. Rollback: APC_SYSTEM_RAM=1
APC_SYSTEM_RAM="${APC_SYSTEM_RAM:-0}"

# Warmup: one throwaway prompt of > PREFILL_STEP tokens right after start.
WARMUP="${WARMUP:-1}"
WARMUP_TOKENS="${WARMUP_TOKENS:-4500}"

# ── Checks ───────────────────────────────────────────────────────────────────
[[ -x "$VENV_PY" ]] || {
  echo "ERROR: no venv python at $VENV_PY -- run ./install-prereqs.sh" >&2
  exit 1
}
[[ -f "$MODEL_DIR/config.json" ]] || {
  echo "ERROR: no checkpoint at $MODEL_DIR" >&2
  echo "       download it first, see DOWNLOAD in the header of this script" >&2
  exit 1
}
if [[ -n "$DRAFT_MODEL" && ! -f "$DRAFT_MODEL/config.json" ]]; then
  echo "ERROR: no drafter at $DRAFT_MODEL" >&2
  echo "       download it (see DOWNLOAD in the header) or ENABLE_SPEC_DECODE=0" >&2
  exit 1
fi
# The 1.0 model code loads a 1.5 checkpoint too but misplaces image positions,
# so check for the 1.5 field, not just for the module.
if ! "$VENV_PY" -c "from mlx_vlm.models.muse_glimmer.config import VisionConfig as V; V().use_ij_pos_encoding" &>/dev/null; then
  echo "ERROR: mlx-vlm lacks Muse Glimmer 1.5 (needs 0.8.6) -- run ./install-prereqs.sh" >&2
  exit 1
fi
# Behaviour check for patch 0042, so an upstream fix passes as well.
if [[ -n "$DRAFT_MODEL" ]] && ! "$VENV_PY" -c "
import mlx.core as mx
from mlx_vlm.models.cache import RotatingKVCache
c = RotatingKVCache(8); c.offset = 100
k = mx.zeros((1, 1, 1, 1)); c.update_and_fetch(k, k)" &>/dev/null; then
  echo "ERROR: patch 0042 is missing; long follow-up turns would fail with HTTP 500." >&2
  echo "       run ./patches/apply-patches.sh, or start with ENABLE_SPEC_DECODE=0" >&2
  exit 1
fi
if [[ -f "$MODEL_DIR/model.safetensors.index.json" ]]; then
  MISSING=$(python3 -c "
import json,os
d=json.load(open('$MODEL_DIR/model.safetensors.index.json'))
print(' '.join(f for f in sorted(set(d['weight_map'].values())) if not os.path.exists(os.path.join('$MODEL_DIR',f))))")
  [[ -z "$MISSING" ]] || {
    echo "ERROR: model incomplete -- missing shards: $MISSING" >&2
    echo "       run the download again, it resumes (DOWNLOAD in the header)" >&2
    exit 1
  }
fi

_WIRED_MB=$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo 0)
if (( _WIRED_MB > 40960 )); then
  echo "WARNING: iogpu.wired_limit_mb = ${_WIRED_MB}; 45056 panicked this machine before." >&2
fi

if lsof -iTCP:$PORT -sTCP:LISTEN -n &>/dev/null; then
  echo "ERROR: port $PORT is in use." >&2
  exit 1
fi
# Only a second GENERATION server is a conflict. Embed/rerank servers start
# with --embedding-model / --reranker-model and no " --model ".
if [[ "${ALLOW_COEXIST:-0}" != "1" ]] && pgrep -f -- "mlx_vlm.* --model " >/dev/null; then
  echo "ERROR: another mlx-vlm generation server is running (Qwen3.8/Qwen4/Kolibri/Apertus/Hy-MT3)." >&2
  echo "       Together they do not fit. Stop it, or ALLOW_COEXIST=1." >&2
  exit 1
fi

mkdir -p "${LOG_FILE:h}"
ln -sfn "$MODEL_DIR" "$MODELS_ROOT/$MODEL_ALIAS"

MLX_VER=$("$VENV_PY" -c "import importlib.metadata as m;print(m.version('mlx'))" 2>/dev/null || echo "?")
VLM_VER=$("$VENV_PY" -c "import importlib.metadata as m;print(m.version('mlx-vlm'))" 2>/dev/null || echo "?")

echo "Muse Glimmer 1.5 30B ($MODEL_ALIAS) · mlx-vlm $VLM_VER · mlx $MLX_VER"
echo "  model   : $MODEL_ALIAS -> $MODEL_DIR"
echo "  server  : http://$BIND_HOST:$PORT/v1   (log: $LOG_FILE)"
echo "  wired   : ${_WIRED_MB} MB · prefill step $PREFILL_STEP · seqs $MAX_NUM_SEQS · KV ${KV_BITS:-16 bit}"
echo "  thinking: always on; effort per request low|medium|high|xhigh, default xhigh"
echo "  MLX cache: ${MLX_CACHE_LIMIT_GB:-mlx default} GiB · APC system-RAM probe $([[ "$APC_SYSTEM_RAM" == "0" ]] && echo off || echo on)"
echo "  APC     : $([[ "$ENABLE_APC" == "1" ]] && echo "on, $APC_ENTRIES entries, disk $APC_DISK (${APC_DISK_MAX_GB} GB)" || echo off)"
echo "  drafter : ${DRAFT_MODEL:-none}${DRAFT_MODEL:+ (dflash, block ${DRAFT_BLOCK_SIZE:-default}, fixed $DRAFT_BLOCK_FIXED, argmax $DRAFT_ARGMAX)}"
echo "  prefill : int8 activations $([[ "$INT8_PREFILL" == "1" ]] && echo on || echo off)"
echo "  warmup  : $([[ "$WARMUP" == "1" ]] && echo "on, ~$WARMUP_TOKENS tokens after start" || echo off)"

args=(
  --host                  "$BIND_HOST"
  --port                  "$PORT"
  --model                 "$MODEL_ALIAS"
  --prefill-step-size     "$PREFILL_STEP"
  --max-num-seqs          "$MAX_NUM_SEQS"
  --vision-cache-size     "$VISION_CACHE"
  --log-progress-interval "$LOG_PROGRESS"
)
[[ -n "$KV_BITS" ]] && args+=( --kv-bits "$KV_BITS" )
if [[ -n "$DRAFT_MODEL" ]]; then
  args+=( --draft-model "$DRAFT_MODEL" --draft-kind dflash )
  [[ -n "$DRAFT_BLOCK_SIZE" ]] && args+=( --draft-block-size "$DRAFT_BLOCK_SIZE" )
fi

if [[ "$ENABLE_APC" == "1" ]]; then
  export APC_ENABLED=1
  export APC_EXACT_CACHE_ENTRIES="$APC_ENTRIES"
  if [[ -n "$APC_DISK" ]]; then
    mkdir -p "$APC_DISK"
    export APC_DISK_PATH="$APC_DISK"
    export APC_DISK_MAX_GB="$APC_DISK_MAX_GB"
    export APC_DISK_MIN_FREE_RAM_GB="$APC_MIN_FREE_RAM_GB"
  fi
fi
# Exported in both directions: an inherited QWEN38_APC_SYSTEM_RAM=0 must not
# survive APC_SYSTEM_RAM=1.
[[ "$APC_SYSTEM_RAM" == "0" ]] && export QWEN38_APC_SYSTEM_RAM=0 || export QWEN38_APC_SYSTEM_RAM=1

# Background warmup: waits for the server, sends one long prompt, logs the
# result. Detached (&!) so it survives the exec below.
if [[ "$WARMUP" == "1" ]]; then
  _WARM_HOST="$BIND_HOST"
  [[ "$_WARM_HOST" == "0.0.0.0" ]] && _WARM_HOST=127.0.0.1
  "$VENV_PY" - "http://$_WARM_HOST:$PORT/v1" "$MODEL_ALIAS" "$WARMUP_TOKENS" \
      >> "$LOG_FILE" 2>&1 <<'PY' &!
import json, sys, time, urllib.request

base, model, tokens = sys.argv[1], sys.argv[2], int(sys.argv[3])
# Wait for the MODEL, not for the port: the server answers /v1/models while it
# still loads, and a chat request in that window gets HTTP 503.
health = base.rsplit("/v1", 1)[0] + "/health"
deadline = time.time() + 900
while time.time() < deadline:
    try:
        if json.load(urllib.request.urlopen(health, timeout=5)).get("model_ready"):
            break
    except Exception:
        pass
    time.sleep(2)
else:
    print("warmup: server not ready after 900 s, skipped", flush=True)
    sys.exit(0)

# ~1.3 tokens per word for German prose; unique per start so APC never hits it.
words = ("Die Ordination meldet der Kammer jede Änderung der Vertragsdaten "
         "schriftlich und fristgerecht innerhalb von vier Wochen").split()
n = int(tokens / 1.3)
text = f"{time.time()} " + " ".join(words[i % len(words)] for i in range(n))
body = {"model": model, "max_tokens": 1, "temperature": 0,
        "messages": [{"role": "user", "content": text}]}
req = urllib.request.Request(f"{base}/chat/completions", json.dumps(body).encode(),
                             {"content-type": "application/json"})
started = time.time()
try:
    usage = json.load(urllib.request.urlopen(req, timeout=600)).get("usage", {})
    print(f"warmup: {usage.get('prompt_tokens')} prompt tokens in "
          f"{time.time() - started:.1f} s", flush=True)
except Exception as exc:
    print(f"warmup: failed: {exc}", flush=True)
PY
fi

# CWD = models root so the relative alias name resolves.
cd "$MODELS_ROOT"

# Memory sampler, same as in start-mlx_qwen3.8.sh: Metal buffers do not show
# in RSS, so sample mlx's own counters from a thread.
_BOOT=$(cat <<'PY'
import os, sys, threading, time, logging, runpy
import mlx.core as mx

_GIB = 1024 ** 3


def _working_set():
    try:
        info = mx.device_info()
    except AttributeError:
        info = mx.metal.device_info()
    return float(info.get("max_recommended_working_set_size") or 0)


def _sample(interval, ws):
    log = logging.getLogger("memprobe")
    time.sleep(interval)
    while True:
        try:
            active, cache = mx.get_active_memory(), mx.get_cache_memory()
            total = active + cache
            pct = (total / ws * 100.0) if ws else 0.0
            msg = ("mem active=%.2f cache=%.2f sum=%.2f GiB "
                   "(%.0f%% of %.2f GiB working set) peak=%.2f GiB")
            argv = (active / _GIB, cache / _GIB, total / _GIB,
                    pct, ws / _GIB, mx.get_peak_memory() / _GIB)
            log.warning(msg, *argv) if pct >= 85.0 else log.info(msg, *argv)
        except Exception:
            pass
        time.sleep(interval)


_iv = float(os.environ.get("MEM_PROBE_INTERVAL", "5") or 0)
_cl = os.environ.get("MLX_CACHE_LIMIT_GB", "")
if _cl != "":
    _prev = mx.set_cache_limit(int(float(_cl) * _GIB))
    print("mlx cache limit: %.2f GiB (was %.2f GiB)" % (float(_cl), _prev / _GIB),
          flush=True)

if _iv > 0:
    threading.Thread(target=_sample, args=(_iv, _working_set()), daemon=True).start()

if os.environ.get("GLIMMER_DRAFT_BLOCK_FIXED") == "1":
    from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel
    DFlash2DraftModel.prefer_requested_block_size = True

if os.environ.get("GLIMMER_DRAFT_ARGMAX") == "1":
    # Without this method the candidate selector falls back to argmax.
    from mlx_vlm.server import generation as _generation
    if hasattr(_generation._PositionedTargetSampler, "sample_proposal"):
        del _generation._PositionedTargetSampler.sample_proposal
    else:
        print("WARNING: sample_proposal is gone, DRAFT_ARGMAX has no effect", flush=True)

sys.argv[0] = "mlx_vlm.server"
runpy.run_module("mlx_vlm.server", run_name="__main__")
PY
)

export MEM_PROBE_INTERVAL="$_MEM_PROBE_INTERVAL"
export MLX_CACHE_LIMIT_GB
# Exported in both directions, so an inherited value cannot win.
export GLIMMER_DRAFT_BLOCK_FIXED="$DRAFT_BLOCK_FIXED"
export GLIMMER_DRAFT_ARGMAX="$DRAFT_ARGMAX"
export MLX_ENABLE_INT8_QMM="$INT8_PREFILL"
exec "$VENV_PY" -c "$_BOOT" "${args[@]}" > >(tee -a "$LOG_FILE") 2>&1
