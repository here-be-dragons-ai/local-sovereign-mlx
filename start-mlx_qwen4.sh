#!/usr/bin/env zsh
# ─────────────────────────────────────────────────────────────────────────────
# mlx-vlm server start script  -  Qwen4-35B-A3B (MoE, text + image, MLX 4bit)
# TARGET HARDWARE:  Apple Silicon, 48 GB
#
# Purpose: local agent model for pi (~/.pi/qwen4, alias pi-qwen4). Uses the
# same port as the Qwen3.8 / Kolibri / Apertus servers; only one of them fits.
#
# ── MODEL CODE ──────────────────────────────────────────────────────────────
#   qwen4_moe ships with mlx-vlm since 0.8.3 (upstream #2897 Qwen4 / Qwen4-MoE,
#   #2901 checkpoint loading, n-gram rows read from mmap). From 2026-12-04 to
#   2026-12-06 patch 0051 backported both onto 0.8.1. Local patches 0052
#   (control strings stay text) and 0053 (QSA decode without a KV copy) still
#   apply: ./patches/apply-patches.sh after every reinstall of mlx-vlm.
#
# ── CHECKPOINT (built locally on 2026-12-04, see BUILD below) ───────────────
#   56.0 B parameters, not 35 B: 20.5 B of them are the PLE n-gram embedding
#   table (one row lookup per token and head, no matmul). The rest is a
#   Qwen3.5-style hybrid (30 GatedDeltaNet + 10 full-attention layers, 256
#   experts, 8 active) plus hyper-connections and a 27-layer vision tower.
#   Qwen4-35B-A3B-MLX-4bit-full   31 GB  everything quantized: affine 4 bit
#                                        g64, router gates 8 bit, PLE 4 bit g32
#   Qwen4-35B-A3B-MLX-4bit        view   hard links to -full WITHOUT the PLE
#                                        tensors + ple-store.json; mlx-vlm reads
#                                        PLE rows from the -full shards via mmap
#   The view is what this script loads. Do not delete -full: ple-store.json
#   points into it.
#   BUILD (needs the bf16 release in ~/src/mlx/models/Qwen4-35B-A3B):
#     1. a hard-linked "-compat" view of the release whose tokenizer comes from
#        tokenizer-compat/ (a plain HF tokenizer + Jinja template). The main
#        tokenizer is remote code (tokenization_qwen4.py, needs tiktoken and
#        xgrammar); we never run it. auto_map entries removed, no .py files.
#     2. convert with the model's quant predicate, PLE forced to affine g32:
#        the external store only supports affine g32 / nvfp4 g16, and the PLE
#        rows divide by 64, so the predicate's own g32 fallback never fires.
#     3. ple_storage.prepare_external_ple_model(-full, view).
#   Conversion took 42 s, peak footprint 34 GB.
#
# ── MEMORY ──────────────────────────────────────────────────────────────────
#   weights        19.2 GiB active after load (measured 2026-12-04); the PLE
#                  table (11.9 GiB) stays in the page cache, not in Metal
#   KV cache       ~20 KiB/token in f16 (10 full-attn layers x 2 KV heads x
#                  256 x 2 x 2 B), plus a small indexer cache; 64k = ~1.3 GiB
#   GDN state      ~60 MiB per sequence
#
# ── REASONING ───────────────────────────────────────────────────────────────
#   The template defaults to thinking ON at effort "high" when the request
#   sets nothing. It accepts reasoning_effort xhigh | high | low | off ONLY --
#   "medium" or "minimal" make it raise (HTTP 500). Clients have to map their
#   levels onto these four (see ~/.pi/qwen4/models.json).
#   preserve_thinking defaults to true: earlier turns keep their reasoning, so
#   the prompt prefix stays stable and APC hits on follow-up turns.
#
# ── SAMPLING (model card) ───────────────────────────────────────────────────
#   thinking      temperature 1.0, top_p 0.95, top_k 20, presence_penalty 0
#   non-thinking  temperature 0.7, top_p 0.80, top_k 20, presence_penalty 1.5
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

# ── Paths (all overridable via env) ──────────────────────────────────────────
VENV_PY="${MLX_VENV_PY:-$HOME/src/mlx/.venv/bin/python}"
MODELS_ROOT="${MLX_MODELS:-$HOME/src/mlx/models}"
MODEL_DIR="${MODEL_DIR:-$MODELS_ROOT/Qwen4-35B-A3B-MLX-4bit}"
# mlx-vlm has no --alias: the request's model string is the load path. Symlink
# with the alias name + relative preload, same as start-mlx_qwen3.8.sh.
MODEL_ALIAS="${MODEL_ALIAS:-Qwen4-35B-A3B-local}"
STATE_DIR="${STATE_DIR:-$HOME/.mlx-qwen4}"
LOG_FILE="${LOG_FILE:-$STATE_DIR/logs/server.log}"

# Not $HOST: zsh sets it to the host name.
BIND_HOST="${BIND_HOST:-127.0.0.1}"
PORT="${PORT:-8888}"

# ── Server parameters ────────────────────────────────────────────────────────
PREFILL_STEP="${PREFILL_STEP:-2048}"
# One pi session at a time, as with the Qwen3.8 server.
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
VISION_CACHE="${VISION_CACHE:-2}"
LOG_PROGRESS="${LOG_PROGRESS:-10}"
KV_BITS="${KV_BITS:-}"            # empty = f16
# Empty = no cap. An agent at effort "low" thinks briefly on its own; a cap
# would cut reasoning off mid-plan. Set e.g. THINKING_BUDGET=4096 to cap it.
THINKING_BUDGET="${THINKING_BUDGET:-}"
# MTP drafter (experimental, off by default). The release's MTP head, split
# off with `python -m mlx_vlm.split_mtp` (mlx-vlm >= 0.8.5, #2911); see
# docs/qwen4-mtp-2026-12-17.md. DRAFT_MODEL=$MODELS_ROOT/Qwen4-35B-A3B-MTP-4bit
# turns it on; DRAFT_BLOCK_SIZE empty = the drafter's own default.
DRAFT_MODEL="${DRAFT_MODEL:-}"
DRAFT_BLOCK_SIZE="${DRAFT_BLOCK_SIZE:-}"
_MEM_PROBE_INTERVAL="${MEM_PROBE_INTERVAL:-5}"
# mlx keeps freed buffers in its cache and that cache is wired; on the Qwen3.8
# server 8.4 GiB of a 64k peak were such buffers (2026-11-21). Same cap here.
MLX_CACHE_LIMIT_GB="${MLX_CACHE_LIMIT_GB-2}"

# APC. pi resends the whole history every turn; follow-up turns share it.
# 64k context = ~1.3 GiB per snapshot, so four entries are cheap here.
ENABLE_APC="${ENABLE_APC:-1}"
APC_ENTRIES="${APC_ENTRIES:-4}"
APC_DISK="${APC_DISK:-$STATE_DIR/apc}"
APC_DISK_MAX_GB="${APC_DISK_MAX_GB:-10}"
APC_MIN_FREE_RAM_GB="${APC_MIN_FREE_RAM_GB:-3.0}"
# Local patch 0016: budget APC admission against the Metal working set, not
# free+inactive. Without it a follow-up turn of a long pi session gets HTTP 500
# "cannot fit ... even alone" although Metal has room (Qwen3.8, 2026-11-21).
# Rollback: APC_SYSTEM_RAM=1
APC_SYSTEM_RAM="${APC_SYSTEM_RAM:-0}"

# Warmup: one throwaway prompt of > PREFILL_STEP tokens right after start; the
# first large prefill after load is otherwise several times slower (measured
# on Qwen3.6, 2026-10-28).
WARMUP="${WARMUP:-1}"
WARMUP_TOKENS="${WARMUP_TOKENS:-4500}"

# ── Checks ───────────────────────────────────────────────────────────────────
[[ -x "$VENV_PY" ]] || {
  echo "ERROR: no venv python at $VENV_PY -- run ./install-prereqs.sh" >&2
  exit 1
}
[[ -f "$MODEL_DIR/config.json" ]] || {
  echo "ERROR: no checkpoint at $MODEL_DIR" >&2
  echo "       build it first, see BUILD in the header of this script" >&2
  exit 1
}
[[ -f "$MODEL_DIR/ple-store.json" ]] || {
  echo "ERROR: $MODEL_DIR has no ple-store.json -- not the external-PLE view." >&2
  echo "       Loading the -full build instead would keep 11.9 GiB of PLE resident." >&2
  exit 1
}
if ! "$VENV_PY" -c "import mlx_vlm.models.qwen4_moe" &>/dev/null; then
  echo "ERROR: mlx-vlm has no qwen4_moe (needs 0.8.3) -- run ./install-prereqs.sh" >&2
  exit 1
fi
if [[ -f "$MODEL_DIR/model.safetensors.index.json" ]]; then
  MISSING=$(python3 -c "
import json,os
d=json.load(open('$MODEL_DIR/model.safetensors.index.json'))
print(' '.join(f for f in sorted(set(d['weight_map'].values())) if not os.path.exists(os.path.join('$MODEL_DIR',f))))")
  [[ -z "$MISSING" ]] || {
    echo "ERROR: model incomplete -- missing shards: $MISSING" >&2
    echo "       the view links into ${MODEL_DIR}-full; rebuild it (BUILD in the header)" >&2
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
  echo "ERROR: another mlx-vlm generation server is running (Qwen3.8/Qwen3.6/Kolibri/Apertus/Hy-MT3)." >&2
  echo "       Together they do not fit. Stop it, or ALLOW_COEXIST=1." >&2
  exit 1
fi

mkdir -p "${LOG_FILE:h}"
ln -sfn "$MODEL_DIR" "$MODELS_ROOT/$MODEL_ALIAS"

MLX_VER=$("$VENV_PY" -c "import importlib.metadata as m;print(m.version('mlx'))" 2>/dev/null || echo "?")
VLM_VER=$("$VENV_PY" -c "import importlib.metadata as m;print(m.version('mlx-vlm'))" 2>/dev/null || echo "?")

echo "Qwen4-35B-A3B ($MODEL_ALIAS) · mlx-vlm $VLM_VER · mlx $MLX_VER"
echo "  model   : $MODEL_ALIAS -> $MODEL_DIR"
echo "  server  : http://$BIND_HOST:$PORT/v1   (log: $LOG_FILE)"
echo "  wired   : ${_WIRED_MB} MB · prefill step $PREFILL_STEP · seqs $MAX_NUM_SEQS · KV ${KV_BITS:-f16}"
echo "  thinking: template default (on, effort high); budget ${THINKING_BUDGET:-none}"
echo "  MLX cache: ${MLX_CACHE_LIMIT_GB:-mlx default} GiB · APC system-RAM probe $([[ "$APC_SYSTEM_RAM" == "0" ]] && echo off || echo on)"
echo "  APC     : $([[ "$ENABLE_APC" == "1" ]] && echo "on, $APC_ENTRIES entries, disk $APC_DISK (${APC_DISK_MAX_GB} GB)" || echo off)"
echo "  drafter : ${DRAFT_MODEL:-none}${DRAFT_MODEL:+ (mtp, block ${DRAFT_BLOCK_SIZE:-default})}"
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
[[ -n "$THINKING_BUDGET" ]] && args+=( --thinking-budget "$THINKING_BUDGET" )
[[ -n "$KV_BITS" ]] && args+=( --kv-bits "$KV_BITS" )
if [[ -n "$DRAFT_MODEL" ]]; then
  [[ -f "$DRAFT_MODEL/config.json" ]] || { echo "ERROR: no drafter at $DRAFT_MODEL" >&2; exit 1; }
  args+=( --draft-model "$DRAFT_MODEL" --draft-kind mtp )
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
# still loads, and a chat request in that window gets HTTP 503 (three of four
# starts on 2026-12-04 logged "warmup: failed" for that reason).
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
_MEM_BOOT=$(cat <<'PY'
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

sys.argv[0] = "mlx_vlm.server"
runpy.run_module("mlx_vlm.server", run_name="__main__")
PY
)

if [[ "$_MEM_PROBE_INTERVAL" != "0" || -n "$MLX_CACHE_LIMIT_GB" ]]; then
  export MEM_PROBE_INTERVAL="$_MEM_PROBE_INTERVAL"
  export MLX_CACHE_LIMIT_GB
  exec "$VENV_PY" -c "$_MEM_BOOT" "${args[@]}" > >(tee -a "$LOG_FILE") 2>&1
else
  exec "$VENV_PY" -m mlx_vlm.server "${args[@]}" > >(tee -a "$LOG_FILE") 2>&1
fi
