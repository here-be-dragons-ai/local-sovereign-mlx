#!/usr/bin/env zsh
# ─────────────────────────────────────────────────────────────────────────────
# mlx-vlm server start script  -  Tencent Hy-MT3-30B-A3B (translation, MoE)
# TARGET HARDWARE:  Apple Silicon, 48 GB
#
# A translation model: 100+ languages, text in, text out. It is not an
# assistant; see PROMPTS below for what to send.
#
# Checkpoint: Hy-MT3-30B-A3B-MLX-6bit, made by convert-hymt3.py from the bf16
# release -- routed experts 6 bit, attention / shared experts / dense MLP /
# embedding / lm_head 8 bit, router bf16. 6.6 bits per weight, 23.2 GiB.
# mlx-vlm has no hy_v3. The build brings its model code (hy_v3.py,
# "model_file" in config.json; from hy_v3/ in this repository), which mlx-vlm
# 0.8.0 loads as it is. While loading, the log shows one line
#   ERROR - Model type hy_v3 not supported. Error: No module named ...
# That is mlx-vlm asking its own model registry for an image processor
# (utils.load_image_processor); it catches the error and goes on without one,
# which is right for a text model.
#
# ── MEMORY ──────────────────────────────────────────────────────────────────
#   weights        23.2 GiB
#   KV cache       96 KiB/token in f16 (48 layers x 4 KV heads x 128 x 2 x 2 B);
#                  0.75 GiB at 8192 tokens, the context the model card states
#   Measured 2026-11-24, M5 Pro, through this server (one run): peak 25.6 GiB
#   after prompts of up to 7.2k tokens, two APC snapshots included.
#   It does not fit next to Qwen3.8, Kolibri or Apertus 70B; this script
#   refuses to start while the port is taken.
#
# ── SPEED ───────────────────────────────────────────────────────────────────
#   Measured 2026-11-24, M5 Pro, mlx-vlm 0.8.0, mlx 0.32.4, through this
#   server, one run each:
#   load      about 7 s with the weights in the file cache
#   decode    64 t/s at 1.1k tokens of context, 57 t/s at 3.7k, 49 t/s at 7.2k
#   first token, cold: 1.1 s at 1.1k tokens, 2.1 s at 3.7k, 4.7 s at 7.2k
#   first token of a follow-up turn (APC hit on 3.5k of 4.3k tokens): 0.7 s
#   No drafter: none exists for this model.
#
# ── PROMPTS (model card) ────────────────────────────────────────────────────
#   No system prompt. One user message per translation, e.g.
#     Translate the following text into German. Note that you should only
#     output the translated result without any additional explanation:
#
#     <text>
#   The card has further forms: terminology, style, delimiters, structured
#   data, background information. Sampling for this size: temperature 0.7,
#   top_p 1.0, no top_k, repetition_penalty 1.0, max_tokens 4096. A client
#   that wants this sampling sends it: mlx-vlm's default is temperature 0,
#   the most likely token every time.
#   Thinking is off: the server starts without --enable-thinking, and the chat
#   template then closes the think block before the answer. The card does not
#   describe thinking for translation; not tried here.
#   Context: the card states 8192 tokens. config.json allows 262144; nothing
#   here enforces the smaller number.
#
# ── CHECKED (verify-hymt3.py, 2026-11-24, 8 translation prompts) ────────────
#   hy_v3/ with the release's weights against transformers 5.15.1, fp32, layer
#   by layer: logits KL 2e-11, same most likely token at 757 of 757 positions.
#   This build against the same reference, over the 263 tokens of its own
#   translations: mean KL 0.0033, same most likely token at 98.9 %.
#
# Prerequisites: install-prereqs.sh has run (mlx-vlm 0.8.0 or later), the
# checkpoint exists (convert-hymt3.py builds it from the release in the
# Hugging Face cache).
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

# ── Paths (all overridable via env) ──────────────────────────────────────────
VENV_PY="${MLX_VENV_PY:-$HOME/src/mlx/.venv/bin/python}"
MODELS_ROOT="${MLX_MODELS:-$HOME/src/mlx/models}"
MODEL_DIR="${MODEL_DIR:-$MODELS_ROOT/Hy-MT3-30B-A3B-MLX-6bit}"
# mlx-vlm has no --alias: the request's model string is the load path. Symlink
# with the alias name + relative preload, same as start-mlx_qwen3.8.sh.
MODEL_ALIAS="${MODEL_ALIAS:-Hy-MT3-30B-A3B-local}"
STATE_DIR="${STATE_DIR:-$HOME/.mlx-hymt3}"
LOG_FILE="${LOG_FILE:-$STATE_DIR/logs/server.log}"

# Not $HOST: zsh sets it to the host name.
BIND_HOST="${BIND_HOST:-127.0.0.1}"
PORT="${PORT:-8888}"

# ── Server parameters ────────────────────────────────────────────────────────
PREFILL_STEP="${PREFILL_STEP:-2048}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
# For requests that name no limit; the model card's value.
MAX_TOKENS="${MAX_TOKENS:-4096}"
LOG_PROGRESS="${LOG_PROGRESS:-10}"
KV_BITS="${KV_BITS:-}"            # empty = f16; the KV cache is small anyway
_MEM_PROBE_INTERVAL="${MEM_PROBE_INTERVAL:-5}"
# Working set the weights must leave free: KV cache, prefill, macOS.
HEADROOM_MB="${HEADROOM_MB:-4096}"

# APC keeps the caches of the last conversations in memory, so that a follow-up
# turn only computes what is new. No disk tier: contexts are short here and a
# cold one is recomputed in seconds. Set APC_DISK to a directory to have one.
ENABLE_APC="${ENABLE_APC:-1}"
APC_ENTRIES="${APC_ENTRIES:-2}"
APC_DISK="${APC_DISK:-}"
APC_DISK_MAX_GB="${APC_DISK_MAX_GB:-10}"
APC_MIN_FREE_RAM_GB="${APC_MIN_FREE_RAM_GB:-3.0}"

# ── Checks ───────────────────────────────────────────────────────────────────
[[ -x "$VENV_PY" ]] || { echo "ERROR: no venv python at $VENV_PY (install-prereqs.sh)" >&2; exit 1; }
[[ -f "$MODEL_DIR/config.json" ]] || {
  echo "ERROR: no checkpoint at $MODEL_DIR" >&2
  echo "       ./convert-hymt3.py tencent/Hy-MT3-30B-A3B $MODEL_DIR" >&2
  echo "       (the release must be in the Hugging Face cache: 60 GB)" >&2
  exit 1
}
_MODEL_FILE=$("$VENV_PY" -c "import json,sys;print(json.load(open(sys.argv[1])).get('model_file',''))" "$MODEL_DIR/config.json")
[[ -n "$_MODEL_FILE" && -f "$MODEL_DIR/$_MODEL_FILE" ]] || {
  echo "ERROR: $MODEL_DIR brings no model code (model_file in config.json)." >&2
  echo "       ./convert-hymt3.py --code-only x $MODEL_DIR" >&2
  exit 1
}
"$VENV_PY" -c "import inspect, mlx_vlm.utils as u; assert 'model_file' in inspect.getsource(u.get_model_and_args)" 2>/dev/null || {
  echo "ERROR: this mlx_vlm does not load model code from a checkpoint (needs 0.8.0)." >&2
  echo "       ./install-prereqs.sh" >&2
  exit 1
}
# Since mlx-vlm 0.8.2 (#2863) a checkpoint's model_file is imported only with
# trust_remote_code; without it the load fails with "requires importing and
# running a custom module". The code is ours (hy_v3/ in this repository,
# copied into the build by convert-hymt3.py), so the server trusts it. The server reads
# the flag from this variable; older mlx-vlm ignores it.
export MLX_TRUST_REMOTE_CODE=true

# The weights must fit into the Metal working set with room to spare. With
# iogpu.wired_limit_mb = 0 macOS allows about two thirds of the RAM.
_WIRED_MB=$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo 0)
_RAM_MB=$(( $(sysctl -n hw.memsize) / 1048576 ))
_LIMIT_MB=$(( _WIRED_MB > 0 ? _WIRED_MB : _RAM_MB * 2 / 3 ))
_WEIGHTS_MB=0
for f in "$MODEL_DIR"/model-*.safetensors(N); do
  _WEIGHTS_MB=$(( _WEIGHTS_MB + $(stat -L -f %z "$f") / 1048576 ))
done
(( _WEIGHTS_MB > 0 )) || { echo "ERROR: no weights (model-*.safetensors) in $MODEL_DIR" >&2; exit 1; }
if (( _WEIGHTS_MB + HEADROOM_MB > _LIMIT_MB )); then
  echo "ERROR: the weights are ${_WEIGHTS_MB} MB, the working set ${_LIMIT_MB} MB" >&2
  echo "       (iogpu.wired_limit_mb = ${_WIRED_MB}, RAM ${_RAM_MB} MB); ${HEADROOM_MB} MB must stay free." >&2
  echo "       Raise the limit (see README, not above RAM - 8 GB), or build a smaller" >&2
  echo "       checkpoint: ./convert-hymt3.py --expert-bits 4 --other-bits 6 ..." >&2
  exit 1
fi

if lsof -iTCP:$PORT -sTCP:LISTEN -n &>/dev/null; then
  echo "ERROR: port $PORT is in use -- is another model server running?" >&2
  echo "       Both do not fit into memory at once; stop it first." >&2
  exit 1
fi

mkdir -p "${LOG_FILE:h}"
ln -sfn "$MODEL_DIR" "$MODELS_ROOT/$MODEL_ALIAS"

MLX_VER=$("$VENV_PY" -c "import importlib.metadata as m;print(m.version('mlx'))" 2>/dev/null || echo "?")
VLM_VER=$("$VENV_PY" -c "import importlib.metadata as m;print(m.version('mlx-vlm'))" 2>/dev/null || echo "?")

echo "Hy-MT3-30B-A3B · mlx-vlm $VLM_VER · mlx $MLX_VER"
echo "  model   : $MODEL_ALIAS -> $MODEL_DIR"
echo "  server  : http://$BIND_HOST:$PORT/v1   (log: $LOG_FILE)"
echo "  memory  : weights ${_WEIGHTS_MB} MB of ${_LIMIT_MB} MB working set · prefill step $PREFILL_STEP · seqs $MAX_NUM_SEQS · KV ${KV_BITS:-f16}"
echo "  note    : one \"ERROR - Model type hy_v3 not supported\" while loading is expected (no image processor)"
echo "  APC     : $([[ "$ENABLE_APC" == "1" ]] && echo "on, $APC_ENTRIES entries, $([[ -n "$APC_DISK" ]] && echo "disk $APC_DISK (${APC_DISK_MAX_GB} GB)" || echo "memory only")" || echo off)"

args=(
  --host                  "$BIND_HOST"
  --port                  "$PORT"
  --model                 "$MODEL_ALIAS"
  --prefill-step-size     "$PREFILL_STEP"
  --max-num-seqs          "$MAX_NUM_SEQS"
  --max-tokens            "$MAX_TOKENS"
  --log-progress-interval "$LOG_PROGRESS"
)
[[ -n "$KV_BITS" ]] && args+=( --kv-bits "$KV_BITS" )

if [[ "$ENABLE_APC" == "1" ]]; then
  export APC_ENABLED=1
  export APC_EXACT_CACHE_ENTRIES="$APC_ENTRIES"
  if [[ -n "$APC_DISK" ]]; then
    mkdir -p "$APC_DISK"
    export APC_DISK_PATH="$APC_DISK"
    export APC_DISK_MAX_GB="$APC_DISK_MAX_GB"
    export APC_DISK_MIN_FREE_RAM_GB="$APC_MIN_FREE_RAM_GB"
  else
    # mlx-vlm's default is a disk tier under ~/.cache/mlx-vlm/apc, 20 GB.
    export APC_DISK_ENABLED=0
  fi
fi

# CWD = models root so the relative alias name resolves.
cd "$MODELS_ROOT"

# Memory sampler, same as in start-mlx_qwen3.8.sh (see the reasoning there):
# Metal buffers do not show in RSS, so sample mlx's own counters from a thread.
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
if _iv > 0:
    threading.Thread(target=_sample, args=(_iv, _working_set()), daemon=True).start()

sys.argv[0] = "mlx_vlm.server"
runpy.run_module("mlx_vlm.server", run_name="__main__")
PY
)

if [[ "$_MEM_PROBE_INTERVAL" != "0" ]]; then
  export MEM_PROBE_INTERVAL="$_MEM_PROBE_INTERVAL"
  exec "$VENV_PY" -c "$_MEM_BOOT" "${args[@]}" > >(tee -a "$LOG_FILE") 2>&1
else
  exec "$VENV_PY" -m mlx_vlm.server "${args[@]}" > >(tee -a "$LOG_FILE") 2>&1
fi
