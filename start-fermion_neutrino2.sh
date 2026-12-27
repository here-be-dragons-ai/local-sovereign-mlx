#!/usr/bin/env zsh
# ─────────────────────────────────────────────────────────────────────────────
# Fermion server start script  -  Neutrino-2 (Inkling-2-Mini, 4.84 GB pack)
# TARGET HARDWARE:  Apple Silicon (macOS 26+), tested on an M5 Pro with 48 GB
#
# Purpose: local agent model for pi (~/.pi/neutrino, alias pi-neutrino).
#
# ── WHY NOT MLX-VLM ─────────────────────────────────────────────────────────
#   Neutrino-2 (FermionResearch/Neutrino-2) is Inkling-2-Mini by Thinking
#   Machines (26.4 B parameters, looped MoE, 3.4 B active), compressed by
#   Fermion Research into their own .weights format. The file loads only in
#   Fermion's runtime, the pip package fermion-research, whose macOS engine is
#   a closed library (libfermion_n2.dylib + fermion_n2.metallib); mlx-vlm and
#   ds4 cannot read it. The runtime lives in its own venv, outside the MLX
#   venv, pinned to the version tested here.
#   No telemetry was found in 0.3.27; the only network target is the Hub for
#   downloads, and this script sets HF_HUB_OFFLINE=1.
#
# ── LICENCE ─────────────────────────────────────────────────────────────────
#   Fermion Community License 1.1: free for personal use, research, and
#   organisations under US$1M revenue AND under US$1M funding raised; such an
#   organisation must register commercial use with Fermion first. Outputs must
#   not be used to train other models. The upstream model is Apache-2.0.
#
# ── FILES ───────────────────────────────────────────────────────────────────
#   $MODEL_DIR (flat, downloaded with curl, SHA-256 checked by fermion doctor):
#     neutrino-2-mac.weights            4,841,920,896 B   08112f22...e1e2
#     neutrino-2-draft-mac-v4.weights     137,539,456 B   3e9c7f4f...ac69
#   (from FermionResearch/Neutrino-2 and FermionResearch/Neutrino-2-Draft;
#   the v4 head is the one for fermion-research 0.3.23 and later)
#   INSTALL:
#     uv venv --python 3.12 ~/src/fermion/.venv
#     VIRTUAL_ENV=~/src/fermion/.venv uv pip install fermion-research==0.3.27
#
# ── MEASURED (2026-12-24, M5 Pro 48 GB, greedy, reasoning_effort low) ───────
#                         with draft head   without   Inkling-2-Mini, mlx-vlm
#   decode, short prompts    94-118 tok/s    71         28-29
#   decode at 16K / 100K     79 / 62         68 / 54    25 / 18
#   prefill at 16K / 100K    727 / 463       735 / 457  746 / 482
#   follow-up turn, 40K doc  0.4 s TTFT      0.4 s      54 s (APC was off)
#   peak footprint           7.2 GB          6.7 GB     37 GB
#   Neutrino-2 fits next to an mlx-vlm server on :8888 as long as that one
#   leaves ~8 GB free; with Qwen4 (19 GiB) it does, with Apertus 70B it
#   does not.
#
# ── CONTEXT AND KV ──────────────────────────────────────────────────────────
#   131K context with Fermion-KV Compact: 0.81 GB KV, ~6 GB resident. The
#   draft head steps aside above 32,768 tokens of context.
#   The server keeps conversation snapshots, so a follow-up turn that resends
#   the history only prefills the new part (prefix cache under $FERMION_HOME).
#
# ── REASONING ───────────────────────────────────────────────────────────────
#   reasoning_effort: none | minimal | low | medium | high | xhigh | max
#   (template values 0.0 / 0.1 / 0.2 / 0.45 / 0.8 / 0.95 / 0.95). Without one
#   the server uses --effort ($EFFORT). Thinking budget scales with effort
#   (2,048 low, 4,096 medium, 12,288 high), plus a loop circuit breaker.
#
# ── SAMPLING ────────────────────────────────────────────────────────────────
#   Chat: temperature 0.6, top_p 0.95, repetition penalty 1.05 (shipping
#   config). Requests with tools: temperature 0.01, top_p 1.0 (profile
#   "graded"). A temperature or top_p in the request wins over both.
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

# ── Paths (all overridable via env) ──────────────────────────────────────────
FERMION_BIN="${FERMION_BIN:-$HOME/src/fermion/.venv/bin/fermion}"
FERMION_VERSION="${FERMION_VERSION:-0.3.27}"
MODEL_DIR="${MODEL_DIR:-$HOME/src/mlx/models/Neutrino-2}"
MODEL_ALIAS="${MODEL_ALIAS:-Neutrino-2-local}"
# Prefix cache and studio state. Kept apart from ~/.fermion so nothing here
# mixes with a `fermion chat` run outside this script.
STATE_DIR="${STATE_DIR:-$HOME/.fermion-neutrino2}"
LOG_FILE="${LOG_FILE:-$STATE_DIR/logs/server.log}"

# Not $HOST: zsh sets it to the host name.
BIND_HOST="${BIND_HOST:-127.0.0.1}"
# Own port, so the server can run next to an mlx-vlm server on :8888.
PORT="${PORT:-8889}"

# ── Server parameters ────────────────────────────────────────────────────────
CTX="${CTX:-131k}"                # 32k | 65k | 131k
KV="${KV:-auto}"                  # auto = Compact at 131K, Balanced at 32K/65K
EFFORT="${EFFORT:-medium}"        # default when a request sets no effort
MAX_NEW="${MAX_NEW:-16384}"
# The default ceiling of 4096 would clamp pi's maxTokens of 16384.
MAX_NEW_CEILING="${MAX_NEW_CEILING:-16384}"
SPEC="${SPEC:-1}"                 # 0 = no draft head (same output, slower)
STUCK_DETECTOR="${STUCK_DETECTOR:-enforce}"  # enforce | observe | off

# ── Checks ───────────────────────────────────────────────────────────────────
[[ -x "$FERMION_BIN" ]] || {
  echo "ERROR: no fermion at $FERMION_BIN -- see INSTALL in the header" >&2
  exit 1
}
_VER=$("$FERMION_BIN" --version 2>/dev/null | awk '{print $2}')
if [[ "$_VER" != "$FERMION_VERSION" ]]; then
  echo "WARNING: fermion $_VER, tested with $FERMION_VERSION. Check that the draft head" >&2
  echo "         version still matches (README of FermionResearch/Neutrino-2-Draft)." >&2
fi
for f in neutrino-2-mac.weights neutrino-2-draft-mac-v4.weights; do
  [[ -f "$MODEL_DIR/$f" ]] || {
    echo "ERROR: $MODEL_DIR/$f missing" >&2
    exit 1
  }
done
if lsof -iTCP:$PORT -sTCP:LISTEN -n &>/dev/null; then
  echo "ERROR: port $PORT is in use." >&2
  exit 1
fi

mkdir -p "${LOG_FILE:h}"

export FERMION_HOME="$STATE_DIR"
export FERMION_MODEL_DIR="$MODEL_DIR"
export HF_HUB_OFFLINE=1

echo "Neutrino-2 ($MODEL_ALIAS) · fermion $_VER"
echo "  model   : $MODEL_DIR"
echo "  server  : http://$BIND_HOST:$PORT/v1   (log: $LOG_FILE)"
echo "  context : $CTX · KV $KV · max new $MAX_NEW · effort default $EFFORT"
echo "  draft   : $([[ "$SPEC" == "1" ]] && echo "head v4 on (steps aside above 32K)" || echo off)"

args=(
  neutrino-2
  --host               "$BIND_HOST"
  --port               "$PORT"
  --served-model-name  "$MODEL_ALIAS"
  --ctx                "$CTX"
  --kv                 "$KV"
  --effort             "$EFFORT"
  --max-new            "$MAX_NEW"
  --max-new-ceiling    "$MAX_NEW_CEILING"
  --stuck-detector     "$STUCK_DETECTOR"
)
[[ "$SPEC" == "1" ]] || args+=( --no-spec )

# Started from $STATE_DIR so the runtime does not pick up files from the
# caller's working directory.
cd "$STATE_DIR"
"$FERMION_BIN" serve "${args[@]}" 2>&1 | tee -a "$LOG_FILE"
