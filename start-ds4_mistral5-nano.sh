#!/usr/bin/env zsh
# ─────────────────────────────────────────────────────────────────────────────
# ds4-server start script  -  Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)
# TARGET HARDWARE:  Apple Silicon, 48 GB
#
# Purpose: OpenAI-, Responses- and Anthropic-compatible server for the Mistral 5
# Nano preview. Uses the same port as the mlx-vlm servers (Qwen4, Qwen3.8,
# Kolibri, Apertus); only one of them fits.
#
# ── ENGINE ──────────────────────────────────────────────────────────────────
#   antirez/ds4 (DwarfStar), Metal build in ~/src/ds4: main @ f2593ef
#   (2026-12-27) with patches/ds4/0001-sse-keepalive-switch.patch.
#   Build: cd ~/src/ds4 && make -j12 ds4 ds4-server
#   mlx-vlm and llama.cpp do not run this model.
#   Every number in this header was measured with 3ac9b79 (2026-12-18).
#   f2593ef carries upstream's Metal tuning for Mistral 5 (prefill, Nano MTP).
#   It is not measured here because the checkpoint was not on disk on
#   2026-12-28.
#
# ── CHECKPOINT ──────────────────────────────────────────────────────────────
#   antirez/mistral-5-nano-gguf, target "mistral5-nano-compact":
#   NemoChonk-Nano-95B-A7B-Preview-Q8_0-Q2_K.gguf   36.82 GiB
#     dense projections Q8_0, routed experts up and down Q2_K (calibrated),
#     MTP head and BF16 image encoder built in.
#   SHA-256 24db6b0a66070b27be69cdd73a6a8604e86de53a7bc2af3f26129d45223ba2b2
#   (checked 2026-12-19). "balanced" (45.66 GiB) and "best" do not fit the
#   40 GiB wired limit. --ssd-streaming needs equal expert sizes across
#   layers; compact has them (all Q2_K), mixed MXFP4/Q2_K files do not.
#
# ── SSD STREAMING (default: SSD_CACHE=16GB, CTX=131072) ─────────────────────
#   Only the fixed part (attention, dense layers, embeddings, MTP: 5.16 GiB)
#   stays resident; routed experts are read from the SSD into a GPU cache of
#   SSD_CACHE. SSD_CACHE= (empty) = full residency.
#   Benchmark 2026-12-19 (ds4-server, MTP, temperature 0, reasoning low,
#   Docker running; cold = fresh APFS clone of the GGUF, not in page cache):
#     config          planned   footprint  decode short  decode 15k/38k/91k
#     128k, 16GB      25.5 GiB  19 GB      39 t/s        37 / 36 / 32 t/s
#     128k, 12GB      21.5 GiB  15 GB      37 t/s        36 / 33 / -  t/s
#      64k,  8GB      16.1 GiB   9.4 GB    36-37 t/s     35 / 35 / -  t/s warm
#                                                        31 / 32 / -  t/s cold
#   Prefill ~480-545 t/s in all configs (15k prompt 28 s; 91k prompt 124 s,
#   30k of it cached); a follow-up turn on a 38k chat takes ~14 s.
#   16GB showed no cold/warm difference; 8GB lost ~10 % decode when cold.
#   MTP: +15-20 % decode (64k/8GB: 31 -> 37 short, 30 -> 35 at 15k).
#   MTP_DRAFT=2 and PREFILL_CHUNK=4096 brought nothing; defaults kept.
#   Larger context costs little: KV is 1.44 GiB at 64k, 2.84 GiB at 128k.
#   ctx 131072 also needs streaming: full residency fails with Metal
#   "Insufficient Memory".

# ── MEMORY, FULL RESIDENCY (ds4 "planned", measured 2026-12-19) ─────────────
#   resident model 33.70 GiB + buffers 0.85 GiB + KV:
#     ctx   8192   0.21 GiB   -> 34.70 GiB
#     ctx  65536   1.44 GiB   -> 35.99 GiB   (use CTX=65536 with SSD_CACHE=)
#     ctx 131072   2.84 GiB   -> 37.40 GiB   Metal "Insufficient Memory", fails
#
# ── SPEED (M5 Pro, ~250-word German answer, ctx 8192) ───────────────────────
#   without MTP   prefill 109 t/s, generation 36.2 t/s
#   with --mtp    prefill 117 t/s, generation 42.0 t/s
#   Server with MTP, 2026-12-19: prefill ~470 t/s on long prompts (41k tokens
#   in 93 s); generation ~37 t/s at 16k context, ~34 t/s at 27k, 23-36 t/s at
#   41k. The very first 41k request after start decoded at 0.25 t/s while the
#   Mac was swapping (8 GB swap used, Docker VM running); a repeat did not.
#   --mtp accepts drafts that match the greedy token directly, which shifts the
#   sampling distribution slightly. MTP_EXACT=1 keeps the ordinary
#   distribution (slower). MTP=0 turns MTP off.
#
# ── REASONING AND SAMPLING (ds4 docs/MODELS.md) ─────────────────────────────
#   Reasoning effort defaults to high. The model reasons in English before it
#   answers, also for German prompts. Sampling defaults: temperature 1,
#   top-p 1, min-p 0.05 (0.005 up to 3ac9b79; ds4 raised it on 2026-12-19
#   to reduce stray words in other languages).
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

# ── Paths (all overridable via env) ──────────────────────────────────────────
DS4_DIR="${DS4_DIR:-$HOME/src/ds4}"
DS4_SERVER="${DS4_SERVER:-$DS4_DIR/ds4-server}"
MODEL_FILE="${MODEL_FILE:-$DS4_DIR/gguf/NemoChonk-Nano-95B-A7B-Preview-Q8_0-Q2_K.gguf}"
STATE_DIR="${STATE_DIR:-$HOME/.ds4-mistral5}"
LOG_FILE="${LOG_FILE:-$STATE_DIR/logs/server.log}"

# Not $HOST: zsh sets it to the host name.
BIND_HOST="${BIND_HOST:-127.0.0.1}"
PORT="${PORT:-8888}"

# ── Server parameters ────────────────────────────────────────────────────────
MAX_TOKENS="${MAX_TOKENS:-}"      # empty = ds4 default when clients omit a limit
MTP="${MTP:-1}"
MTP_EXACT="${MTP_EXACT:-0}"
MTP_DRAFT="${MTP_DRAFT:-}"        # empty = ds4 default (1 draft token)
PREFILL_CHUNK="${PREFILL_CHUNK:-}" # empty = ds4 default
# Expert cache for SSD streaming, e.g. 8GB or 16GB. Empty = full residency.
SSD_CACHE="${SSD_CACHE-16GB}"
# 128k only fits with streaming; full residency falls back to 64k.
[[ -n "$SSD_CACHE" ]] && CTX="${CTX:-131072}" || CTX="${CTX:-65536}"
# Disk KV checkpoints: a follow-up turn that resends the history skips the
# prefill of the shared prefix.
KV_DISK="${KV_DISK:-$STATE_DIR/kv}"
KV_DISK_MB="${KV_DISK_MB:-8192}"
# SSE comment lines every 5 s: ": prefill" during long prefills and, new
# after ds4 3ac9b79, ": keepalive" in Responses streams that stay idle (hidden
# reasoning, buffered tool calls). The wingman gateway fails on comment lines
# ("400 unexpected end of JSON input" after ~15 s), so they are off by
# default. Needs patches/ds4/0001-sse-keepalive-switch.patch; an unpatched
# ds4-server ignores the variable and keeps sending them. With 0, ds4 no
# longer learns from these writes that a client has gone away.
SSE_KEEPALIVE="${SSE_KEEPALIVE:-0}"
TRACE="${TRACE:-}"                # file path = log prompts, cache decisions, output

# ── Checks ───────────────────────────────────────────────────────────────────
[[ -x "$DS4_SERVER" ]] || {
  echo "ERROR: no ds4-server at $DS4_SERVER" >&2
  echo "       build it: cd $DS4_DIR && make -j12 ds4 ds4-server" >&2
  exit 1
}
[[ -f "$MODEL_FILE" ]] || {
  echo "ERROR: no model at $MODEL_FILE" >&2
  echo "       download: cd $DS4_DIR && ./download_model.sh mistral5-nano-compact" >&2
  exit 1
}
_SIZE=$(stat -f %z "$MODEL_FILE")
if [[ "$MODEL_FILE" == *NemoChonk-Nano-95B-A7B-Preview-Q8_0-Q2_K.gguf && "$_SIZE" != "39535805824" ]]; then
  echo "ERROR: $MODEL_FILE has $_SIZE bytes, expected 39535805824 (incomplete download?)" >&2
  exit 1
fi

_WIRED_MB=$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo 0)
if (( _WIRED_MB > 40960 )); then
  echo "WARNING: iogpu.wired_limit_mb = ${_WIRED_MB}; 45056 panicked this machine before." >&2
fi
if [[ -z "$SSD_CACHE" ]] && (( _WIRED_MB < 38912 )); then
  echo "WARNING: iogpu.wired_limit_mb = ${_WIRED_MB}; the model needs about 36 GiB wired." >&2
  echo "         ./set-iogpu-wired-limit.sh sets 40960." >&2
fi

if lsof -iTCP:$PORT -sTCP:LISTEN -n &>/dev/null; then
  echo "ERROR: port $PORT is in use." >&2
  exit 1
fi
# Full residency: any other generation server leaves too little room. With
# streaming the check stays on; ALLOW_COEXIST=1 if the sum fits.
if [[ "${ALLOW_COEXIST:-0}" != "1" ]]; then
  if pgrep -f -- "mlx_vlm.* --model " >/dev/null || pgrep -x ds4-server >/dev/null; then
    echo "ERROR: another generation server is running (mlx-vlm or ds4-server)." >&2
    echo "       Together they do not fit. Stop it, or ALLOW_COEXIST=1." >&2
    exit 1
  fi
fi

mkdir -p "${LOG_FILE:h}"

DS4_REV=$(git -C "$DS4_DIR" rev-parse --short HEAD 2>/dev/null || echo "?")

echo "Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) · ds4 $DS4_REV · Metal"
echo "  model   : $MODEL_FILE"
echo "  server  : http://$BIND_HOST:$PORT/v1   (log: $LOG_FILE)"
echo "  wired   : ${_WIRED_MB} MB · ctx $CTX · max tokens ${MAX_TOKENS:-ds4 default}"
echo "  memory  : $([[ -n "$SSD_CACHE" ]] && echo "SSD streaming, expert cache $SSD_CACHE" || echo "full residency")"
echo "  MTP     : $([[ "$MTP" == "1" ]] && { [[ "$MTP_EXACT" == "1" ]] && echo "on, exact sampling" || echo on; } || echo off)"
echo "  SSE keepalive: $([[ "$SSE_KEEPALIVE" == "0" ]] && echo off || echo on)"
echo "  KV disk : $([[ -n "$KV_DISK" ]] && echo "$KV_DISK (${KV_DISK_MB} MB)" || echo off)"

args=(
  --metal
  -m       "$MODEL_FILE"
  --ctx    "$CTX"
  --host   "$BIND_HOST"
  --port   "$PORT"
)
[[ -n "$SSD_CACHE" ]] && args+=( --ssd-streaming --ssd-streaming-cache-experts "$SSD_CACHE" )
[[ -n "$MAX_TOKENS" ]] && args+=( --tokens "$MAX_TOKENS" )
if [[ "$MTP" == "1" ]]; then
  args+=( --mtp )
  [[ "$MTP_EXACT" == "1" ]] && args+=( --mtp-exact-sampling )
  [[ -n "$MTP_DRAFT" ]] && args+=( --mtp-draft "$MTP_DRAFT" )
fi
if [[ -n "$KV_DISK" ]]; then
  mkdir -p "$KV_DISK"
  args+=( --kv-disk-dir "$KV_DISK" --kv-disk-space-mb "$KV_DISK_MB" )
fi
[[ -n "$PREFILL_CHUNK" ]] && args+=( --prefill-chunk "$PREFILL_CHUNK" )
[[ -n "$TRACE" ]] && args+=( --trace "$TRACE" )

export DS4_SSE_KEEPALIVE="$SSE_KEEPALIVE"
if ! grep -q DS4_SSE_KEEPALIVE "$DS4_DIR/ds4_server.c" 2>/dev/null; then
  echo "WARNING: ds4 lacks patches/ds4/0001-sse-keepalive-switch.patch; wingman fails on long prompts." >&2
fi

exec "$DS4_SERVER" "${args[@]}" > >(tee -a "$LOG_FILE") 2>&1
