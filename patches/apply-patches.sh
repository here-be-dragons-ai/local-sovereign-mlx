#!/usr/bin/env zsh
# ─────────────────────────────────────────────────────────────────────────────
# mlx-vlm: apply local patches to site-packages.
#
# The patches live in site-packages and vanish on EVERY `uv pip install` /
# `pip install -U` of mlx-vlm. This script restores them. Idempotent (a reverse
# dry-run is used as the test).
#
#   ./apply-patches.sh            apply
#   ./apply-patches.sh --check    show status only
#   ./apply-patches.sh --revert   roll back
#
# venv Python via env:  MLX_VENV_PY=/path/to/.venv/bin/python ./apply-patches.sh
#
# STATE 2026-12-30: FOURTEEN patches, mlx-vlm still 220faa9. 0045 is new
# (server/generation.py, structured.py: requests with a structured
# response_format decode without the drafter instead of failing). test_server,
# test_tool_streaming and test_generate pass with it.
#
# STATE 2026-12-29: THIRTEEN patches, mlx-vlm still 220faa9. 0044 is new
# (models/muse_glimmer/language.py: verification of drafted blocks reaches
# mlx's split attention kernel beyond 2048 keys).
#
# STATE 2026-12-28: the same twelve patches on mlx-vlm 220faa9, verified again
# on a local build of mlx main @ 5cb41f97 (0.34.0.dev20261228): the upstream
# suites pass with and without them (5670 passed, 45 skipped), as on mlx
# 0.33.0. A dry run against mlx-vlm main @ d2fb697a (+ Apertus 1.5) applies
# all twelve without fuzz or offset. ../docs/upstream-2026-12-28.md.
#
# STATE 2026-12-27: TWELVE patches, mlx-vlm still 220faa9. 0042 is new
# (models/cache.py: a RotatingKVCache positioned past its contents, as the
# DFlash 2 drafter leaves it after a prefix-cache hit). test_cache,
# test_speculative and test_generate pass with it. 0043 is new
# (server/openai.py: /v1/responses streams tool arguments as one delta when the
# parser produced none); test_server and test_tool_streaming pass with it.
#
# STATE 2026-12-21: verified against mlx-vlm 0.8.6 (tag aaa362c) + main up to
# 3786ac2 and mlx 0.33.0; installed is 220faa9 = main + the Apertus 1.5
# commits (our fork). The same ten patches, all without fuzz; the upstream
# suites pass in full with and without them (5670 passed, 45 skipped, none
# failed). Upstream touched apc.py (0010/0016: RaggedKVCache), ar.py
# (0010/0014), prompt_utils.py (0011) and dflash2.py (0041: #2674 greedy
# override) -- no hunk overlap. ../docs/upstream-2026-12-21.md.
#
# STATE 2026-12-18: verified against mlx-vlm main @ ec9a754 (0.8.5 + 12
# commits, no release) and mlx 0.33.0; installed is c70531e = main + the
# Apertus 1.5 commits (our fork). The same ten patches, all without fuzz or
# offset; the upstream suites pass in full with and without them (5562
# passed, 45 skipped, none failed). Upstream touched only base.py (0013's
# file: masked_scatter cycle_features, vision path) and server/generation.py
# (0012's file: shutdown drain, #3005) -- no hunk overlap. The RECORD check
# removed 0052's data_marker.py leftover again. ../docs/upstream-2026-12-18.md.
#
# STATE 2026-12-17: verified against mlx-vlm 0.8.5 (tag 17b6dd1) and mlx
# 0.32.4; installed is 2bec808 = v0.8.5 + the Apertus 1.5 commits (our fork).
# The same ten patches, all without fuzz; the upstream suites pass in full
# with and without them (5552 passed, 45 skipped, none failed). Upstream
# rewrote much of server/generation.py and generate/ar.py (generation worker
# recovery after an out-of-memory prefill, #2917) and touched base.py,
# prompt_utils.py and qwen4_exp/qsa_kernel.py -- no hunk overlap. On the
# reinstall the RECORD check below removed 0052's leftover data_marker.py by
# itself. ../docs/upstream-2026-12-17.md.
#
# STATE 2026-12-06: verified against mlx-vlm 0.8.3 (tag d3effe6) and mlx
# 0.32.4; installed is f724b3c = v0.8.3 + the Apertus 1.5 commits (our fork).
# TEN patches: 0051 is GONE (0.8.3 ships Qwen4, see the DONE section); 0052
# and 0053 now sit on upstream's qwen4 code. All ten apply without fuzz; the
# upstream suites pass in full with and without them (5189 passed, 45
# skipped, none failed -- the 95 Inkling failures of 11-25 are gone).
# Upstream touched the files of 0011 (prompt_utils.py: Unlimited-SVG, Qwen4
# and Molmo3 entries), 0012 (server/generation.py: mx.eval of the processor
# outputs per request, the trust_remote_code helper), 0010/0014 (ar.py: KV
# quantization opt-out and padding mask for Omoikane) and 0013 (base.py:
# windowed chunked_attention) -- no hunk overlap.
# NEW in this script: a created file that exists but is not in mlx-vlm's
# RECORD is our leftover, not upstream's (see created_files below). The
# reinstall left 0052's data_marker.py behind and the old check skipped 0052.
# ../docs/upstream-2026-12-06.md.
#
# STATE 2026-11-25: verified against mlx-vlm 0.8.1 (tag 36494b4) and mlx
# 0.32.4; installed is 25c51dd = v0.8.1 + the Apertus 1.5 commits (our fork).
# The same EIGHT patches, all apply without fuzz; the upstream suites give the
# same counts with and without them (4854 passed, 95 failed, 37 skipped; the
# 95 are Inkling response-template server tests that need a newer transformers
# than our 5.15.1 -- green with 5.23.0). Upstream touched ar.py (0010/0014:
# #2806 drops the prefill step's lazy logits before the APC admission, #2753
# one generation stream), apc.py (0016: #2771 image hash), prompt_utils.py
# (0011: #2747 thinking default, new MODEL_CONFIG entries) and
# server/generation.py (0012: #2760 video timing in the APC key) -- no hunk
# overlap. base.py (0013), ops/linear.py (0015) and dflash2.py (0041) are
# byte-identical to 0.8.0. ../docs/upstream-2026-11-25.md.
#
# STATE 2026-11-21: EIGHT patches. 0016 is new (apc.py: optional system-RAM
# probe, see below); the other seven are untouched and mlx-vlm is still
# 0dad872. The upstream suites were NOT re-run for 0016 -- there is no test
# venv on this machine at the moment. It is an early return behind an env
# variable and inert without it; verified through the patched function in both
# states and by an A/B on the live server.
#
# STATE 2026-11-16: verified against mlx-vlm 0.8.0 (tag 2d80954) and mlx
# 0.32.4; installed is 0dad872 = v0.8.0 + the Apertus 1.5 commits (our fork).
# The same SEVEN patches, all apply without fuzz; upstream suites pass with and
# without them (counts in ../docs/upstream-2026-11-16.md). Upstream touched the
# files of 0011 (prompt_utils.py: new MODEL_CONFIG entries), 0012
# (server/generation.py: load progress, load_local_drafter) and 0041
# (dflash2.py: draft_batch, no_rope_layers) -- no hunk overlap. The files of
# 0010/0014 (ar.py), 0013 (models/base.py) and 0015 (speculative/ops/linear.py)
# are byte-identical to 0.7.12. ../docs/upstream-2026-11-16.md.
#
# STATE 2026-11-06: verified against mlx-vlm 0.7.12 (tag 7230940) and mlx
# 0.32.4; installed is 63e2fe6 = v0.7.12 + the Apertus 1.5 commits (our fork).
# The same SEVEN patches, all apply without fuzz; upstream suites 4070 passed
# with and without them. Upstream touched the files of 0010/0014 (ar.py,
# apc.py: memory admission #2645, merge memory #2646, bounded prefill #1630),
# 0011 (prompt_utils.py), 0012 (server/generation.py: DecodeProgress, but the
# "Decode progress" log line still prints the instantaneous rate, so 0012
# stays) and 0013 (models/base.py: project_logits) -- no hunk overlap.
# ../docs/upstream-2026-11-06.md.
#
# STATE 2026-10-29: verified against mlx-vlm 0.7.11 (tag 527c513) and mlx
# 0.32.4; installed is a5cfdcf = v0.7.11 + the Apertus 1.5 commits (our fork).
# SEVEN patches: 0035 and 0036 are GONE, see the DONE section. 08d552a2 (in
# 0.7.11) adds `h.shape[1] > 1` to the qwen3_5 single-row shortcut, so decode
# no longer enters it: 0035's borrow (decode-only) became dead code and 0036
# no longer applies. The other seven apply without fuzz; upstream suites 2965
# passed with and without them. Upstream touched the files of 0010/0014
# (ar.py, apc.py: hybrid checkpoints at observed divergences, #2617), 0011
# (prompt_utils.py) and 0012 (server/generation.py, #2602) -- no hunk overlap.
# ../docs/upstream-2026-10-29.md.
#
# STATE 2026-10-20: verified against mlx-vlm 0.7.9 (tag 9527f2d) and mlx
# 0.32.4; installed is 60d4005 = v0.7.9 + the Apertus 1.5 commits (our fork).
# All nine apply without fuzz. 0.7.9 over b8bf04c is #2545 and #2548; #2548
# touches models/base.py (0013), qwen3_5/language.py (0035/0036) and the
# RotatingKVCache mask, none of it inside a hunk; BatchKVCache, which 0036
# reasons about, is unchanged. Upstream suites 2594 passed with and without.
# The 2026-10-17 notes below (b8bf04c) still describe every patch.
#
# STATE 2026-10-17: verified against mlx-vlm main @ b8bf04c (reports "0.7.8")
# and mlx 0.32.4. NINE patches: the eight of 09-29 minus 0050, plus 0036.
# All apply to b8bf04c without fuzz or offset; the upstream test suites for
# cache/generate/speculative/server/gated_delta/tool_streaming pass with and
# without them (1831). Upstream touched the files of 0010/0014 (ar.py, #2525),
# 0011 (prompt_utils.py, #2498), 0012 (server/generation.py), 0015
# (speculative/ops/linear.py, NVFP4) and 0035 (qwen3_5/language.py, #2273,
# #2510) -- none of it overlaps a hunk, and none of it does what a patch does.
#   - 0050 is GONE from this directory: mlx-vlm ships kolibri1 since #2423,
#     and this script would skip 0050 anyway (it creates files that exist).
#     The upstream model gives bit-identical logits on our 3-bit checkpoint.
#     The FP8 conversion and quality tools still need OUR implementation
#     (FP8 dequant in sanitize, mlp.experts naming); it lives in ../kolibri1/
#     and convert-kolibri.py's use_local_kolibri1() puts it in place of
#     mlx_vlm.models.kolibri1 for those processes only.
#   - 0036 is NEW (gone 10-29, see DONE): #2273 added a per-step sync to the
#     single-row decode path that exact-APC warm hits run on.
#   - Install: the PINS of ../install-prereqs.sh, mlx-vlm as a git requirement
#     resolved together with "mlx==0.32.4". Back to a version pin with the first
#     release that contains #2525. Measured: ../docs/upstream-2026-10-17.md.
#   - All seven applied to a74c7de without fuzz. Expected: the tag's apc.py,
#     apc_adapters.py, apc_coordinator.py, models/base.py, speculative/ and
#     server/generation.py are byte-identical to main @ 548b09b, which is what
#     they were verified against on 09-17.
#   - NEVER 0.7.1. That tag carries #2182 without its fix #2262, and #2259 is
#     the consequence: on a hybrid model a SHORT prompt permanently inflates the
#     prefill reserve, after which exact APC silently stores and restores
#     nothing for the rest of the process lifetime. Our traffic is short agent
#     turns. 0.7.2 is the first release without that defect.
#   - 0033 is GONE, superseded by #2262/#2182 -- see the DONE section.
#   - 0015 was REANCHORED on 09-17 into a different file; upstream moved the
#     function. Still there in 0.7.2.
#
# WHAT #2262 CHANGED FOR US (mlx-vlm PR, merged 2026-09-16). APC sized the
# prefill reserve from the largest snapshot-bytes/token ratio the process had
# ever seen, as a monotonic max. Short checkpoints carry the fixed GDN recurrent
# state and unused KV capacity, so one 37-token request set a ratio ~10x too
# high and every later prompt over-reserved. Gone with the PR:
# _bytes_per_token, _cache_size_estimate and both proportional exact-restore
# estimates; planning now runs through the cache adapters with real tensor
# dimensions. VERIFIED HERE: those three symbols no longer exist in apc.py.
#
# That warning about models/base.py drift is retired: the release carries the
# quantized-KV work and #1822, and patch 0013 applied to it without a change.
# Re-verified on 0.7.0 through the patched entry point: 181 MiB at qL=2048 /
# kL=22747, against ~2362 MiB unfused.
#
# The APC redesign (PR #1960, merged 2026-08-28) removed two of them:
#   0021  obsolete. _run_speculative is gone; non-MTP drafters no longer take a
#         separate loop that skips the APC manager, and apc_manager is wired
#         into the batching generator. MLX_VLM_SPECULATIVE_BATCH is referenced
#         nowhere upstream and the start script no longer sets it.
#   0030  replaced by a guard. Its cache-layer half landed upstream
#         (BatchQuantizedKVCache.is_trimmable/trim are now exactly what the patch
#         added); the verify-side half did not, and the verifier was rewritten.
#         The bug survives, and on 0.7.0rc0 it changed symptom again: no longer
#         a GPU Address Fault but HTTP 200 with corrupted text. #2113 (in this
#         tag) touches that rollback path and moved the failure mode without
#         fixing it. Isolated by elimination -- all three conditions are still
#         required. No profile ships MAX_NUM_SEQS>1, so the start script refuses
#         the combination instead of carrying a patch against rewritten code.
#         Upstream #1956/#1938 still open, neither in the tag.
#   0010  rebased onto the coordinator path. Still needed: three distinct
#         requests produced five snapshot files on main without it, three with.
#
# ── INCLUDED PATCHES ─────────────────────────────────────────────────────────
#
# 0010-qwen38-apc-single-snapshot.patch   (LOCAL, no upstream PR)
#   Suppresses the redundant full snapshot per request. Otherwise mlx-vlm stores
#   TWO nearly identical snapshots: the checkpoint at len-16 (guard) and the full
#   prompt. Measurements show the checkpoint is always the one that hits (prompt
#   3194 -> cached 3178, difference exactly 16); the full snapshot is dead weight
#   and halves the number of conversations kept warm.
#   MEASURED (APC_EXACT_CACHE_ENTRIES=2, M5 Pro):
#     without patch: "turn 1 repeated" cached=0     (full snapshot evicts everything)
#     with    patch: "turn 1 repeated" cached=3178, prefill 6737 -> 219 ms
#   Enabled via QWEN38_APC_SINGLE_SNAPSHOT=1 (set by the start script).
#   WITHOUT the env variable the patch is inert = exact upstream behaviour;
#   that is the rollback path.
#
# 0013-force-fused-sdpa-head-dim-256.patch   (LOCAL, no upstream PR)
#   STILL NEEDED on mlx 0.32.4, for qL < 1024 only. Since mlx 0.32.3 (#4416)
#   the default dispatch runs head_dim 256 WITH an array mask through the fused
#   NAX kernel -- but only from qL >= 1024 (probed 2026-10-17 at kL 22,747:
#   qL 1024 fused by default, qL 1023 +964 MiB transient, qL 512 +450 MiB).
#   On roomy (PREFILL_STEP 2048) the patch is now redundant for full chunks;
#   it still matters for the last, shorter chunk of almost every prompt and
#   for lean (512). Before 0.32.3 the default never routed there at all.
#   Qwen3.8 has head_dim 256. mlx's default dispatch only permits fused full
#   attention for head_dim 64/80/128 -- the 16 full-attn layers therefore run on
#   the unfused graph and materialise a score transient of O(n_heads x qL x kL)
#   per layer. That is the actual reason PREFILL_STEP is a RAM lever here.
#   mlx 0.32.2 (PR #4185) restores the 192/256 kernels, reachable ONLY via
#   force_fused=True; the default dispatch still does not route there. The PR
#   justifies this explicitly by saying only the runtime knows its memory
#   budget -- which applies here.
#   Narrowly scoped: only qL > 1 (prefill/verify, not decode), only head_dim
#   192/256, only without sinks.
#
#   REWRITTEN 2026-09-02, AND IT ONLY STARTED WORKING ON THE SERVER THEN.
#   The old condition also required "no array mask", and that excluded exactly
#   the production case: the server runs every request through the batching
#   generator, whose BatchKVCache.make_mask() ALWAYS returns an array (it
#   encodes left_padding) and never the "causal" string. The patch was applied,
#   the start banner said "fused", and all 16 layers ran unfused. force_fused
#   handles array masks perfectly well -- the restriction was unfounded.
#   MEASURED through the patched entry point with the real server mask,
#   24 q-heads / 4 kv-heads / head_dim 256, bf16, per layer:
#     qL=2048 / kL=22747   unfused 2362 MiB, 83.9 ms -> fused 205 MiB, 68.7 ms
#     qL= 512 / kL=22747   unfused  675 MiB, 20.6 ms -> fused 136 MiB, 17.2 ms
#   Numerically the fused kernel is the better one (max error against an fp32
#   reference 0.0011 vs 0.0050): it accumulates in fp32 instead of materialising
#   the scores in fp16. Verified for a left-padded B=2 batch as well.
#   The start script's FUSED_OK probe was rewritten with it -- it used to ask
#   only whether mlx knows the force_fused argument, which said nothing about
#   whether the path is taken.
#
#   THE REFUSAL SET, AND WHY IT IS KEYED BY SHAPE: there is a narrow hole in the
#   kernel coverage, measured on mlx 0.32.2 at GQA factor 6 / head_dim 256 --
#     qL <= 5 fused (sdpa_vector wants qL x GQA <= 32) / qL 6,7,8 NO KERNEL /
#     qL >= 12 fused
#   -- and it sits where speculative verify runs. Until 2026-09-02 a single
#   throw set a global flag and the fused path was gone for the whole process,
#   including the qL=2048 prefills that carry the 2.1 GiB per layer.
#   _FORCE_FUSED_REFUSED is now keyed by (head_dim, dtype, mask kind, qL): one
#   refused shape disables one shape. DRAFT_BLOCK_SIZE=4 (the default) verifies
#   at qL 4-5 and stays clear of the hole; 7 or 8 lands in it.
#   INERT ON mlx < 0.32.2: the import probe falls to TypeError.
#   VERIFIED on mlx 0.32.0: _FORCE_FUSED == False, behaviour unchanged.
#   Rollback: QWEN38_FORCE_FUSED_SDPA=0
#   ON PR #3842 (fused head_dim 256 on NAX/M5, qL >= 1024): the win does NOT
#   depend on it. At qL=512 the fused path engages and saves 539 MiB per layer,
#   so PROFILE=lean is not cut off from it.
#   UPSTREAM: mlx PR #4416 (merged 2026-09-02, unreleased) routes head_dim 256
#   with an array mask through the DEFAULT dispatch. Once that is in a release,
#   the array-mask half of this patch is redundant; the force_fused half is not.
#
# 0014-quantized-kv-start-uniform.patch   (LOCAL, no upstream PR)
#   quantized_kv_start applied on the batch path only for TurboQuant. On the
#   uniform path -- i.e. --kv-bits without --kv-quant-scheme turboquant, our
#   default -- quantisation happened from token 0, regardless of what
#   --quantized-kv-start said.
#   MEASURED with _make_cache(kv_bits=8, quantized_kv_start=8192):
#     without patch  prefill_length=1000  -> BatchQuantizedKVCache  (wrong)
#     with    patch  prefill_length=1000  -> BatchKVCache           (f16)
#                    prefill_length=20000 -> BatchQuantizedKVCache
#   UNTIL 2026-09-07 THIS PATCH COULD NOT FIRE ON A SERVER WITH A DRAFTER, and
#   neither could --kv-bits itself. make_speculative_prompt_cache returned the
#   model's plain dense cache at batch_size == 1 and dropped the _make_cache
#   factory that carries kv_bits -- upstream issue #2093, which we confirmed
#   here from the safetensors headers of our own APC snapshots (all 16
#   full-attention layers stored dense while the banner advertised 32 KiB/token).
#   mlx-vlm 0.7.0 ships #1822, which removes that bypass: every drafter now
#   builds its prompt cache through make_cache. So this patch, and KV
#   quantisation in general, became reachable on this setup with that release.
#   STILL UNMEASURED, and deliberately so: once quantisation actually engages,
#   attention takes the hasattr(cache, "bits") branch and never reaches the
#   fused kernels of patch 0013. Upstream #2163 reports what that path then does
#   at long context -- the full L x S score matrix in one allocation, a higher
#   peak than f16 below ~50k, and OOM at 200k -- on this exact model and these
#   versions. Measure before enabling; do not set it as a profile default.
#
#   AFFECTS PROFILE=lean in normal operation: KV_BITS=8 is the default there.
#   INERT ON PROFILE=roomy, which is what this machine runs: _KV_BITS is empty
#   there, so no quantized cache is ever built and this patch has nothing to
#   do. It becomes load-bearing the moment the KV_BITS A/B below is run.
#   CORRECTED 2026-09-21: this used to say "since DFlash 2 became the default
#   the start script sets MLX_VLM_SPECULATIVE_BATCH=1". It does not, and has
#   not since 2026-08-28 -- see start-mlx_qwen3.8.sh, where the export was
#   removed together with patch 0021. mlx-vlm 0.7.2 does not read the variable
#   anywhere (only MLX_VLM_SPEC_BATCH_COALESCE_MS exists). What actually makes
#   the batch path reachable at MAX_NUM_SEQS=1 is #1822, in 0.7.0: every
#   drafter now builds its prompt cache through make_cache.
#   VERIFIED ON 0.7.2: make_speculative_prompt_cache() is a one-liner,
#   `return make_cache(lm, left_padding)`, with no batch_size == 1 shortcut.
#   Rollback: QUANT_KV_START=0
#
# 0015-optional-fused-quantized-linears.patch   (LOCAL, no upstream PR)
#   _fused_quantized_linears() concatenates the QKV and MLP weights of each layer
#   into a fused tensor and attaches it to the module as
#   _qwen3_5_fused_decode_linears permanently -- a SECOND copy of the quantized
#   weights. Not a leak, an optimisation nobody releases.
#   This was the fixed memory floor: it appears on the FIRST generation, is
#   independent of context length (16 tokens trigger it just as much as 44,452)
#   and never comes back. Found with a probe around mx.eval:
#     8.71 GiB cumulative, n=128, language.py:1098 _target_verify_quantized_linears
#   MEASURED, idle after 5 requests on a 40 GiB working set:
#                        with fusion   without fusion   decode (mean of 5 each)
#     with spec decode     26.00 GiB       17.00 GiB     26.1 vs 25.7 tok/s
#     without spec decode  17.08 GiB       14.96 GiB     18.4 vs 18.2 tok/s
#   9 GiB against 1.5%, and the spread of the decode series overlaps completely.
#   The patch does NOT change behaviour by itself -- the default stays upstream.
#   The fusion is switched off by the start script via QWEN38_FUSED_LINEARS=0.
#   REBASED 2026-08-25: upstream renamed the function to
#   _decode_quantized_linears_fused in 0.6.16.
#   REANCHORED 2026-09-17 INTO A DIFFERENT FILE. 0.7.1 lifted the function out of
#   models/qwen3_5/language.py into the shared speculative/ops/linear.py, and the
#   module attribute lost its prefix with it (_qwen3_5_fused_decode_linears ->
#   _fused_decode_linears). The body is otherwise unchanged, so the patch is the
#   same two lines in a new place. Two consequences worth knowing:
#     - The switch is no longer qwen3_5-specific. Every model routed through
#       _target_verify_linears now sees it. That is harmless because it is opt-in
#       and off by default upstream, but it is no longer a Qwen-local lever.
#     - The old anchor is the dangerous part. Against models/qwen3_5/language.py
#       hunk 1 (import os) still applies while hunk 2 does not, so a --forward
#       apply outside this script leaves a tree that looks patched and has an
#       INERT switch -- the exact failure mode patch 0013 sat in for six weeks.
#       This script dry-runs the whole patch first and reports CONFLICT instead,
#       and the start script greps the NEW path for the marker.
#   The floor itself is still NOT fixed upstream: there is no opt-out in
#   speculative/ops/linear.py, checked on main @ 548b09b.
#   VERIFIED 2026-09-17 through the real entry point: with fusable 4bit linears
#   the default path fuses and attaches _fused_decode_linears; with
#   QWEN38_FUSED_LINEARS=0 it returns None, attaches nothing, and the outputs of
#   _target_verify_linears are bit-identical (max abs diff 0.0).
#   Rollback: QWEN38_FUSED_LINEARS=1
#
# 0016-apc-optional-system-ram-probe.patch   (LOCAL, no upstream PR)
#   QWEN38_APC_SYSTEM_RAM=0 makes apc._free_ram_bytes() return None, its
#   documented "don't know -- proceed". APC memory admission then budgets
#   against the Metal working set alone (working set - active, less the
#   reserve) and no longer against free+inactive from vm_stat.
#   WHY: since 0.7.12 (#2645) a request that fails admission while it is alone
#   gets HTTP 500 "The request cannot fit the APC prefill memory budget even
#   alone. Reduce the context length or memory reserve." instead of a cold
#   prefill. On 2026-11-21 that hit production: Qwen3.8 on :8888, a pi session
#   at 48,015 tokens, one second after its 43,922-token turn had completed, and
#   again on the retry after a server restart.
#   MEASURED 2026-11-21 (48 GB, working set 40 GiB, 16 GiB of weights, a VM and
#   Safari running; vm_stat every 1.5 s next to the server):
#     idle                         wired  3.1 GiB   free+inactive 21.6 GiB
#     3 s into a 15k request       wired 23.0 GiB   free+inactive 11.8 GiB
#     rest of that request         wired ~25  GiB   free+inactive 8.5-9.5 GiB
#   The request allocated under 1 GiB. The difference is the server's own
#   weights: "inactive" while idle, wired by the first GPU eval, unwired again
#   within seconds of the last one. The cohort check in
#   generate/ar.py:_admit_prefill runs after the restore has evaluated
#   (snapshot loaded and expanded, +5.9 GiB at 48k), so it always reads the low
#   value, and it asks for reserve + 2 x row on top of that: 4.00 + 6.16 =
#   10.16 GiB at 48,023 tokens (row = 67.3 KiB/token, replayed against the real
#   snapshot with the mlx_vlm classes). The Metal side had 16-18 GiB free.
#   A/B ON THE LIVE SERVER, the same two requests sent back to back:
#     probe on    43,920 cold ok (115.9 s)   47,908 follow-up  HTTP 500 in 0.7 s
#     probe off   43,920 hit    (1.4 s)      47,908 follow-up  ok in 14.1 s,
#                                            cached 43,919, peak 25.6 GiB
#     probe off   59,988 cold ok (166.9 s)   63,998 follow-up  ok in 17.8 s,
#                                            cached 59,987, peak 30.7 GiB
#   WHAT THE PROBE DID NOT PROTECT: a cold request is checked while the weights
#   still count as available. The cold 43,920-token prefill passed seconds
#   before its follow-up was rejected, and on 11-06 a cold 60k passed
#   (../docs/upstream-2026-11-06.md). It turned away the cheap follow-ups and
#   let the expensive cold prefills through.
#   WHAT IS LOST: the low_ram gate of the disk tier (APC_DISK_MIN_FREE_RAM_GB)
#   reads the same probe and is inert with it. And, from the code, not
#   measured: _make_room() clears the MLX buffer cache on "headroom <
#   required", which is rarer now.
#   AT 64k THIS MACHINE IS AT ITS EDGE: during the 63,998-token follow-up wired
#   peaked at 40.4 GiB, free+inactive fell to 1.07 GiB and swap grew from 6.7
#   to 10.4 GB (MLX active+cache up to 37.1 GiB, 8.5 GiB of it buffer cache).
#   The patch does not create that state -- a cold 60k was admitted before --
#   but it no longer stops a follow-up from entering it. The Metal-side reserve
#   (working set / 10) stays in force.
#   NOT PATCHED, seen on the way: the cohort check calls memory_plan.prepare()
#   without crediting the restored row, although the lookup that produced it
#   does (reserve_bytes(size)). At 48k it demands 6.16 GiB where 3.08 GiB are
#   still to come.
#   The default stays upstream behaviour; start-mlx_qwen3.8.sh sets the
#   variable (APC_SYSTEM_RAM, default 0). The other start scripts do not.
#   Rollback: APC_SYSTEM_RAM=1
#   CHECK AFTER EVERY mlx-vlm UPDATE: ./verify-apc-followup.py -- two turns back
#   to back at 44k -> 48k and 60k -> 64k on a throwaway server, about six
#   minutes, exit status 1 when a follow-up is rejected or prefilled again.
#   Since the evening of 2026-11-21 the start script also caps mlx's buffer
#   cache (MLX_CACHE_LIMIT_GB=2): 8.4 GiB of the 64k peak above were freed
#   buffers. With the cap that follow-up peaks at 30.8 GiB active+cache, wired
#   33.5 GiB, and swap does not grow.
#
# 0052-qwen4-plain-control-strings.patch   (LOCAL, no upstream PR; on upstream qwen4, 0.8.3)
#   Control strings inside message data stay plain text. Qwen4's reference
#   encoder (encoding_qwen4.py, remote code, never run here) tokenizes content,
#   reasoning, tool-call bodies and tool schemas with special tokens switched
#   off. mlx-vlm renders the Jinja template of tokenizer-compat/ to one string
#   and tokenizes that, so "<think>", "<|im_end|>" or "<tool_call>" inside a
#   tool result became the control tokens themselves; the template's header
#   says so ("no anti-injection"). An agent that reads a chat template, a
#   server log or this file got a turn boundary in the middle of its tool
#   result. 12 of 88 text files of this repository contain such strings.
#   HOW: models/qwen4/data_marker.py. Before rendering, Qwen4Processor puts
#   U+FDD0 (a Unicode noncharacter) after the first character of every control
#   string in the data fields, which hides it from the tokenizer's added-token
#   matcher. A Replace normalizer on the tokenizer removes the mark again;
#   added tokens are matched before normalization, so BPE sees the original
#   characters as text. Prompts without such strings tokenize as before.
#   install() refuses, and leaves the tokenizer alone, if its self-test fails.
#   ROLLBACK: QWEN4_PLAIN_CONTROL_STRINGS=0 in the server's environment.
#   VERIFIED 2026-12-04, without weights: the example of the release's
#   README-tokenizer.md now gives the reference encoder's 36 token ids (stock
#   tokenization differs); a tool conversation without control strings gives
#   the ids of the untouched tokenizer; with hostile strings in every data
#   field the prompt carries the template's 20 control tokens instead of 111;
#   88 repository files as user content match "plain BPE between two template
#   control tokens". On the server: the 30k greedy fingerprint is unchanged,
#   and a user line with four control strings costs 67 prompt tokens, not 60.
#   NOT COVERED: (1) Output. The server splits reasoning from content, and
#   parses tool calls, on the decoded TEXT. A model that now reads "</think>"
#   as text can also write it as text, and the splitter cuts there (seen in
#   the smoke test: the rest of the reasoning landed in content). (2) Segment
#   boundaries. The reference encoder tokenizes every data field on its own;
#   a flat string lets BPE merge across the edge, e.g. a tool result's last
#   "\n" with the template's "\n". Ids there still differ from training.
#   CREATES a file (data_marker.py) and changes processing_qwen4.py, which
#   upstream ships since 0.8.3: the hunk applies there without fuzz
#   (checked 2026-12-06, when 0051 went).
#
# 0053-qwen4-qsa-unsliced-kernel-inputs.patch   (LOCAL, no upstream PR; on upstream qwen4, 0.8.3)
#   Decode no longer copies the whole KV cache on every step. Qwen4's sparse
#   attention reads 2048 selected tokens whatever the context length, but the
#   decode rate fell in a straight line with the context: warm, 300 tokens,
#   71 t/s at 1k, 53 at 20k, 44 at 40k, 37 at 62k, and 26 / 22 t/s on a
#   follow-up turn at 96k / 128k. That is 0.2 ms more per token for every
#   1000 tokens of context.
#   CAUSE: KVCache.update_and_fetch returns self.keys[..., :n, :], a prefix
#   of a buffer that grows in steps of 256. With two KV heads that prefix is
#   not contiguous, and qsa_sparse_attention calls mx.contiguous() on it: a
#   copy of all keys and all values, in each of the ten attention layers, for
#   every generated token. Measured on synthetic arrays of the model's shape:
#   the kernel takes 0.19-0.25 ms per layer on a contiguous array at any
#   length, and 0.70 / 1.19 / 2.17 ms on the slice at 20k / 62k / 128k.
#   HOW: dispatch_qsa_attention hands the kernel the cache's own buffers
#   (_cache_buffers). The kernel finds a row through k_size, which becomes the
#   buffer's capacity, and it never reads at or past query_end, so it reads
#   the same values at the same places. Applies only to KVCache and
#   BatchKVCache, and only while the buffer is longer than its content; a
#   prefill step that fills the buffer exactly goes the old way.
#   ROLLBACK: QWEN4_QSA_UNSLICED=0 in the server's environment.
#   VERIFIED 2026-12-04: attention output bit-identical on synthetic caches
#   (KVCache and BatchKVCache, 9k and 62k, three decode steps each); greedy
#   text at 30k identical with and without (hash 87fdbc8dedc5, cold and warm).
#   MEASURED (M5 Pro / 48 GB, mains, mlx 0.32.4; warm = exact-APC hit, cold =
#   decode right after the prefill; 300 tokens, two pairs each; before -> after):
#     context    warm t/s        cold t/s
#     1k         71 -> 69        58-61 -> 55-61
#     20k        53 -> 62        45-48 -> 52
#     40k        44 -> 60        36-38 -> 48-51
#     62k        37 -> 56        33-34 -> 48-49
#     96k        follow-up turn  26 -> 42
#     128k       follow-up turn  22 -> 39
#   What is left of the slope is mostly the indexer: update_indexer appends to
#   index_keys by concatenation on every step (0.27 ms per layer at 62k).
#   NOT RE-MEASURED after the change: the prefill. It is slower in the "after"
#   run from 62k up (52.9 -> 60.7 s for a cold 62k prompt), on a machine that
#   had been under load for twenty minutes; the patch leaves a prefill step
#   that fills the buffer exactly on the old path. See the A/B below.
#
# 0011-role-compat-developer-to-system.patch   (LOCAL, no upstream PR)
#   Qwen3.8's chat_template accepts only system/user/assistant/tool and calls
#   raise_exception('Unexpected message role.') on anything else -- an HTTP 500.
#   The request schema, however, allows developer as well
#   (server/schemas.py), and that intersection lets EXACTLY ONE role through
#   validation and into the template's exception: 'developer'. Everything else
#   (function, session_meta, admin) is rejected by the schema with a 422 and
#   never reaches the template.
#   The patch remaps developer -> system, and function -> tool, in
#   prompt_utils.py before apply_chat_template. Both mappings are the roles'
#   own history, not a guess: 'developer' is OpenAI's newer name for the system
#   role, 'function' the predecessor of 'tool'. developer is only remapped when
#   the template does not know the role itself (Qwen3.6 does and treats it as
#   system). Anything else still throws, deliberately, so real errors stay
#   visible. A remap logs once at INFO.
#   CHECKED ON 0.7.2: clean prompt_utils.py has no developer handling at all.
#   The ("system", "developer") in server/openai.py is a different path -- it
#   folds API `instructions` into a leading system message and does not touch
#   the chat-completions template route our clients use.
#   Rollback: MLX_VLM_ROLE_COMPAT=0
#
# 0012-decode-progress-cumulative-rate.patch   (LOCAL, no upstream PR)
#   Diagnostics only, no behaviour change. `rate=` in "Decode progress" was the
#   INSTANTANEOUS rate, emitted_tokens / (now - previous_token_at). Under
#   speculative decoding a whole accepted block is emitted back to back in
#   microseconds, so 17% of all lines reported > 1000 tok/s (peak 162153),
#   alternating with values far too low, and contradicting the elapsed= on the
#   same line. `rate=` is now the cumulative decode rate -- the same number as
#   in "Decode completed" -- and the instantaneous one stays as `inst=`.
#   Upstream has _token_window_rate() (a windowed rate), which is not the same
#   thing and is not what the progress line prints.
#   The one patch here that is pure convenience: nothing breaks without it,
#   the log just stops being readable under a drafter.
#
# 0041-dflash2-guard-invalid-bonus-token.patch   (LOCAL, no upstream PR)
#   Successor to 0022. Rebased on 2026-08-25 onto the upstream DFlash 2 from
#   PR #2014: the guard now sits in draft_block() of
#   speculative/drafters/dflash2/dflash2.py.
#   CAREFUL: speculative/drafters/qwen3_dflash/dflash.py still exists in 0.6.16
#   and is the v1 drafter. The patch applied cleanly there too -- and would have
#   been inert, guarding a path DFlash 2 no longer takes.
#   Content unchanged: for values outside the int64 range, mx.array() throws only
#   "RuntimeError: std::bad_cast", without the value, without an index
#   (reproducible with mx.array([[2**63]], dtype=mx.int32)). That is exactly how
#   a request died after 250 tokens on 2026-08-20 at 10:07. The guard checks
#   against vocab_size and names the value.
#   Deliberately no clamping: a silently replaced token corrupts the output.
#   CHECKED: PR #1959 does NOT have this guard -- the spot is open upstream.
#
# ── FOREIGN UPSTREAM PRs (cherry-picked) ─────────────────────────────────────
# Other people's bugfixes that are still open upstream. As soon as they are
# merged, this script reports "CONFLICT" -- remove them then, which is exactly
# what happened to 0031 and 0034 with the 0.7.0 release, and to 0033 on
# 2026-09-17.
# 0030-pr1956-speculative-quantized-kv.patch   (PR #1956, @Codcore, open)
#   "Fix speculative decoding against a quantized KV cache".
#   REPRODUCED HERE: with KV_BITS=8 and MAX_NUM_SEQS=2, two parallel requests die
#   with HTTP 500 and
#     AttributeError: 'tuple' object has no attribute 'shape'
#   The verify path assumes keys is ONE array; a quantized cache yields a tuple.
#   With the patch the same two requests run through correctly.
#   REBASED 2026-08-25: PR #2014 moved the verify path out of
#   models/qwen3_5/language.py into models/qwen3_5/speculative_verifier.py. The
#   bug moved with it -- speculative_verifier.py:1269 still does keys.shape[-2]
#   on something that is a tuple under a quantized cache. Both #1956 and #1938
#   are still open.
#   CLASSIFICATION CORRECTED ON 2026-08-20 -- this used to say the patch was only
#   relevant at MAX_NUM_SEQS > 1. That held while MTP was the default; the batch
#   cache is built even at MAX_NUM_SEQS=1 as soon as KV_BITS is set. On
#   PROFILE=lean, KV_BITS=8 is the default -- so there this is NORMAL
#   OPERATION, not a precaution.
#   WORDING CORRECTED 2026-09-21: the route into the batch path is NOT an
#   MLX_VLM_SPECULATIVE_BATCH=1 the start script sets (it has not set it since
#   2026-08-28, and 0.7.2 does not read the variable). It is #1822 in 0.7.0,
#   which made every drafter build its prompt cache through make_cache.
#   AND THE DEFECT ITSELF IS GONE IN 0.7.2. models/base.py now carries
#   kv_sequence_length() and slice_kv_sequence(), whose docstrings name the
#   (packed, scales, biases) tuple and speculative target verification
#   explicitly; the keys.shape access this patch was written against no longer
#   exists in models/qwen3_5/speculative_verifier.py. #1938 and #1956 are
#   therefore no longer cherry-pick candidates -- upstream solved it its own
#   way. That is what unblocks the KV_BITS A/B; see patch 0014 above.
#   TWO PRs FOR THE SAME THING: #1956 (here) and #1938 ("Fix Qwen speculative
#   decoding with quantized batch cache") change the same two files with the same
#   content. Only one will merge -- this patch covers both.
#   BROADER THAN THIS PATCH (2026-09-11): issue #2033 got an independent
#   reproduction on the 0.7.0 release -- MTP drafter on a dense qwen3_5 6-bit
#   target, --max-num-seqs 8, f16 KV, NO --kv-bits anywhere. At concurrency 2 the
#   output degenerates into token_id=0 ('!') and comes back as HTTP 200 with
#   corrupt content, non-streaming included; the no-drafter control is correct at
#   concurrency 1, 2 and 4. So drafter plus concurrency corrupts on its own,
#   without the quantized cache this patch is about, and nothing above INFO is
#   logged -- a caller cannot detect it. PR #2197 was tested there and does NOT
#   fix it. That is the strongest argument yet for the start script refusing
#   MAX_NUM_SEQS > 1 outright instead of carrying a patch for it.
#
# ── CONSIDERED AND DECLINED ──────────────────────────────────────────────────
#
# 0035-issue2210-apc-single-row-plain  DECLINED 2026-09-10, before it was ever
#   written. Upstream issue #2210 (@felix-ab) ships a 25-line fix as a gist:
#   when the exact-APC hit restores exactly one row and no KV quantisation is
#   configured, return the plain single-row clone instead of merging it into
#   batch-aware caches, which stops the per-decode-token copy of the whole KV +
#   recurrent state.
#   MEASURED HERE on 0.7.0 (./measure-apc-warm-decode.py, 28,590 tokens, 300
#   decoded, temperature 0, PROFILE=roomy):
#     drafter on   warm/cold decode 1.003 (3 pairs) and 1.004 (2 pairs)
#     drafter off  warm/cold decode 0.645 (2 pairs) and 0.628 (2 pairs)
#   The second column of each row reverts 0010 and 0033 (0033 was still carried
#   then), i.e. the defect is upstream's and not an artefact of our own APC
#   patches. It is REAL on 0.7.0 --
#   and invisible on this server, because every profile runs a drafter and the
#   speculative path does not take the shortcut. A patch against a code path we
#   never execute is the same bad trade that removed 0032.
#   REVISIT IF: a profile ever ships ENABLE_SPEC_DECODE=0, or a release changes
#   which decode path the drafter takes. See docs/memory.md and
#   docs/issue-2210-comment-draft.md.
#
# ── DONE / OBSOLETE ──────────────────────────────────────────────────────────
#
# 0051-qwen4-backport.patch   REMOVED 2026-12-06 with the move to 0.8.3.
#   Carried upstream #2897 (Qwen4 / Qwen4-MoE) and #2901 (checkpoint loading,
#   n-gram rows from mmap) onto 25c51dd, from 2026-12-04. 0.8.3 ships both:
#   0051 applied to 0.8.1 gives 18 of its 20 files byte-identical to 0.8.3;
#   the other two (qwen3_vl/vision.py, prompt_utils.py) also carry unrelated
#   upstream changes since 0.8.1. Greedy hash of a 2k request on Qwen4,
#   old stack (0.8.1 + 0051/0052/0053) vs new (0.8.3 + 0052/0053):
#   5141c93d6c82 on both, cold and warm.
#
# 0035-pr2336-qwen35-singleton-kv-borrow.patch and
# 0036-qwen35-single-row-guard-no-sync.patch   REMOVED 2026-10-29 with the
#   move to 0.7.11. 0035 carried PR #2336 (fixes #2210: the qwen3_5 single-row
#   shortcut copied the whole KV prefix per decode token without a drafter;
#   warm/cold 0.658 -> 0.998 on 09-24). 0036 removed the per-step .item() sync
#   #2273 put into that shortcut (warm/cold 0.954 -> 1.001 on 10-17).
#   Upstream 08d552a2 ("Reuse single-row decode caches", in 0.7.11) keeps
#   decode out of the shortcut altogether (`h.shape[1] > 1`): the batch cache
#   decodes in place and keeps its buffers. 0035 still applied but borrowed
#   only at h.shape[1] == 1, i.e. never; 0036's second hunk no longer applied.
#   MEASURED 2026-10-29, 28,035 tokens, ENABLE_SPEC_DECODE=0, APC exact, AC:
#     0.7.11 as released:          cold 15.32/15.48, warm 14.86/14.90 (0.966)
#     0.7.11, guard removed, +0035/0036: cold 15.32/15.49, warm 15.57/15.69 (1.015)
#   So the patches still buy ~5% warm decode, but only by undoing 08d552a2,
#   and that breaks its new test test_qwen3_5_single_row_decode_retains_batch_
#   cache (6 cases: logits equal, but the cache objects are replaced per step,
#   which the 0.7.11 compaction/checkpoint code may rely on). Accepted the 3.5%
#   instead. REVISIT IF: a fix keeps the cache owners AND the warm rate -- the
#   remaining gap is in the batch decode path, not in the shortcut.
#
# 0050-kolibri1-model.patch   REMOVED 2026-10-17 with the move to main @
#   b8bf04c. Added mlx_vlm/models/kolibri1/ (Aleph-Alpha/Kolibri-1), ported
#   from aleph_alpha_inference/kolibri1.py and matched to an independent numpy
#   forward to 1e-5. Upstream #2423 (merged 2026-10-06) ships its own; on our
#   3-bit checkpoint both give bit-identical logits (three prompts, re-checked
#   on mlx 0.32.4). The implementation itself moved to ../kolibri1/, because
#   the conversion and quality tools need its FP8 dequant and parameter names.
#
# 0033-pr2072-apc-ownership-transfer-peaks.patch   REMOVED 2026-09-17 with the
#   move to main @ 548b09b. Carried PR #2072 ("Reduce exact APC ownership-
#   transfer peaks"), added 2026-09-04 against a measured failure: the exact-APC
#   snapshot store cloned the live prompt cache and evaluated the copy, a second
#   1.97 GiB of KV at a 32,256-token prompt, asked for while the working set
#   stood at 95%. Three OOMs in two days sat at that call site -- the trace is in
#   the APC_ENTRIES block of start-mlx_qwen3.8.sh.
#   #2072 itself is STILL OPEN upstream. It was replaced anyway, by #2182 and
#   #2262, which attack the same peak from the other end: the manager now sizes
#   a snapshot before deciding, keeps at most memory_max_bytes resident, and
#   spills anything larger straight to disk -- explicitly "without a second full
#   snapshot just to spill", which is the sentence #2072 was carried for.
#   THE EVIDENCE IS IN THE REJECTS, and it is why this is a deletion and not a
#   reanchor:
#     against the 0.7.1 tag   2 of 13 hunks fail
#     against main @ 548b09b  5 of 13 hunks fail, across all four files
#       (apc.py 1/5, apc_adapters.py 2/3, apc_coordinator.py 1/2, ar.py 1/3)
#   The ar.py hunk failed because upstream now contains it VERBATIM: 0.7.1 calls
#   coordinator.store_checkpoint(self.prompt_cache, batch_idx=...) and lets
#   snapshot_prompt_cache_row(..., clone=False) do the extraction, which is
#   exactly what the patch rewrote that call site into. The rest of #2072 was
#   overwritten by the #2262 planner rewrite. Reanchoring five hunks onto code
#   that is being rewritten weekly, for a peak the rewrite already bounds, is
#   the wrong trade.
#   WHAT IS LOST, honestly: #2072's per-layer requantise-on-restore and the
#   no-copy promotion of a consumed single KVCache row are NOT upstream. If the
#   restore path ever shows a peak again, that is where to look first.
#   THE OPEN QUESTION IT LEAVES BEHIND is unchanged and still unanswered: the
#   immediate lever against those OOMs was APC_ENTRIES 3 -> 2, and whether the
#   3 can come back is now a question about the #2182 resident ceiling
#   (4.0 GiB here) rather than about this patch. Measure before raising it.
#   It lives in this repository's git history.
#
# 0031-pr1835-recurrent-cache-no-trim.patch   REMOVED 2026-09-07 with the move
#   to mlx-vlm 0.7.0. Carried PR #1835 (@kylesyx), which upstream CLOSED UNMERGED
#   on 2026-09-03 in favour of #2152 -- a narrower one-line fix in the same
#   function, which the release contains: dispatch.py now reads
#   `c.is_trimmable() and _cache_fully_retained(c)`.
#   Note what was lost with the broader PR: #2152 still sits behind `if n_drop`,
#   so a bare ArraysCache or a CacheList with no top-level offset collapses
#   cached_len to 0, skips the guard and is accepted for reuse. kylesyx had
#   covered that; upstream took the narrow fix. Not our server path, but the
#   hole is now unowned.
#
# 0034-pr2090-packed-apc-checkpoints.patch   REMOVED 2026-09-07 with the move to
#   mlx-vlm 0.7.0, which contains PR #2090. It lived exactly five days and never
#   ran in production: it landed on 09-04, and the server that would have used it
#   was started before it. Its whole point -- exact-APC snapshots staying packed
#   instead of being dequantized on store -- is now the release behaviour.
#
# 0032-pr2096-chunked-prefill-drafter-priming.patch   REMOVED 2026-09-04,
#   one day after it was added. Carried upstream PR #2096 ("Prime speculative
#   drafters from the whole prompt during chunked prefill"), which is still open.
#   It works, and it was still the wrong trade for this machine.
#   MEASURED 2026-09-03 (n=12 per arm, one server restart each, 400 generated
#   tokens, temperature 0): acceptance 48.2% -> 54.7%, +6.5 pp pooled, Welch
#   t = 6.34, and target passes per 400 tokens down about 6%. Decode throughput
#   did NOT move: -3.2% / +1.0% / +1.2% across 1024/4096/8192, inside the noise.
#   The unchunked 1024 control improved too (+5.3 pp), which upstream's framing
#   does not predict -- the patch also routes speculative_prompt_ids differently
#   and that applies to every prompt.
#   WHAT KILLED IT was the memory side, which was never measured before it went
#   in. DFlash captures five target layers (5, 19, 33, 47, 61) at hidden_size
#   5120, i.e. 50 KiB per token across them in bf16. Without the patch only the
#   final chunk is captured (~100 MiB). With it, every chunk's capture is held
#   and then concatenated by splice_prompt_hidden:
#     32,256 tokens  ~1.5 GiB held, ~3 GiB through the concatenation
#     65,536 tokens  ~3.1 GiB held, ~6 GiB
#   On a machine running at 95% of its working set that is decisive, and the OOM
#   on 2026-09-03 21:39:18 sits exactly at its mx.eval(chunk_hidden) in
#   prompt_step(). +6.5 pp acceptance, no throughput, 1.5-3 GiB of peak: a bad
#   trade here. Reopen it when memory is not the binding constraint.
#   It lives in this repository's git history.
#
# 0040-pr1959-dflash2.patch   REMOVED 2026-08-25.
#   Carried upstream PR #1959 ("Add DFlash 2 speculative decoding"). That PR was
#   CLOSED UNMERGED on 2026-08-24 in favour of PR #2014, which landed in
#   mlx-vlm 0.6.16 and ships DFlash 2 at speculative/drafters/dflash2/.
#   The patch conflicts against 0.6.16 and is not needed -- the feature is
#   upstream. It lives in this repository's git history.
#   Note that speculative/drafters/qwen3_dflash/dflash.py still exists in 0.6.16
#   and is the v1 drafter; do not probe it to detect DFlash 2.

# 0020-dflash2-qwen38.patch   REPLACED 2026-08-20 by 0040 (upstream PR #1959).
#   The own transcription from z-lab/dflash was correct -- including the codebook
#   rename that z-lab itself only canonicalised on 2026-08-18 with e128a7e and
#   that #1959 makes identical. It was replaced anyway: #1959 adds the exact
#   4bit M=4 verifier kernel and distribution-preserving rejection sampling.
#   It lives in this repository's git history.
#
# 0022-dflash-guard-invalid-bonus-token.patch   REPLACED 2026-08-20 by 0041.
#   Same guard, different place: since #1959, DFlash 2 builds the block in
#   DFlash2DraftModel.propose_block instead of DFlashDraftModel.draft_block.
#
# 0002-pr1901-apc-short-prompt.patch   REMOVED 2026-08-19 when upgrading to
#   mlx-vlm 0.6.15. Upstream PR #1901 was merged on 2026-08-15, i.e. three days
#   AFTER the 0.6.13 release -- which is why it was still needed in 0.6.13 and is
#   included from 0.6.14. Cross-checked by reverse dry-run against the 0.6.15
#   wheel: both hunks (apc.py, server/app.py) are in.
#   What it fixed: a prompt shorter than APC_EXACT_PREFIX_GUARD_TOKENS (16) made
#   the checkpoint length negative; clamped to 1, a ONE-TOKEN snapshot was stored
#   that matched the beginning of every later prompt. Since a new checkpoint is
#   only created when nothing was reused, that tenant never stored a usable one
#   again.
#   Signature in the log: cached_tokens=1 on large prompts.
#   MEASURED (M5 Pro, 48 GB): 13 requests with cached_tokens==1 = 1055 s of lost
#   prefill time, triggered by only 6 short prompts.
#   ANYONE GOING BACK TO 0.6.13 needs it again -- it lives in this repository's
#   git history.
#
# DELIBERATELY NOT INCLUDED:
#   The KV window patch (QWEN38_KV_WINDOW, a sliding window over the 16 full-attn
#   layers) from the 48 GB machine. It halves exactly the quantity that hurts on
#   32 GB, but was DISPROVED on 2026-08-17 with needle_hybrid.py: a needle
#   outside the window was lost and in the 40% case even hallucinated (8347
#   instead of 8342). Save memory here via KV_BITS=8 and a smaller context, not
#   via windowing.
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

PATCH_DIR="${0:A:h}"
VENV_PY="${MLX_VENV_PY:-$HOME/src/mlx/.venv/bin/python}"

[[ -x "$VENV_PY" ]] || { echo "ERROR: venv Python not found: $VENV_PY"; exit 1; }
SITE_PACKAGES=$("$VENV_PY" -c "import mlx_vlm, os; print(os.path.dirname(os.path.dirname(mlx_vlm.__file__)))" 2>/dev/null) \
  || { echo "ERROR: mlx_vlm is not importable in $VENV_PY."; exit 1; }

MODE="apply"
[[ "${1:-}" == "--revert" ]] && MODE="revert"
[[ "${1:-}" == "--check" ]]  && MODE="check"

echo "  site-packages: $SITE_PACKAGES"
echo "  mlx-vlm      : $("$VENV_PY" -c 'import importlib.metadata as m;print(m.version("mlx-vlm"))')"

patches=( "$PATCH_DIR"/*.patch(N) )
[[ ${#patches[@]} -gt 0 ]] || { echo "  No .patch files in $PATCH_DIR"; exit 0; }

# Reverting happens in REVERSE order. That mattered while 0041 sat on code that
# 0040 created: reverting 0040 first no longer found the expected context, the
# reverse dry-run failed, and the patch stayed in silently. 0040 is gone since
# 2026-08-25, so no patch currently depends on another -- the reverse order and
# the copy-based probe below are kept because the next stacked patch would
# reintroduce exactly that failure, and it fails quietly.
# (${(Oa)...} reverses.)
# IMPORTANT: revert_order stays a separate variable. Reversing `patches` itself
# would make the probe below reverse it a second time -- it would then check in
# apply instead of teardown order.
revert_order=( ${(Oa)patches} )

# ── Determine applied status ─────────────────────────────────────────────────
# The reverse dry-run alone is no longer enough now that patches sit on top of
# each other: 0041 lives IN THE MIDDLE of the code that 0040 creates. A reverse
# dry-run of 0040 then does not find its own context again and wrongly reports it
# as open -- whereupon a second run would try to apply it again and shout
# "CONFLICT".
# The status is therefore determined on a COPY that is torn down in reverse:
# 0041 first, after which 0040 stands free again. 15 MB, once per run.
_probe_dir=$(mktemp -d "${TMPDIR:-/tmp}/mlxvlm-probe.XXXXXX")
trap 'rm -rf "$_probe_dir"' EXIT INT TERM
cp -R "$SITE_PACKAGES/mlx_vlm" "$_probe_dir/"
typeset -A applied_map
for p in "${revert_order[@]}"; do
  if patch -R -p1 --dry-run --force -d "$_probe_dir" < "$p" &>/dev/null; then
    applied_map[${p:t}]=1
    patch -R -p1 --force -d "$_probe_dir" < "$p" &>/dev/null || true
  else
    applied_map[${p:t}]=0
  fi
done
rm -rf "$_probe_dir"
trap - EXIT INT TERM

[[ "$MODE" == "revert" ]] && patches=( "${revert_order[@]}" )

# Files a patch CREATES (hunk "@@ -0,0"). If upstream ships one of them, the
# patch must not run: macOS patch does not refuse a creation hunk on an
# existing file, it merges our content into upstream's and exits 0. Tested
# 2026-10-06 with 0050 on main after #2423: language.py 307 -> 590 lines, two
# `class LanguageModel`, Python silently keeps the second.
created_files() {
  awk '/^\+\+\+ /{f=$2; sub(/^b\//,"",f)} /^@@ -0,0 /{print f}' "$1" | sort -u
}

# A created file that exists is upstream's only if the installed wheel lists
# it in its RECORD. Otherwise it is OUR leftover: `uv pip install` removes what
# RECORD names and nothing else, so a file a patch created survives every
# reinstall. On 2026-12-06 (0.8.1 -> 0.8.3) the old 0052's data_marker.py sat
# there and the check above skipped 0052 as "landed upstream" -- while the new
# processing_qwen4.py came without the patch's hunk. Such a leftover is
# removed and the patch applied as usual.
_record=( "$SITE_PACKAGES"/mlx_vlm-*.dist-info/RECORD(N) )
in_record() {
  [[ ${#_record[@]} -gt 0 ]] || return 0   # no RECORD: assume upstream, as before
  grep -q "^${1}," "${_record[1]}"
}

for p in "${patches[@]}"; do
  name="${p:t}"
  applied=${applied_map[$name]}

  upstream_has=""
  leftovers=()
  if [[ $applied == 0 ]]; then
    for f in $(created_files "$p"); do
      [[ -e "$SITE_PACKAGES/$f" ]] || continue
      if in_record "$f"; then
        upstream_has="$f"; break
      fi
      leftovers+=( "$f" )
    done
  fi
  if [[ -z $upstream_has && ${#leftovers[@]} -gt 0 ]]; then
    for f in "${leftovers[@]}"; do
      if [[ "$MODE" == "apply" ]]; then
        rm -f "$SITE_PACKAGES/$f"
        echo "  removed leftover of an earlier $name (not in mlx-vlm's RECORD): $f"
      else
        echo "  note: $f is a leftover of an earlier $name (not in mlx-vlm's RECORD)"
      fi
    done
  fi

  case "$MODE" in
    check)
      if [[ -n $upstream_has ]]; then
        echo "  [upstream ]  $name  (mlx-vlm ships $upstream_has -- remove the patch)"
      else
        echo "  $([[ $applied == 1 ]] && echo '[ applied ]' || echo '[  open   ]')  $name"
      fi
      continue
      ;;
    revert)
      if [[ $applied == 1 ]]; then
        patch -R -p1 -V none -d "$SITE_PACKAGES" < "$p" >/dev/null
        echo "  reverted: $name"
      else
        echo "  not applied, skipped: $name"
      fi
      continue
      ;;
  esac

  if [[ $applied == 1 ]]; then
    echo "  already applied: $name"
    continue
  fi

  if [[ -n $upstream_has ]]; then
    echo "  ⚠️  SKIPPED: $name creates $upstream_has, which mlx-vlm now ships."
    echo "      The feature has most likely landed upstream; remove the file from $PATCH_DIR."
    continue
  fi

  if ! patch -p1 --dry-run -d "$SITE_PACKAGES" < "$p" &>/dev/null; then
    echo "  ⚠️  CONFLICT: $name cannot be applied."
    echo "      Usually means: the target file changed upstream."
    echo "      Check whether the effect has landed upstream in the meantime --"
    echo "      if so, remove the file from $PATCH_DIR, otherwise rewrite the patch."
    continue
  fi

  # -V none: macOS patch otherwise leaves a .orig next to every file it
  # touches, and they pile up in site-packages across upgrades (14 found on
  # 2026-10-17, some for patches long gone).
  patch -p1 -V none -d "$SITE_PACKAGES" < "$p" >/dev/null
  echo "  applied: $name"
done

[[ "$MODE" == "check" ]] && exit 0

# A patch that only partially applies against a changed upstream version shows
# up here.
if ! "$VENV_PY" -c "import mlx_vlm.apc, mlx_vlm.generate.ar" 2>/dev/null; then
  echo "  ⚠️  WARNING: mlx_vlm is NOT importable after patching."
  echo "      Roll back with:  $0 --revert"
  exit 1
fi
echo "  mlx_vlm importable -- ok."
