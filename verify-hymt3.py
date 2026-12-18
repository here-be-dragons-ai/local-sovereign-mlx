#!/usr/bin/env python3
"""Check hy_v3/ and a converted Hy-MT3 build against transformers.

The release is 60 GB of bf16 and does not fit into 48 GB, so the reference
runs a few layers at a time: the layers' tensors are written to a small
checkpoint under their original names, transformers loads it with its own
loader (which renames and fuses the expert weights) and runs its own forward
in fp32 on the CPU. Nothing of hy_v3/ is used there.

  sequences BUILD OUT.json
      Translation prompts in the model card's format, rendered with the chat
      template, and the build's greedy continuation of each. These token
      sequences are what the other commands run on.
  reference SRC OUT.json REF.npz     (needs torch and transformers >= 5.6)
      Hidden states after every layer and the logits, by transformers.
  port SRC REF.npz --seq OUT.json
      hy_v3/ with the original weights, fp32 on the CPU, layer by layer:
      each layer on the reference's input (per-layer error), and all layers
      in a row from the embedding (drift), then the logits. A per-layer error
      near 1e-3 in one layer with the drift still at 1e-6 is a tie in the
      router: seen in layer 37, one token whose 8th and 9th expert score
      3e-8 apart, where the two implementations pick differently.
  build BUILD OUT.json REF.npz
      The quantized build on the GPU against the reference logits, at the
      positions of the continuation: KL divergence and agreement of the most
      likely token.

    PY=~/src/mlx/.venv/bin/python
    SRC=$(ls -d ~/.cache/huggingface/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/*)
    BUILD=~/src/mlx/models/Hy-MT3-30B-A3B-MLX-6bit
    $PY verify-hymt3.py sequences $BUILD /tmp/hymt3-seq.json
    uv run --no-project --python $PY --with torch --with transformers==5.15.1 \\
        --with safetensors --with numpy \\
        python verify-hymt3.py reference $SRC /tmp/hymt3-seq.json /tmp/hymt3-ref.npz
    $PY verify-hymt3.py port $SRC /tmp/hymt3-ref.npz --seq /tmp/hymt3-seq.json
    $PY verify-hymt3.py build $BUILD /tmp/hymt3-seq.json /tmp/hymt3-ref.npz

The port runs on the CPU because Metal's matrix product is not exact enough
for a comparison in fp32: one row at a time and all rows at once differ by
1e-3 relative on an M5 Pro with mlx 0.32.4 (5e-7 on the CPU).
"""

import argparse
import importlib.util
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent

TEMPLATE = (
    "Translate the following text into {lang}. Note that you should only output the "
    "translated result without any additional explanation:\n\n{text}"
)
PROMPTS = [
    ("English", "今天天气真好，我们打算下午去公园散步，然后在湖边的小餐馆吃晚饭。"),
    ("German", "The committee postponed its decision until the next meeting because two members "
               "had not yet read the report."),
    ("English", "Die Seilbahn fährt bei Windgeschwindigkeiten über 70 km/h aus Sicherheitsgründen "
                "nicht; bitte beachten Sie die Durchsagen an der Talstation."),
    ("French", "Please restart the server after installing the update, and check the log file for "
               "error messages."),
    ("Chinese", "Der Vertrag tritt am ersten Januar in Kraft und verlängert sich automatisch um ein "
                "Jahr, sofern er nicht drei Monate vor Ablauf gekündigt wird."),
    ("Italian", "Wer rastet, der rostet – deshalb gehe ich jeden Morgen eine halbe Stunde laufen, "
                "auch wenn es regnet."),
    ("Polish", "Open-weight models can be downloaded and run offline, which removes the dependency "
               "on a provider's cloud service."),
    ("Japanese", "The quick brown fox jumps over the lazy dog."),
]


# ── shared ───────────────────────────────────────────────────────────────────
def kl_and_top1(ref, got):
    """Mean KL(ref || got) in nats and the share of positions with the same argmax."""
    def log_softmax(x):
        x = x.astype(np.float64)
        x = x - x.max(axis=-1, keepdims=True)
        return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))

    lr, lg = log_softmax(ref), log_softmax(got)
    kl = (np.exp(lr) * (lr - lg)).sum(axis=-1)
    return float(kl.mean()), float(kl.max()), float((ref.argmax(-1) == got.argmax(-1)).mean())


def rel(a, b):
    """||a - b|| / ||b|| over everything."""
    return float(np.linalg.norm(a.astype(np.float64) - b) / np.linalg.norm(b.astype(np.float64)))


def use_local():
    spec = importlib.util.spec_from_file_location("convert_hymt3", HERE / "convert-hymt3.py")
    conv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conv)
    return conv, conv.use_local()


# ── sequences: prompts and the build's greedy continuation ───────────────────
def cmd_sequences(args):
    import mlx.core as mx
    from transformers import AutoTokenizer

    import mlx_vlm.utils as u

    build = Path(args.build).expanduser()
    tok = AutoTokenizer.from_pretrained(build)
    model = u.load_model(build)
    lm = model.language_model
    stop = {tok.eos_token_id}
    out = []
    for lang, text in PROMPTS:
        prompt = TEMPLATE.format(lang=lang, text=text)
        ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True
        )
        ids = list(ids["input_ids"] if isinstance(ids, dict) or hasattr(ids, "keys") else ids)
        cache = lm.make_cache()
        logits = lm(mx.array([ids]), cache=cache).logits[:, -1]
        new = []
        t = time.time()
        for _ in range(args.max_tokens):
            nxt = int(mx.argmax(logits, axis=-1).item())
            if nxt in stop:
                break
            new.append(nxt)
            logits = lm(mx.array([[nxt]]), cache=cache).logits[:, -1]
        rate = len(new) / max(time.time() - t, 1e-9)
        text_out = tok.decode(new, skip_special_tokens=True)
        print(f"[{lang}, {len(ids)} + {len(new)} tokens, {rate:.0f} t/s] {text_out}")
        out.append({"lang": lang, "source": text, "ids": ids + new, "prompt_len": len(ids),
                    "translation": text_out})
    print("prompt as rendered:", repr(tok.decode(out[0]["ids"][: out[0]["prompt_len"]])))
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"wrote {args.out}: {len(out)} sequences, {sum(len(o['ids']) for o in out)} tokens")


# ── reference: transformers, a few layers at a time ──────────────────────────
def cmd_reference(args):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import HYV3ForCausalLM

    torch.set_grad_enabled(False)
    src = Path(args.src).expanduser()
    config = json.loads((src / "config.json").read_text())
    wmap = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    seqs = [s["ids"] for s in json.loads(Path(args.seq).read_text())]
    n = config["num_hidden_layers"]
    k = config.get("first_k_dense_replace", 1)
    types = config.get("mlp_layer_types") or ["dense"] * k + ["sparse"] * (n - k)

    handles = {}

    def tensor(key):
        shard = wmap[key]
        if shard not in handles:
            handles[shard] = safe_open(src / shard, framework="pt")
        return handles[shard].get_tensor(key)

    by_layer = {}
    for key in wmap:
        if key.startswith("model.layers."):
            by_layer.setdefault(int(key.split(".")[2]), []).append(key)

    hidden = None          # per sequence, the state after the layers done so far
    states = [[] for _ in seqs]
    logits = None
    for start in range(0, n, args.chunk):
        layers = list(range(start, min(start + args.chunk, n)))
        first, last = start == 0, layers[-1] == n - 1
        t = time.time()
        tensors = {}
        for i, l in enumerate(layers):
            for key in by_layer[l]:
                tensors[key.replace(f"model.layers.{l}.", f"model.layers.{i}.", 1)] = tensor(key)
        if first:
            tensors["model.embed_tokens.weight"] = tensor("model.embed_tokens.weight")
        if last:
            tensors["model.norm.weight"] = tensor("model.norm.weight")
            tensors["lm_head.weight"] = tensor("lm_head.weight")
        sub = dict(config, num_hidden_layers=len(layers), mlp_layer_types=[types[l] for l in layers])
        if not (first or last):
            # embedding and head are not used in between: keep them tiny
            sub["vocab_size"] = 8
            for key in [k for k in sub if k.endswith("_token_id")]:
                del sub[key]
        tmp = Path(tempfile.mkdtemp(prefix="hymt3-ref-"))
        try:
            (tmp / "config.json").write_text(json.dumps(sub))
            save_file(tensors, str(tmp / "model.safetensors"), metadata={"format": "pt"})
            del tensors
            model, info = HYV3ForCausalLM.from_pretrained(
                tmp, dtype=torch.float32, output_loading_info=True
            )
        finally:
            shutil.rmtree(tmp)
        allowed = {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}
        bad = (set(info["missing_keys"]) - allowed) | set(info["unexpected_keys"])
        if bad or info.get("mismatched_keys"):
            sys.exit(f"[ERROR] layers {layers}: transformers did not take the checkpoint as it is: "
                     f"{sorted(bad)[:6]} {info.get('mismatched_keys')}")
        model.eval()
        norm = model.model.norm
        model.model.norm = torch.nn.Identity()   # the final norm comes after the last layer only

        captured = []
        hooks = [layer.register_forward_hook(lambda m, i, o: captured.append(o[0] if isinstance(o, tuple) else o))
                 for layer in model.model.layers]
        new_hidden = []
        for s, ids in enumerate(seqs):
            captured.clear()
            if first:
                out = model.model(input_ids=torch.tensor([ids])).last_hidden_state
            else:
                out = model.model(inputs_embeds=hidden[s]).last_hidden_state
            assert len(captured) == len(layers)
            states[s] += [c[0].numpy().copy() for c in captured]
            new_hidden.append(out)
        hidden = new_hidden
        for h in hooks:
            h.remove()
        if last:
            logits = [model.lm_head(norm(h))[0].numpy().copy() for h in hidden]
        del model
        print(f"layers {layers[0]:2d}..{layers[-1]:2d} done in {time.time() - t:5.1f} s", flush=True)

    out = {"seq_lens": np.array([len(s) for s in seqs])}
    for s in range(len(seqs)):
        out[f"states_{s}"] = np.stack(states[s]).astype(np.float32)   # [layers, L, H]
        out[f"logits_{s}"] = logits[s].astype(np.float32)
    np.savez(args.ref, **out)
    print(f"wrote {args.ref}")


# ── port: hy_v3/ with the original weights, layer by layer ───────────────────
def cmd_port(args):
    import mlx.core as mx
    import mlx.nn as nn

    mx.set_default_device(mx.cpu)
    _, lang = use_local()
    src = Path(args.src).expanduser()
    config = json.loads((src / "config.json").read_text())
    cfg = lang.ModelConfig.from_dict(config)
    wmap = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    ref = np.load(args.ref)
    n_seq = len(ref["seq_lens"])
    shards = {}

    def tensor(key):
        shard = wmap[key]
        if shard not in shards:
            shards[shard] = mx.load(str(src / shard))
        return shards[shard][key]

    def load_into(module, prefix):
        weights = {k: tensor(k) for k in wmap if k.startswith(prefix)}
        weights = lang.LanguageModel.sanitize(SimpleNamespace(args=cfg), weights)
        module.load_weights([(k[len(prefix):], v) for k, v in weights.items()], strict=True)
        module.set_dtype(mx.float32)
        mx.eval(module.parameters())

    types = lang.mlp_layer_types(cfg)
    n = cfg.num_hidden_layers
    seqs = [s["ids"] for s in json.loads(Path(args.seq).expanduser().read_text())]

    embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
    embed.load_weights([("weight", tensor("model.embed_tokens.weight"))])
    embed.set_dtype(mx.float32)
    own = [embed(mx.array([ids])) for ids in seqs]
    mx.eval(own)

    worst = (0.0, -1)
    for l in range(n):
        t = time.time()
        layer = lang.DecoderLayer(cfg, types[l] == lang.DENSE)
        layer.eval()
        load_into(layer, f"model.layers.{l}.")
        per_layer, drift = [], []
        for s in range(n_seq):
            states = ref[f"states_{s}"]
            want = states[l]
            if l == 0:
                given = own[s]
            else:
                given = mx.array(states[l - 1])[None]
            got = layer(given, mask="causal")
            per_layer.append(rel(np.array(got[0]), want))
            own[s] = layer(own[s], mask="causal")
            mx.eval(own[s])
            drift.append(rel(np.array(own[s][0]), want))
        if max(per_layer) > worst[0]:
            worst = (max(per_layer), l)
        print(f"layer {l:2d} {types[l]:6s} per layer: max {max(per_layer):.2e}  "
              f"drift from the embedding: max {max(drift):.2e}  ({time.time() - t:4.1f} s)", flush=True)
        del layer

    norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    norm.load_weights([("weight", tensor("model.norm.weight"))])
    norm.set_dtype(mx.float32)
    head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
    head.load_weights([("weight", tensor("lm_head.weight"))])
    head.set_dtype(mx.float32)
    kls, tops, diffs = [], [], []
    for s in range(n_seq):
        got = np.array(head(norm(own[s]))[0])
        want = ref[f"logits_{s}"]
        kl, _, top = kl_and_top1(want, got)
        kls.append(kl)
        tops.append(top)
        diffs.append(float(np.abs(got - want).max()))
    print(f"worst single layer: {worst[0]:.2e} (layer {worst[1]})")
    print(f"logits after all layers: max abs diff {max(diffs):.2e}, "
          f"mean KL {np.mean(kls):.2e}, same top token {100 * np.mean(tops):.2f} %")


# ── build: the quantized checkpoint against the reference logits ─────────────
def cmd_build(args):
    import mlx.core as mx

    import mlx_vlm.utils as u

    build = Path(args.build).expanduser()
    seqs = json.loads(Path(args.seq).read_text())
    ref = np.load(args.ref)
    model = u.load_model(build)
    lm = model.language_model
    rows = []
    for s, seq in enumerate(seqs):
        ids, p = seq["ids"], seq["prompt_len"]
        got = np.array(lm(mx.array([ids])).logits[0].astype(mx.float32))
        want = ref[f"logits_{s}"]
        # position i predicts token i + 1: the continuation is predicted from p - 1 on
        sl = slice(p - 1, len(ids) - 1)
        kl, kl_max, top = kl_and_top1(want[sl], got[sl])
        ref_greedy = float((want[sl].argmax(-1) == np.array(ids[p:])).mean())
        kl_p, _, top_p = kl_and_top1(want[: p - 1], got[: p - 1])
        rows.append((kl, kl_max, top, ref_greedy, kl_p, top_p, len(ids) - p))
        print(f"{seq['lang']:9s} {len(ids) - p:3d} tokens: KL mean {kl:.4f} max {kl_max:.4f}, "
              f"same top token {100 * top:5.1f} %, reference picks the build's token {100 * ref_greedy:5.1f} %"
              f"  | prompt positions: KL {kl_p:.4f}, top {100 * top_p:5.1f} %")
    w = np.array([r[6] for r in rows], dtype=np.float64)
    mean = lambda i: float((np.array([r[i] for r in rows]) * w).sum() / w.sum())  # noqa: E731
    print(f"all {int(w.sum())} continuation tokens: KL mean {mean(0):.4f}, max {max(r[1] for r in rows):.4f}, "
          f"same top token {100 * mean(2):.2f} %, reference picks the build's token {100 * mean(3):.2f} %")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sequences")
    p.add_argument("build")
    p.add_argument("out")
    p.add_argument("--max-tokens", type=int, default=96)
    p = sub.add_parser("reference")
    p.add_argument("src")
    p.add_argument("seq")
    p.add_argument("ref")
    p.add_argument("--chunk", type=int, default=2, help="layers per transformers model (2.4 GB each in fp32)")
    p = sub.add_parser("port")
    p.add_argument("src")
    p.add_argument("ref")
    p.add_argument("--seq", required=True, help="the sequences file the reference was made from")
    p = sub.add_parser("build")
    p.add_argument("build")
    p.add_argument("seq")
    p.add_argument("ref")
    args = ap.parse_args()
    {"sequences": cmd_sequences, "reference": cmd_reference, "port": cmd_port, "build": cmd_build}[args.cmd](args)


if __name__ == "__main__":
    main()
