#!/usr/bin/env python3
"""Convert tencent/Hy-MT3-30B-A3B (bf16, model_type hy_v3) to a quantized MLX checkpoint.

Runs on this repository's own package hy_v3/: use_local() loads it as
mlx_vlm.models.hy_v3 for this process. mlx-vlm has no hy_v3, so the build
carries its model code: hy_v3.py, the package as one module, named by
"model_file" in config.json. mlx-vlm (0.8.0) loads the model from there, so
the build runs on a stock server. After a change to hy_v3/, --code-only
writes it into an existing build again.

Recipe, sized for 48 GB (weights of 30.06B parameters):
  routed experts       6 bit, group 64   (28.39B parameters)
  everything else      8 bit, group 64   (attention, shared experts, the dense
                                           MLP of layer 0, embedding, lm_head)
  router (mlp.gate)    bf16; expert_bias stays fp32
That gives 24.9 GB. The macOS default working set on 48 GB (about 32 GiB) is
enough for it, the wired limit need not be raised.

Other recipes:
  --expert-bits 4 --other-bits 6    17.4 GB
  --expert-bits 8 --other-bits 8    32.0 GB, needs iogpu.wired_limit_mb=40960

Usage:
  ./convert-hymt3.py tencent/Hy-MT3-30B-A3B ~/src/mlx/models/Hy-MT3-30B-A3B-MLX-6bit
  ./convert-hymt3.py <directory of the release> <dst>

A repository id is looked up in the Hugging Face cache; nothing is downloaded.
"""

import argparse
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_TYPE = "hy_v3"

EXPERT_BITS = 6
OTHER_BITS = 8
GROUP_SIZE = 64


def make_predicate(expert_bits, other_bits):
    def predicate(path, module):
        if path.endswith("mlp.gate"):
            return False
        if ".mlp.experts." in path:
            return {"group_size": GROUP_SIZE, "bits": expert_bits, "mode": "affine"}
        return {"group_size": GROUP_SIZE, "bits": other_bits, "mode": "affine"}

    return predicate


def use_local(model_type=MODEL_TYPE):
    """Load ./<model_type>/ as mlx_vlm.models.<model_type> for this process.

    mlx-vlm resolves a model_type through importlib.import_module, which takes
    sys.modules first. Returns the package's language module.
    """
    local = HERE / model_type
    name = f"mlx_vlm.models.{model_type}"
    current = sys.modules.get(name)
    if current is None or Path(current.__file__).parent != local:
        import mlx_vlm.models  # noqa: F401  (the parent package must exist)

        for key in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
            del sys.modules[key]
        spec = importlib.util.spec_from_file_location(
            name, local / "__init__.py", submodule_search_locations=[str(local)]
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return importlib.import_module(name + ".language")


def model_file_source(model_type=MODEL_TYPE) -> str:
    """The local package as one module with absolute imports."""
    out = [f"# {model_type}/ of local-sovereign-mlx as one module, written by convert-hymt3.py."]
    for name in ("config.py", "language.py", f"{model_type}.py"):
        for line in (HERE / model_type / name).read_text().splitlines():
            if line.startswith("from .."):
                line = "from mlx_vlm.models." + line[len("from ..") :]
            elif line.startswith("from ."):
                continue  # within the package
            out.append(line)
    return "\n".join(out) + "\n"


def make_staging(src: Path) -> Path:
    """A copy of src by symlinks, with the model code and a config.json that names it."""
    staging = Path(tempfile.mkdtemp(prefix="hymt3-staging-"))
    for f in src.iterdir():
        if f.name != "config.json":
            (staging / f.name).symlink_to(f.resolve())
    config = json.loads((src / "config.json").read_text())
    name = MODEL_TYPE + ".py"
    (staging / name).write_text(model_file_source())
    config["model_file"] = name
    (staging / "config.json").write_text(json.dumps(config, indent=2))
    return staging


def resolve_source(src: str) -> Path:
    """A directory, or a repository id looked up in the Hugging Face cache."""
    path = Path(src).expanduser()
    if path.is_dir():
        return path
    if src.count("/") == 1:
        from huggingface_hub import snapshot_download

        try:
            return Path(snapshot_download(src, local_files_only=True))
        except Exception as e:  # noqa: BLE001 - any miss means: not in the cache
            sys.exit(f"[ERROR] {src} is not in the Hugging Face cache ({type(e).__name__})")
    sys.exit(f"[ERROR] no directory {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", help="directory of the release, or its repository id in the HF cache")
    ap.add_argument("dst", type=Path)
    ap.add_argument("--expert-bits", type=int, default=EXPERT_BITS,
                    help="bits of the routed experts (default %(default)s)")
    ap.add_argument("--other-bits", type=int, default=OTHER_BITS,
                    help="bits outside the routed experts (default %(default)s)")
    ap.add_argument("--code-only", action="store_true",
                    help="rewrite the model code in the existing build dst, convert nothing")
    args = ap.parse_args()

    dst = args.dst.expanduser()
    if args.code_only:
        name = json.loads((dst / "config.json").read_text()).get("model_file")
        if not name:
            sys.exit(f"[ERROR] {dst} names no model_file")
        (dst / name).write_text(model_file_source(Path(name).stem))
        print(f"[INFO] wrote {dst / name}")
        return

    src = resolve_source(args.src)
    config = json.loads((src / "config.json").read_text())
    if config.get("model_type") != MODEL_TYPE:
        sys.exit(f"[ERROR] {src} is model_type {config.get('model_type')!r}, not {MODEL_TYPE}")
    index = json.loads((src / "model.safetensors.index.json").read_text())
    missing = set(index["weight_map"].values()) - {s.name for s in src.glob("model-*.safetensors")}
    if missing:
        sys.exit(f"[ERROR] {len(missing)} shard(s) missing, download incomplete")
    if dst.exists():
        sys.exit(f"[ERROR] {dst} exists")

    use_local()
    from mlx_vlm.convert import convert

    staging = make_staging(src)
    try:
        convert(
            str(staging),
            mlx_path=str(dst),
            quantize=True,
            q_group_size=GROUP_SIZE,
            q_bits=args.expert_bits,
            quant_predicate=make_predicate(args.expert_bits, args.other_bits),
        )
    finally:
        shutil.rmtree(staging)
    name = MODEL_TYPE + ".py"
    if not (dst / name).is_file():
        (dst / name).write_text(model_file_source())
    # mlx-vlm copies config and tokenizer; the licence has to travel with the weights.
    for f in src.glob("LICENSE*"):
        if not (dst / f.name).exists():
            shutil.copy(f, dst / f.name)
    print(f"[INFO] done: {dst}")


if __name__ == "__main__":
    main()
