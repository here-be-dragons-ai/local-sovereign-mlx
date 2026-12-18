#!/usr/bin/env python3
"""Convert Qwen/Qwen4-35B-A3B (bf16) to an MLX checkpoint with an external PLE table.

Needs patch 0051 (mlx-vlm 0.8.1 has no qwen4_moe). Writes two directories:

  <dst>-full   every tensor, the n-gram embedding table (PLE) included
  <dst>        the view a server loads: hard links to <dst>-full without the
               PLE tensors, plus ple-store.json, through which mlx-vlm reads
               PLE rows from the shards of <dst>-full via mmap. Keep both.

Recipe, default (what start-mlx_qwen4.sh serves, 19.2 GiB active after load):
  language model       4 bit, group 64, affine
  router gates         8 bit, group 64   (mlp.gate, mlp.shared_expert_gate:
                                           the model's own quant predicate)
  PLE table            4 bit, group 32   (20.5B of 56B parameters, 11.9 GiB,
                                           not resident)
  vision tower         bf16, as released (convert's default leaves it alone)

--other-bits N keeps the routed experts (mlp.switch_mlp.*, 32.2B of the 35B
language-model parameters) at 4 bit and gives everything else N bits:
embedding, LM head, attention and its indexer, Gated DeltaNet, shared expert,
hyper-connections, PLE projections. At 8 bit that is about 1.3 GiB more.
Use 4, 5 or 8: mlx-vlm's batch-invariant decode path, which the server takes
for every generated token, only supports those widths for the LM head
(supports_optimized_affine_head), and a 6-bit head would drop off it.

THE PLE TABLE IS FORCED TO GROUP 32. The external PLE store reads affine
group 32 (or nvfp4 group 16) and nothing else. The model's predicate only asks
for group 32 as a fallback where group 64 does not divide the row, and the
rows (128 wide) divide by 64, so that fallback never fires.

THE RELEASE'S OWN TOKENIZER IS NOT USED. It is remote code
(tokenization_qwen4.py, encoding_qwen4.py, needs tiktoken). The conversion
reads the release through a staging directory of symlinks that carries the
plain tokenizer and Jinja template from tokenizer-compat/ instead, has no
.py files, and names no auto_map. Nothing from the release is executed.

Usage:
  ./convert-qwen4.py ~/src/mlx/models/Qwen4-35B-A3B ~/src/mlx/models/Qwen4-35B-A3B-MLX-4bit
  ./convert-qwen4.py ~/src/mlx/models/Qwen4-35B-A3B ~/src/mlx/models/Qwen4-35B-A3B-MLX-4bit-8bit --other-bits 8
  ./convert-qwen4.py ~/src/mlx/models/Qwen4-35B-A3B ~/src/mlx/models/Qwen4-35B-A3B-compat --compat-view

--compat-view converts nothing: it writes the staging directory to <dst> and
keeps it. That is the bf16 release as mlx-vlm can load it without remote code,
which measure-quality.py uses as its reference (profile qwen4, arm bf16).

Conversion of the default recipe took 42 s with a peak of 34 GB (M5 Pro,
48 GB). <dst>-full is 31 GiB for the default recipe.
"""

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

GROUP_SIZE = 64
EXPERT_BITS = 4
PLE_SHARDS = ".ple.ple_embedding.ngram_embedding.shards."
PLE_QUANT = {"group_size": 32, "bits": 4, "mode": "affine"}
EXPERTS = ".mlp.switch_mlp."
COMPAT = "tokenizer-compat"
# Processor configs: taken over without the remote-code hooks.
PROCESSOR_FILES = ("processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json")
LINKED = ("config.json", "generation_config.json", "model.safetensors.index.json", "LICENSE", "README.md")


def make_staging(src: Path, target: Path = None) -> Path:
    """The release by symlinks, with the tokenizer of tokenizer-compat/ and no remote code.

    Without *target* a temporary directory, which the caller removes.
    """
    compat = src / COMPAT
    if not (compat / "tokenizer.json").is_file():
        sys.exit(f"[ERROR] {compat} has no tokenizer.json; not the Qwen4 release?")
    if target is None:
        staging = Path(tempfile.mkdtemp(prefix="qwen4-staging-"))
    else:
        target.mkdir(parents=True)
        staging = target
    for f in list(src.glob("model-*.safetensors")) + [src / n for n in LINKED]:
        if f.exists():
            (staging / f.name).symlink_to(f.resolve())
    for f in compat.iterdir():
        if f.is_file():
            (staging / f.name).symlink_to(f.resolve())
    for name in PROCESSOR_FILES:
        if not (src / name).exists():
            continue
        config = json.loads((src / name).read_text())
        config.pop("auto_map", None)
        if "processor_class" in config:
            config["processor_class"] = "Qwen3VLProcessor"
        (staging / name).write_text(json.dumps(config, indent=2) + "\n")
    leftovers = [f.name for f in staging.iterdir() if f.suffix == ".py"]
    if leftovers or "auto_map" in (staging / "tokenizer_config.json").read_text():
        shutil.rmtree(staging)
        sys.exit(f"[ERROR] staging would still carry remote code: {leftovers or 'auto_map in tokenizer_config.json'}")
    return staging


def make_predicate(other_bits):
    from mlx_vlm.models.qwen4_exp.language import LanguageModel
    from mlx_vlm.utils import skip_multimodal_module

    # The model's own predicate is a closure that does not use the instance.
    model_predicate = LanguageModel.quant_predicate.fget(None)

    def predicate(path, module, **kwargs):
        if skip_multimodal_module(path):
            return False
        if PLE_SHARDS in path:
            return dict(PLE_QUANT)
        verdict = model_predicate(path, module)
        if verdict is True and other_bits and EXPERTS not in path:
            return {"group_size": GROUP_SIZE, "bits": other_bits, "mode": "affine"}
        return verdict

    return predicate


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", type=Path, help="the bf16 release")
    ap.add_argument("dst", type=Path, help="the view to serve; <dst>-full is written next to it")
    ap.add_argument("--other-bits", type=int, choices=(4, 5, 8), default=None,
                    help="bits outside the routed experts and the PLE table (default: 4, like the experts)")
    ap.add_argument("--compat-view", action="store_true",
                    help="only write the release as a loadable view to dst (symlinks), convert nothing")
    args = ap.parse_args()

    src, dst = args.src.expanduser(), args.dst.expanduser()
    if args.compat_view:
        if dst.exists():
            sys.exit(f"[ERROR] {dst} exists")
        make_staging(src, dst)
        print(f"[INFO] done: {dst}")
        return
    full = dst.with_name(dst.name + "-full")
    index = json.loads((src / "model.safetensors.index.json").read_text())
    missing = set(index["weight_map"].values()) - {s.name for s in src.glob("model-*.safetensors")}
    if missing:
        sys.exit(f"[ERROR] {len(missing)} shard(s) missing, download incomplete")
    for path in (dst, full):
        if path.exists():
            sys.exit(f"[ERROR] {path} exists")

    from mlx_vlm.convert import convert
    from mlx_vlm.models.qwen4_exp.ple_storage import prepare_external_ple_model

    staging = make_staging(src)
    try:
        convert(
            str(staging),
            mlx_path=str(full),
            quantize=True,
            q_group_size=GROUP_SIZE,
            q_bits=EXPERT_BITS,
            quant_predicate=make_predicate(args.other_bits if args.other_bits != EXPERT_BITS else None),
            trust_remote_code=False,
        )
    finally:
        shutil.rmtree(staging)
    prepare_external_ple_model(str(full), str(dst))
    if not (dst / "ple-store.json").is_file():
        sys.exit(f"[ERROR] {dst} has no ple-store.json")
    print(f"[INFO] done: {dst} (view) and {full}")


if __name__ == "__main__":
    main()
