"""Tencent Hy3 / Hy-MT3 (model_type "hy_v3").

Ported from transformers 5.15.1 (models/hy_v3/modeling_hy_v3.py). mlx-vlm and
mlx-lm have no hy_v3; mlx-lm #1211 was closed unmerged.

A pre-norm decoder with full attention in every layer:

- Attention: GQA, RMSNorm on queries and keys per head (qk_norm), then RoPE
  in the half-split layout of transformers (rotate_half), base rope_theta.
- MLP: the first first_k_dense_replace layers have a dense SwiGLU MLP, the
  others a MoE. The router scores in fp32: p = sigmoid(x W^T). The
  num_experts_per_tok experts with the largest p + expert_bias are selected;
  their weights are p, normalised to sum 1 and multiplied by
  router_scaling_factor. One shared expert is added for every token.

Checkpoint names (model.layers.N.mlp.*) and the names here:
  router.gate.weight          -> gate.weight
  experts.E.{gate,up,down}_proj.weight
                              -> experts.{gate,up,down}_proj.weight, stacked
  shared_mlp.*                -> shared_experts.*
  expert_bias                    unchanged, fp32

enable_lm_head_fp32 is honoured: the output head then reads fp32 hidden
states. transformers ignores the flag. enable_moe_fp32_combine adds the
shared expert in fp32, as transformers does. Checkpoints that turn off
sigmoid routing, the expert bias, the normalisation or qk_norm are refused:
the reference implements none of these variants.
"""

from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from ..base import (
    LanguageModelOutput,
    create_attention_mask,
    scaled_dot_product_attention,
)
from ..cache import KVCache
from ..mlp import SwiGLUMLP
from ..rope_utils import initialize_rope
from ..switch_layers import SwitchGLU
from .config import ModelConfig

DENSE, SPARSE = "dense", "sparse"


def mlp_layer_types(args: ModelConfig):
    """"dense" or "sparse" per layer."""
    n = args.num_hidden_layers
    types = args.mlp_layer_types
    if types is None:
        k = min(args.first_k_dense_replace, n)
        types = [DENSE] * k + [SPARSE] * (n - k)
    if len(types) != n or any(t not in (DENSE, SPARSE) for t in types):
        raise ValueError(f"hy_v3: invalid mlp_layer_types {types!r}")
    return list(types)


class Attention(nn.Module):
    def __init__(self, args: ModelConfig):
        super().__init__()
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5

        dim = args.hidden_size
        self.q_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=False)

        self.q_norm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)

        self.rope = initialize_rope(
            self.head_dim,
            args.rope_theta,
            False,
            args.rope_scaling,
            args.max_position_embeddings,
        )

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        B, L, _ = x.shape

        queries = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim)
        keys = self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim)
        values = self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim)

        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        keys = self.k_norm(keys).transpose(0, 2, 1, 3)
        values = values.transpose(0, 2, 1, 3)

        offset = cache.offset if cache is not None else 0
        queries = self.rope(queries, offset=offset)
        keys = self.rope(keys, offset=offset)

        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)

        output = scaled_dot_product_attention(
            queries, keys, values, cache=cache, scale=self.scale, mask=mask
        )
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output)


class HyV3MoE(nn.Module):
    def __init__(self, args: ModelConfig):
        super().__init__()
        self.num_experts_per_tok = args.num_experts_per_tok
        self.router_scaling_factor = args.router_scaling_factor
        self.fp32_combine = args.enable_moe_fp32_combine

        self.gate = nn.Linear(args.hidden_size, args.num_experts, bias=False)
        self.expert_bias = mx.zeros((args.num_experts,), dtype=mx.float32)
        self.experts = SwitchGLU(
            args.hidden_size, args.moe_intermediate_size, args.num_experts
        )
        self.shared_experts = SwiGLUMLP(
            args.hidden_size, args.moe_intermediate_size * args.num_shared_experts
        )

    def route(self, x: mx.array):
        """Indices and weights [..., k] of the experts each token is sent to."""
        if isinstance(self.gate, nn.QuantizedLinear):
            logits = self.gate(x).astype(mx.float32)
        else:
            logits = x.astype(mx.float32) @ self.gate.weight.astype(mx.float32).T
        probs = mx.sigmoid(logits)

        k = self.num_experts_per_tok
        selection = probs + self.expert_bias
        inds = mx.stop_gradient(
            mx.argpartition(-selection, kth=k - 1, axis=-1)[..., :k]
        )
        scores = mx.take_along_axis(probs, inds, axis=-1)
        scores = scores / (scores.sum(axis=-1, keepdims=True) + 1e-20)
        return inds, scores * self.router_scaling_factor

    def __call__(self, x: mx.array) -> mx.array:
        inds, scores = self.route(x)
        y = self.experts(x, inds)
        y = (y * scores[..., None]).sum(axis=-2).astype(x.dtype)
        shared = self.shared_experts(x)
        if self.fp32_combine:
            return (y.astype(mx.float32) + shared.astype(mx.float32)).astype(x.dtype)
        return y + shared


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelConfig, dense: bool):
        super().__init__()
        self.self_attn = Attention(args)
        if dense:
            self.mlp = SwiGLUMLP(args.hidden_size, args.intermediate_size)
        else:
            self.mlp = HyV3MoE(args)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            args.hidden_size, eps=args.rms_norm_eps
        )

    def __call__(self, x, mask=None, cache=None):
        h = x + self.self_attn(self.input_layernorm(x), mask, cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class HyV3Model(nn.Module):
    def __init__(self, args: ModelConfig):
        super().__init__()
        for name, want in (
            ("moe_router_use_sigmoid", True),
            ("moe_router_enable_expert_bias", True),
            ("route_norm", True),
            ("qk_norm", True),
        ):
            if getattr(args, name) is not want:
                raise ValueError(f"hy_v3: {name}={getattr(args, name)!r} is not implemented")

        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, t == DENSE) for t in mlp_layer_types(args)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(
        self,
        inputs: mx.array,
        cache=None,
        inputs_embeds: Optional[mx.array] = None,
    ):
        h = self.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds

        if cache is None:
            cache = [None] * len(self.layers)
        mask = create_attention_mask(h, cache[0])

        for layer, c in zip(self.layers, cache):
            h = layer(h, mask=mask, cache=c)

        return self.norm(h)


class LanguageModel(nn.Module):
    def __init__(self, args: ModelConfig):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = HyV3Model(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(
        self, inputs: mx.array, cache=None, inputs_embeds=None, mask=None, **kwargs
    ):
        out = self.model(inputs, cache, inputs_embeds=inputs_embeds)
        if self.args.enable_lm_head_fp32:
            out = out.astype(mx.float32)
        if self.args.tie_word_embeddings:
            out = self.model.embed_tokens.as_linear(out)
        else:
            out = self.lm_head(out)
        return LanguageModelOutput(logits=out)

    def sanitize(self, weights):
        weights = {k: v for k, v in weights.items() if "rotary_emb.inv_freq" not in k}
        if self.args.tie_word_embeddings:
            weights.pop("lm_head.weight", None)

        for l in range(self.args.num_hidden_layers):
            prefix = f"model.layers.{l}.mlp"
            for k in ["weight", "scales", "biases"]:
                if f"{prefix}.router.gate.{k}" in weights:
                    weights[f"{prefix}.gate.{k}"] = weights.pop(f"{prefix}.router.gate.{k}")
            for n in ["gate_proj", "up_proj", "down_proj"]:
                for k in ["weight", "scales", "biases"]:
                    if f"{prefix}.shared_mlp.{n}.{k}" in weights:
                        weights[f"{prefix}.shared_experts.{n}.{k}"] = weights.pop(
                            f"{prefix}.shared_mlp.{n}.{k}"
                        )
                    if f"{prefix}.experts.0.{n}.{k}" in weights:
                        weights[f"{prefix}.experts.{n}.{k}"] = mx.stack(
                            [
                                weights.pop(f"{prefix}.experts.{e}.{n}.{k}")
                                for e in range(self.args.num_experts)
                            ]
                        )
        return weights

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        return [KVCache() for _ in self.layers]

    @property
    def cast_predicate(self):
        def predicate(k):
            return "expert_bias" not in k

        return predicate

    @property
    def quant_predicate(self):
        # The router decides which experts run; it stays unquantized.
        def predicate(path, _):
            return not path.endswith("mlp.gate")

        return predicate
