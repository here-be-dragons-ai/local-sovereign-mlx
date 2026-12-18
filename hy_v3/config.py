from dataclasses import dataclass
from typing import Dict, List, Optional, Union

from ..base import BaseModelConfig


@dataclass
class ModelConfig(BaseModelConfig):
    model_type: str = "hy_v3"
    vocab_size: int = 120832
    hidden_size: int = 2048
    num_hidden_layers: int = 48
    num_attention_heads: int = 32
    num_key_value_heads: int = 4
    head_dim: int = 128
    max_position_embeddings: int = 262144
    rms_norm_eps: float = 1e-5
    rope_theta: float = 11158840.0
    rope_scaling: Optional[Dict[str, Union[float, str]]] = None
    tie_word_embeddings: bool = False
    # Dense SwiGLU MLP of the leading layers; the others have the MoE.
    intermediate_size: int = 6912
    first_k_dense_replace: int = 1
    # "dense" / "sparse" per layer, as transformers names it; wins over
    # first_k_dense_replace when a checkpoint gives it.
    mlp_layer_types: Optional[List[str]] = None
    num_experts: int = 128
    num_experts_per_tok: int = 8
    num_shared_experts: int = 1
    moe_intermediate_size: int = 768
    router_scaling_factor: float = 2.826
    # The transformers implementation has these four fixed to the values
    # below; language.py refuses a checkpoint that says otherwise.
    moe_router_use_sigmoid: bool = True
    moe_router_enable_expert_bias: bool = True
    route_norm: bool = True
    qk_norm: bool = True
    enable_moe_fp32_combine: bool = False
    enable_lm_head_fp32: bool = False
