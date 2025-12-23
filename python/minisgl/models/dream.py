from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch
import torch.cuda.nvtx as nvtx
from minisgl.core import get_global_ctx
from minisgl.layers import BaseOP, OPList, ParallelLMHead, RMSNormFused, VocabParallelEmbedding

from .base import BaseLLMModel
from .utils import GatedMLP as DreamMLP
from .utils import RopeAttn as DreamAttn

if TYPE_CHECKING:
    from .config import ModelConfig


# Copied from qwen3.py Rename qwen3 -> dream.
class DreamDecoderLayer(BaseOP):
    def __init__(self, config: ModelConfig, layer_id: int):
        # Dream is different from Qwen3 and does not have qknorm.
        self.self_attn = DreamAttn(config, layer_id, has_qk_norm=False, has_attn_bias=True)
        self.mlp = DreamMLP(config)
        self.input_layernorm = RMSNormFused(
            size=config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.post_attention_layernorm = RMSNormFused(
            size=config.hidden_size,
            eps=config.rms_norm_eps,
        )

        self._layer_id = layer_id

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x, residual = self.input_layernorm.forward(x, residual)
        with nvtx.range(f"MHA_{self._layer_id}"):
            x = self.self_attn.forward(x)
        x, residual = self.post_attention_layernorm.forward(x, residual)
        with nvtx.range(f"MLP_{self._layer_id}"):
            x = self.mlp.forward(x)
        return x, residual


class DreamModel(BaseOP):
    def __init__(self, config: ModelConfig):
        self.embed_tokens = VocabParallelEmbedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
        )
        self.layers = OPList(
            [DreamDecoderLayer(config, layer_id) for layer_id in range(config.num_layers)]
        )
        self.norm = RMSNormFused(
            size=config.hidden_size,
            eps=config.rms_norm_eps,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        with nvtx.range("Embedding"):
            x = self.embed_tokens.forward(input_ids)
        residual: torch.Tensor | None = None
        for layer in self.layers.op_list:
            with nvtx.range(f"Layer_{layer._layer_id}"):
                x, residual = layer.forward(x, residual)
        return self.norm.forward(x, residual)[0]


class DreamForDiffusionLM(BaseLLMModel):
    def __init__(self, config: ModelConfig):
        self.model = DreamModel(config)
        self.lm_head = ParallelLMHead(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            tie_word_embeddings=config.tie_word_embeddings,
            tied_embedding=self.model.embed_tokens if config.tie_word_embeddings else None,
        )
        super().__init__()

    def forward(self) -> torch.Tensor:
        ctx = get_global_ctx()
        output = self.model.forward(ctx.batch.input_ids)
        with nvtx.range("LMHead"):
            logits = self.lm_head.forward(output)
        return logits


__all__ = ["DreamForDiffusionLM"]
