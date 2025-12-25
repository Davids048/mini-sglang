from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class BaseDLLMConfig:
    """Base configuration for all DLLM algorithms."""
    mask_id: int
    block_size: int = 32


@dataclass(frozen=True)
class D3LLMConfig(BaseDLLMConfig):
    """Configuration for D3LLM algorithm."""
    accept_threshold: float = 0.5        # Threshold to unmask a token
    block_add_threshold: float = 0.5     # Threshold to add a new block for parallel unmasking
    activate_threshold: float = 0.5      # If the previous block's decoded tokens exceed the threshold, mark the current block as fully active (greedy unmask)
    cache_delay: int = 10000             # Number of forward pass before the current block is commited to cache
    refresh_interval: int = 10000        # Number of forward pass before fully refresh the kvcache


