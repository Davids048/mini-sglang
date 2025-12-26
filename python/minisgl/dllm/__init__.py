from __future__ import annotations

from typing import TYPE_CHECKING

from .config import BaseDLLMConfig, D3LLMConfig
from .req import DLLMReq

if TYPE_CHECKING:
    from minisgl.scheduler.config import SchedulerConfig


def create_dllm_config(config: SchedulerConfig) -> BaseDLLMConfig:
    """
    Factory function to create DLLM config based on algorithm name.
    """
    algorithm = config.dllm_algorithm

    assert config.hf_config.architectures is not None
    archi = config.hf_config.architectures[0]
    mask_id = -1
    match archi:
        case "DreamModel":
            mask_id = 151666
        case _:
            raise ValueError(f"Unknown DLLM model architecture: {archi}.")

    match algorithm:
        case "d3llm":
            return D3LLMConfig(mask_id=mask_id)
        case _:
            raise ValueError(f"Unknown DLLM algorithm: {algorithm}")


_GLOBAL_DLLM_CONFIG: BaseDLLMConfig | None = None


def set_global_dllm_config(config: BaseDLLMConfig):
    global _GLOBAL_DLLM_CONFIG 
    assert _GLOBAL_DLLM_CONFIG is None, "Global dllm config is already set"
    _GLOBAL_DLLM_CONFIG = config


def get_global_dllm_config() -> BaseDLLMConfig:
    assert _GLOBAL_DLLM_CONFIG is not None, "Global context is not set"
    return _GLOBAL_DLLM_CONFIG 

def is_dllm() -> bool:
    return _GLOBAL_DLLM_CONFIG is not None

__all__ = [
    "BaseDLLMConfig",
    "D3LLMConfig",
    "create_dllm_config",
    "set_global_dllm_config",
    "get_global_dllm_config",
    "is_dllm",
    "DLLMReq",
]
