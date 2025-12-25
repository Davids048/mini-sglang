from __future__ import annotations

from typing import TYPE_CHECKING

from .config import BaseDLLMConfig, D3LLMConfig

if TYPE_CHECKING:
    from minisgl.server.args import ServerArgs


def create_dllm_config(server_args: ServerArgs) -> BaseDLLMConfig:
    """
    Factory function to create DLLM config based on algorithm name.
    """
    algorithm = server_args.dllm_algorithm

    assert server_args.hf_config.architectures is not None
    archi = server_args.hf_config.architectures[0]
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


__all__ = ["BaseDLLMConfig", "D3LLMConfig", "create_dllm_config"]
