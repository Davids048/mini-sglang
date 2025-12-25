from dataclasses import dataclass
from typing import Dict
from minisgl.core import Req, SamplingParams
from minisgl.kvcache.base import BaseCacheHandle
from minisgl.utils.logger import init_logger
import torch

logger = init_logger(__name__)
   
# Modified from class Req.
class DLLMReq(Req):
    def __init__(
        self,
        *,
        input_ids: torch.Tensor,
        table_idx: int,
        cached_len: int,
        output_len: int,
        uid: int,
        sampling_params: SamplingParams,
        cache_handle: BaseCacheHandle,
    ) -> None:
        assert input_ids.is_cpu

        self.host_ids = input_ids
        self.table_idx = table_idx
        self.cached_len = cached_len # if naive, this cached len is always 0.
        self.device_len = len(input_ids) # initialized to prompt length.
        self.max_device_len = len(input_ids) + output_len
        self.uid = uid
        self.sampling_params = sampling_params
        self.cache_handle = cache_handle

        assert 0 <= self.cached_len < self.device_len <= self.max_device_len

    @property
    def remain_len(self) -> int:
        return self.max_device_len - self.device_len

    @property
    def extend_len(self) -> int:
        return self.device_len - self.cached_len





    def complete_one(self) -> None:
        # TODO: Update this for DLLM.
        logger.warning_rank0("Need to specify complete one for DLLM request.")
        return
        # Cache call prefilled. Then increment by one.
        self.cached_len = self.device_len
        self.device_len += 1

    def append_host(self, next_token: torch.Tensor) -> None:
        self.host_ids = torch.cat([self.host_ids, next_token])

    def can_decode(self) -> bool:
        return False # Similar to chunked req. Should never be added to decode stage.

    def __repr__(self) -> str:
        return (
            f"{type(self)}(table_idx={self.table_idx}, "
            f"cached_len={self.cached_len}, device_len={self.device_len}, "
            f"max_device_len={self.max_device_len})"
        )

