from dataclasses import dataclass
from typing import Dict
from minisgl.core import Req, SamplingParams
from minisgl.dllm import get_global_dllm_config
from minisgl.dllm.config import D3LLMConfig
from minisgl.kvcache.base import BaseCacheHandle
from minisgl.utils.logger import init_logger
import torch

logger = init_logger(__name__)

@dataclass
class BlockState:
    start: int
    end: int
    mask_count: int
    total_masked: int
    is_complete: bool = False # if previous block is already complete. i.e. if this block should be activated.
    complete_nfe: int | None = None
    is_cached: bool = False
    
    def is_ready_to_cache(self, cur_nfe: int) -> bool:
        dllm_config = get_global_dllm_config()
        assert isinstance(dllm_config, D3LLMConfig)
        return (
            self.complete_nfe is not None and 
            cur_nfe - self.complete_nfe >= dllm_config.cache_delay and 
            not self.is_cached
        )

    @property
    def is_stabilizing(self) -> bool:
        return (self.mask_count == 0 and
                self.complete_nfe is not None and
                self.is_cached == False
        )

    @property
    def is_active(self) -> bool:
        return self.is_complete or self.mask_count > 0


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
        block_states: Dict[int, BlockState] | None = None,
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

        # Create a block state tracker
        if not block_states:
            self.block_states: Dict[int, BlockState] = {}
            # Set prompt's block state.
            self.block_states[0] = BlockState(
                start=0,
                end=len(input_ids),
                mask_count=0,
                total_masked=len(input_ids),
                is_complete=True,
                complete_nfe=0,
                is_cached=False,
            )
        else:
            self.block_states = block_states


    @property
    def remain_len(self) -> int:
        return self.max_device_len - self.device_len

    @property
    def extend_len(self) -> int:
        return self.device_len - self.cached_len

    @property
    def num_blocks(self) -> int:
        return len(self.block_states.keys())

    @property
    def cache_end_bid(self) -> int | None:
        """Return the last cached block's bid."""
        last_cached_bid = None
        for bid in sorted(self.block_states.keys()):
            if self.block_states[bid].is_cached:
                last_cached_bid = bid
        return last_cached_bid

    @property
    def active_start_bid(self) -> int | None:
        """Return the first active block's bid. (This is also the first fully active block) """
        first_active_bid = None
        for bid in sorted(self.block_states.keys()):
            if bid > 0 and self.block_states[bid].is_active:
                first_active_bid = bid
        return first_active_bid

    @property
    def active_end_bid(self) -> int | None:
        """Return the last acive block's bid."""
        last_active_bid = None
        for bid in sorted(self.block_states.keys()):
            if self.block_states[bid].is_active:
                last_active_bid = bid
        return last_active_bid 

    def complete_one(self) -> None:
        """Update state of req after one block is done decoding"""
        pass
        return
        # Cache call prefilled. Then increment by one.
        self.cached_len = self.device_len
        self.device_len += 1

    def add_one_block(self) -> None:
        pass


    def prepare_next_round_input(self) -> None:
        pass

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
