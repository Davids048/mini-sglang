from dataclasses import dataclass
from enum import Enum, auto
from typing import Dict, List, Tuple
from torch.nn import functional as F

from minisgl.core import Req, SamplingParams
from minisgl.dllm.config import D3LLMConfig
from minisgl.kvcache.base import BaseCacheHandle
from minisgl.utils.logger import init_logger
import torch

logger = init_logger(__name__, suffix="DLLMReq", level="DEBUG")

class DLLMReqStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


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
        from minisgl.dllm import get_global_dllm_config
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
        return self.is_complete and self.mask_count > 0

    @property
    def progress(self) -> float:
        return 1 - self.mask_count / self.total_masked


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
        self.max_output_len = output_len
        self.uid = uid
        self.sampling_params = sampling_params
        self.cache_handle = cache_handle

        # DLLM
        # We need to keep track of the eos pos. Because the eos token might appear in a block, and the block is not finished yet. 
        # So we need to keep track of where it is, and mark everything after it as EOS.
        self.prompt_lenth = len(input_ids)
        self.status = DLLMReqStatus.WAITING # There is no distinction between Prefill and decode. so we need to know if the req has been added for processing explicitly.
        self.eos_pos: int = -1
        from minisgl.dllm import get_global_dllm_config
        self.config: D3LLMConfig = get_global_dllm_config()
        self.nfe: int = 0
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
    def max_num_blocks(self) -> int:
        from minisgl.dllm import get_global_dllm_config        
        config = get_global_dllm_config()
        # 1 include prompt block.
        return 1 + (self.max_output_len + config.block_size - 1) // config.block_size


    @property
    def cache_end_bid(self) -> int | None:
        """Return the last cached block's bid."""
        last_cached_bid = None
        for bid in sorted(self.block_states.keys()):
            if self.block_states[bid].is_cached:
                last_cached_bid = bid
        return last_cached_bid

    @property
    def cache_end_pos(self) -> int | None:
        if self.cache_end_bid:
            return self.block_states[self.cache_end_bid].end

    @property
    def active_start_bid(self) -> int | None:
        """Return the first active block's bid. (This is also the first fully active block) """
        first_active_bid = None
        for bid in sorted(self.block_states.keys()):
            if bid > 0 and self.block_states[bid].is_active:
                first_active_bid = bid
                break
        return first_active_bid

    @property
    def active_end_bid(self) -> int | None:
        """Return the last acive block's bid."""
        last_active_bid = None
        for bid in sorted(self.block_states.keys()):
            if self.block_states[bid].is_active:
                last_active_bid = bid
        return last_active_bid 

    @property
    def active_range(self) -> Tuple[int, int] | None:
        if self.active_start_bid and self.active_end_bid:
            return (self.block_states[self.active_start_bid].start, self.block_states[self.active_end_bid].end)
        return None

    @property
    def masked_locs(self) -> torch.Tensor:
        return self.host_ids == self.config.mask_id

    def complete_one(self) -> None:
        """Update state of req after one block is done decoding"""
        pass
        return
        # Cache call prefilled. Then increment by one.
        self.cached_len = self.device_len
        self.device_len += 1

    def try_add_active_block(self) -> None:
        """Try to add one more block to denoise in parallel."""
        last_block_bid = max(self.block_states.keys())
        # Policy: Cannot exceed max_num_blocks, Cannot add new blocks when EOS found.
        if (
            last_block_bid + 1 < self.max_num_blocks and
            self.eos_pos == -1
        ):
            last_block_state = self.block_states[last_block_bid]
            # Policy: Add new block when previous block is finished or reached block add threshold.
            if (last_block_state.progress > self.config.block_add_threshold):
                block_start = last_block_state.end
                block_end = min(block_start + self.config.block_size, self.max_device_len)
                should_activate = last_block_state.progress > self.config.activate_threshold
                self.block_states[last_block_bid + 1] = BlockState(
                    start=block_start,
                    end=block_end,
                    mask_count=block_end - block_start,
                    total_masked=block_end - block_start,
                    is_complete=should_activate,
                    complete_nfe=None,
                    is_cached=False,
                )



    def prepare_next_round_input(self) -> None:
        # If it is the first time (waiting -> running), initialize input by padding it with mask. 
        if self.status == DLLMReqStatus.WAITING:
            self.host_ids = F.pad(self.host_ids, (0, self.max_output_len), value=self.config.mask_id)
        logger.debug_rank0(f"before try_add_active_block: {self.active_range=}")
        self.try_add_active_block()
        # Set next round's input and output range.
        has_ready_to_cache = any(s.is_ready_to_cache for s in self.block_states.values())
        has_stabilizing = any(s.is_stabilizing for s in self.block_states.values())
        has_active = any(s.is_active for s in self.block_states.values())
        
        assert (has_ready_to_cache or has_stabilizing or has_active), f"All blocks cached but did not early exit..."
        
        # Decision priority matches original
        if has_ready_to_cache:
            self.cached_len = self.cache_end_pos if self.cache_end_pos else 0
            self.device_len = self.max_device_len
        elif has_stabilizing or self.nfe % self.config.refresh_interval == 0:
            self.cached_len = 0  # Full forward
            self.device_len = self.max_device_len
        else:  # Only active blocks, has cache, not refresh time
            self.cached_len = self.cache_end_pos if self.cache_end_pos else 0
            self.device_len = self.max_device_len
        logger.debug_rank0(f"prepared: \n{self.host_ids=}, \n {self.cached_len=} \n {self.prompt_lenth=} \n{self.device_len=} \n {self.active_range=}")

        # Output range: just the active range.

    def update_block_states(self, eos_token_id) -> Tuple[bool, torch.Tensor]:
        """
        Return: 
            bool: if the req finished.
            torch.Tensor: the updated output tokens. (Clipped to EOS if found)
        """
        self.nfe += 1
        # TODO: Check for eos.
        total_masked = 0
        for bid, block_state in self.block_states.items():
            if bid == 0:
                continue
            start, end = block_state.start, block_state.end
            mask_count = (self.host_ids[start:end] == self.config.mask_id).sum().item()
            total_masked += mask_count
            self.block_states[bid].mask_count = int(mask_count) 
            if self.block_states[bid].mask_count == 0:
                # Check block completion (Stabilize)
                if self.block_states[bid].complete_nfe is None:
                    self.block_states[bid].complete_nfe = self.nfe

                # mark newly cached blocks (Cached)
                if self.block_states[bid].is_ready_to_cache(self.nfe):
                    self.block_states[bid].is_cached = True
            if self.block_states[bid-1].progress > self.config.activate_threshold:
                self.block_states[bid].is_complete = True
        
        logger.debug_rank0(f"update_block_states before return: \n {self.block_states=}\n{self.active_range=} \n {self.host_ids=} \n {self.masked_locs}")
        # Check termination
        # if everything is unmasked, and (found eos OR reached last block)
        if self.nfe > self.max_device_len - self.prompt_lenth:
            logger.warning(f"DLLM Request reached max denoising steps ({self.max_device_len - self.prompt_lenth}). Force finish.")
            self.status = DLLMReqStatus.FINISHED
            return True, self.host_ids[self.prompt_lenth:]
        elif total_masked == 0 and (self.eos_pos != -1 or self.num_blocks == self.max_num_blocks):
            if self.eos_pos != -1:
                logger.info_rank0(f"eos found - regular finished. {self.nfe=}")
            elif self.num_blocks == self.max_num_blocks:
                logger.info_rank0(f"reached request token limit: regular finish. {self.nfe=}")
            self.status = DLLMReqStatus.FINISHED
            return True, self.host_ids[self.prompt_lenth:]
        else:
            return False, self.host_ids[self.prompt_lenth:]
        

    def handle_early_stop(self, eos_token_id) -> int:
        """
        Find first EOS token. set all tokens after it to EOS, mark subsequent blocks as complete.
        Return first eos position. -1 if none is found.
        """
        gen_region = self.host_ids[self.prompt_lenth:]
        eos_mask = gen_region == eos_token_id

        # TODO Find the first eos position's location in the entire host ids 
        eos_locs = torch.where(eos_mask)
        if len(eos_locs) == 0:
            return -1

        first_eos_rel = eos_locs[0].item()
        first_eos_abs = self.prompt_lenth + first_eos_rel
        self.host_ids[first_eos_abs+1:] = eos_token_id

        return int(first_eos_abs)


    def append_host(self, next_token: torch.Tensor) -> None:
        self.host_ids[self.active_range[0]: self.active_range[1]] = next_token


    def can_decode(self) -> bool:
        return False # Similar to chunked req. Should never be added to decode stage.

    def __repr__(self) -> str:
        return (
            f"{type(self)}(table_idx={self.table_idx}, "
            f"cached_len={self.cached_len}, device_len={self.device_len}, "
            f"max_device_len={self.max_device_len})"
        )
