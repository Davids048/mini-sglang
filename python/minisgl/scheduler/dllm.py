from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Tuple

from minisgl.dllm.req import DLLMReq, DLLMReqStatus
from minisgl.core import Batch
from minisgl.utils import init_logger

from .utils import PendingReq

if TYPE_CHECKING:
    from minisgl.kvcache import BaseCacheHandle
    from minisgl.message import UserMsg

    from .cache import CacheManager
    from .table import TableManager

logger = init_logger(__name__, suffix="DLLM")


# Adapted from Prefill adder in minisgl/scheduler/prefill.py
@dataclass
class DLLMAdder:
    token_budget: int
    reserved_size: int
    cache_manager: CacheManager
    table_manager: TableManager

    def _try_allocate_one(self, req: PendingReq) -> Tuple[BaseCacheHandle, int] | None:
        if self.table_manager.available_size == 0:
            return None

        handle, match_indices = self.cache_manager.match_req(req)
        cached_len = handle.cached_len
        # TODO: better estimate policy
        extend_len = req.input_len - cached_len
        estimated_len = extend_len + req.output_len

        if estimated_len + self.reserved_size > self.cache_manager.available_size:
            return None
        self.cache_manager.lock(handle)
        if estimated_len + self.reserved_size > self.cache_manager.available_size:
            return self.cache_manager.unlock(handle)

        table_idx = self.table_manager.allocate()
        if cached_len > 0:  # NOTE: set the cached part
            device_ids = self.table_manager.token_pool[table_idx][:cached_len]
            page_entry = self.table_manager.page_table[table_idx][:cached_len]
            device_ids.copy_(req.input_ids[:cached_len].pin_memory(), non_blocking=True)
            page_entry.copy_(match_indices)

        return handle, table_idx

    def _add_one_dllm_req(
        self,
        req: DLLMReq,
        cache_handle: BaseCacheHandle,
        table_idx: int,
        cached_len: int,
    ) -> DLLMReq:
        """Build the input for the next round. For AR chunked prefill, this input is inferred from the input length and cached length. For DLLM this is more complicated. DLLM it is inferred from the current state of the request."""
        req.prepare_next_round_input()
        if req.status == DLLMReqStatus.WAITING:
            # TODO: first time adding the req. need to copy prompt and all mask ids into token pool.
            # Only copy starting from cached length. Because when we called _try to allocate one, the cached prefix was already copied into the token pool.
            device_ids = self.table_manager.token_pool[table_idx][cached_len:req.max_device_len]
            # Host ids is padded with mask ids at this point. Write them all to the token pool.
            logger.warning_rank0(f"_add_one_dllm_req: {cached_len=}, ")
            device_ids.copy_(req.host_ids[cached_len:].pin_memory(), non_blocking=True)
            # (If it is a second time running the req. the token pool already has all the tokens this req is ever going to make.)
            req.status = DLLMReqStatus.RUNNING
        return req 


    def try_add_one(self, req: PendingReq | DLLMReq) -> DLLMReq | None:
        if self.token_budget <= 0:
            return None

        if isinstance(req, DLLMReq):
            if req.status == DLLMReqStatus.FINISHED:
                return
            return self._add_one_dllm_req(
                req=req,
                cache_handle=req.cache_handle,
                table_idx=req.table_idx,
                cached_len=req.cached_len,
            )

        # brand new request.
        if resource := self._try_allocate_one(req):
            cache_handle, table_idx = resource
            dllm_req = DLLMReq(
                input_ids=req.input_ids,
                table_idx=table_idx,
                cached_len=cache_handle.cached_len,
                output_len=req.output_len,
                uid=req.uid,
                cache_handle=cache_handle,
                sampling_params=req.sampling_params,
            )
            return self._add_one_dllm_req(
                req=dllm_req,
                cache_handle=cache_handle,
                table_idx=table_idx,
                cached_len=cache_handle.cached_len,
            )
        return None


@dataclass
class DLLMManager:
    cache_manager: CacheManager
    table_manager: TableManager
    pending_list: List[PendingReq] = field(default_factory=list)
    running_dllm_list: List[DLLMReq] = field(default_factory=list)

    def add_one_req(self, req: UserMsg) -> None:
        self.pending_list.append(PendingReq(req.uid, req.input_ids, req.sampling_params))

    def remove_req(self, req: DLLMReq) -> None:
        self.running_dllm_list.remove(req)

    def schedule_next_batch(self, prefill_budget: int) -> Batch | None:
        if len(self.pending_list) == 0 and len(self.running_dllm_list) == 0:
            return None

        # estimated offset due to in-flight decode
        adder = DLLMAdder(
            token_budget=prefill_budget,
            reserved_size=sum(req.remain_len for req in self.running_dllm_list),  # TODO: This might need to change: not all the req in the running dllm list will be scheduled at the same time.
            cache_manager=self.cache_manager,
            table_manager=self.table_manager,
        )
        reqs: List[DLLMReq] = []

        for pending_req in self.pending_list:
            if req := adder.try_add_one(pending_req):
                reqs.append(req)
                break # Fix to batch size = 1.
            else:
                break  # We cannot add more requests
        self.pending_list = self.pending_list[len(reqs):]

        # if no pending req is added. Schedule Running DLLM Req.
        for running_dllm_req in self.running_dllm_list:
            if len(reqs) > 0: 
                break # Fix to batch size == 1
            if req := adder.try_add_one(running_dllm_req):
                reqs.append(req)
                break
            else:
                # TODO: Test this branch. Will running dllm req ever over subscribe resources?
                break

        if len(reqs) == 0:
            return None

        assert len(reqs) == 1 # Fixed to batch size = 1 for now.
        assert isinstance(reqs[0], DLLMReq)
        # Move scheduled req from pending to running. Add to end of running to ensure fairness (Round robin).
        self.running_dllm_list = self.running_dllm_list[len(reqs):] + reqs 
        return Batch(reqs=list(reqs), phase="prefill")

    @property
    def runnable(self) -> bool:
        return len(self.pending_list) > 0
