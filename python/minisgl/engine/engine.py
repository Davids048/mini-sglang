from __future__ import annotations

from datetime import timedelta
from typing import Dict, NamedTuple, Tuple

from minisgl.dllm.req import DLLMReq
import torch
from minisgl.attention import create_attention_backend
from minisgl.core import Batch, Context, Req, set_global_ctx
from minisgl.distributed import destroy_distributed, enable_pynccl_distributed, set_tp_info
from minisgl.kvcache import create_kvcache
from minisgl.layers import set_rope_device
from minisgl.models import create_model, load_hf_weight
from minisgl.utils import divide_even, init_logger, torch_dtype

from .config import EngineConfig
from .graph import GraphRunner, get_free_memory, mem_GB
from .sample import BatchSamplingArgs, Sampler

from minisgl.dllm import is_dllm
from minisgl.models.dream import DreamForDiffusionLM

logger = init_logger(__name__, suffix="Engine", level="DEBUG")


class ForwardOutput(NamedTuple):
    next_tokens_gpu: torch.Tensor
    next_tokens_cpu: torch.Tensor
    copy_done_event: torch.cuda.Event


def create_page_table(shape: Tuple[int, int], device: torch.device) -> torch.Tensor:
    return torch.zeros(shape, dtype=torch.int32, device=device)


def _align_up_32(num: int) -> int:
    return (num + 31) // 32 * 32


class Engine:
    def __init__(self, config: EngineConfig):
        self.model_config = config.model_config
        set_tp_info(rank=config.tp_info.rank, size=config.tp_info.size)

        assert not torch.cuda.is_initialized()
        self.device = torch.device(f"cuda:{config.tp_info.rank}")
        torch.cuda.set_device(self.device)
        self.stream = torch.cuda.Stream()
        torch.cuda.set_stream(self.stream)
        self.dtype = config.dtype

        self.tp_cpu_group = self._init_communication(config)
        init_free_memory = self._sync_get_memory()[1] # <-- [1]: using the max free mem across TP ranks.
        logger.info_rank0(f"Free memory before loading model: {mem_GB(init_free_memory)}")

        # load model and determine number of pages
        set_rope_device(self.device)
        with torch.device("meta"), torch_dtype(config.dtype):
            self.model = create_model(config.model_path, config.model_config)
        self.model.load_state_dict(self._load_weight_state_dict(config))
        # dummy page: Used to pad a batch to a captured batch size to make it replayable in CUDA graph.
        self.num_pages = self.dummy_page = self._determine_num_pages(init_free_memory, config) 
        self.kv_cache = create_kvcache(
            num_layers=self.model_config.num_layers,
            num_kv_heads=self.model_config.num_kv_heads,
            num_pages=self.num_pages + 1,  # +1 for dummy page
            head_dim=self.model_config.head_dim,
            device=self.device,
            dtype=self.dtype,
        )
        # NOTE: make page table 128 aligned (32 * sizeof(int32) == 128 bytes)
        self.max_seq_len = _align_up_32(min(config.max_seq_len, self.num_pages))
        self.page_table = create_page_table(  # + 1 for dummy request
            (config.max_running_req + 1, self.max_seq_len),
            device=self.device,
        )
        self.attn_backend = create_attention_backend(
            config.model_config,
            self.kv_cache,
            config.attention_backend,
            self.page_table,
        )
        # Set a global context.
        self.ctx = Context(
            page_size=1,
            kv_cache=self.kv_cache,
            attn_backend=self.attn_backend,
            page_table=self.page_table,
        )
        set_global_ctx(self.ctx)
        self.sampler = Sampler(self.device)

        post_free_memory = self._sync_get_memory()[0]
        logger.info_rank0(f"Free memory after initialization: {mem_GB(post_free_memory)}")

        # cuda graph related
        self.dummy_req = Req(
            input_ids=torch.tensor([0], dtype=torch.int32, device="cpu"),
            table_idx=config.max_running_req,
            cached_len=0,
            output_len=1,
            uid=-1,
            sampling_params=None,  # type: ignore
            cache_handle=None,  # type: ignore
        )
        self.page_table[self.dummy_req.table_idx].fill_(self.dummy_page)
        self.graph_runner = GraphRunner(
            stream=self.stream,
            device=self.device,
            model=self.model,
            attn_backend=self.attn_backend,
            cuda_graph_bs=config.cuda_graph_bs,
            cuda_graph_max_bs=config.cuda_graph_max_bs,
            free_memory=init_free_memory,
            max_seq_len=self.max_seq_len,
            vocab_size=self.model_config.vocab_size,
            dummy_req=self.dummy_req,
        )



    def _init_communication(self, config: EngineConfig) -> torch.distributed.ProcessGroup:
        if config.tp_info.size == 1 or config.use_pynccl:
            torch.distributed.init_process_group(
                backend="gloo",
                rank=config.tp_info.rank,
                world_size=config.tp_info.size,
                timeout=timedelta(seconds=config.distributed_timeout),
                init_method=config.distributed_addr,
            )
            tp_cpu_group = torch.distributed.group.WORLD
            assert tp_cpu_group is not None
            if config.use_pynccl:
                max_bytes = (
                    config.max_forward_len * config.model_config.hidden_size * self.dtype.itemsize
                )
                enable_pynccl_distributed(config.tp_info, tp_cpu_group, max_bytes)
        else:
            torch.distributed.init_process_group(
                backend="nccl",
                rank=config.tp_info.rank,
                world_size=config.tp_info.size,
                timeout=timedelta(seconds=config.distributed_timeout),
                init_method=config.distributed_addr,
            )
            tp_cpu_group = torch.distributed.new_group(backend="gloo")
            assert tp_cpu_group is not None
        return tp_cpu_group

    def _load_weight_state_dict(self, config: EngineConfig) -> Dict[str, torch.Tensor]:
        if config.use_dummy_weight:
            return {
                k: torch.randn_like(v, device=self.device)
                for k, v in self.model.state_dict().items()
            }
        else:
            return {
                k: v.to(self.dtype)
                for k, v in load_hf_weight(config.model_path, self.device).items()
            }

    def _determine_num_pages(self, old_free_memory: int, config: EngineConfig) -> int:
        new_free_memory = self._sync_get_memory()[1]
        cache_per_page = (
            2  # key + value
            * self.model_config.head_dim
            * divide_even(self.model_config.num_kv_heads, config.tp_info.size)
            * config.page_size
            * self.dtype.itemsize
            * self.model_config.num_layers
        )
        num_pages = config.num_page_override
        if num_pages is None:
            model_memory = old_free_memory - new_free_memory
            available_memory = int(config.memory_ratio * old_free_memory) - model_memory
            num_pages = available_memory // cache_per_page

        assert num_pages > 1, "Not enough memory for KV cache, try reducing --num-tokens"
        real_kv_size = num_pages * cache_per_page
        logger.info(f"Allocating {num_pages} pages for KV cache, K + V = {mem_GB(real_kv_size)}")
        return num_pages

    def _sync_get_memory(self) -> Tuple[int, int]:
        """Get the min and max free memory across TP ranks."""
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)
        free_memory = get_free_memory(self.device)
        free_mem_tensor = torch.tensor([free_memory, -free_memory], device="cpu", dtype=torch.int64)
        torch.distributed.all_reduce(
            free_mem_tensor, op=torch.distributed.ReduceOp.MIN, group=self.tp_cpu_group
        )
        min_free_memory = int(free_mem_tensor[0].item())
        max_free_memory = -int(free_mem_tensor[1].item())
        if max_free_memory - min_free_memory > 2 * 1024 * 1024 * 1024:
            logger.error(
                f"Memory across TP ranks are imbalanced:"
                f" min {mem_GB(min_free_memory)}, max {mem_GB(max_free_memory)}"
            )
            raise RuntimeError("Memory across TP ranks are imbalanced")

        return min_free_memory, max_free_memory

    def forward_batch(self, batch: Batch, args: BatchSamplingArgs) -> ForwardOutput:
        if is_dllm():
            return self.forward_dllm_batch(batch, args) 
        assert torch.cuda.current_stream() == self.stream
        with self.ctx.forward_batch(batch):
            if self.graph_runner.can_use_cuda_graph(batch):
                logits = self.graph_runner.replay(batch)
            else:
                logits = self.model.forward()

        for req in batch.reqs:
            req.complete_one()

        next_tokens_gpu = self.sampler.sample(logits[: batch.size], args).to(torch.int32)
        next_tokens_cpu = next_tokens_gpu.to("cpu", non_blocking=True)
        copy_done_event = torch.cuda.Event()
        copy_done_event.record()
        return ForwardOutput(next_tokens_gpu, next_tokens_cpu, copy_done_event)

    def forward_dllm_batch(self, batch: Batch, args: BatchSamplingArgs) -> ForwardOutput:
        logger.debug_rank0(f"Forward dllm batch.")
        assert torch.cuda.current_stream() == self.stream
        with self.ctx.forward_batch(batch):
            if self.graph_runner.can_use_cuda_graph(batch):
                logits = self.graph_runner.replay(batch)
            else:
                logits = self.model.forward()

        cu_seqlens = batch.attn_metadata.cu_seqlens_q_gpu
        out_tokens_list = []
        for i, req in enumerate(batch.reqs):
            assert isinstance(req, DLLMReq)
            start = cu_seqlens[i]
            end = cu_seqlens[i + 1]
            req_logits = logits[start : end] # S, VOCAB
            if isinstance(self.model, DreamForDiffusionLM):
                req_logits = torch.cat([req_logits[:1], req_logits[:-1]], dim=0)
            import torch.nn.functional as F
            p = F.softmax(req_logits.to(torch.float64), dim=-1) # S, VOCAB
            entropy = - torch.sum(p * torch.log(p + 1e-12), dim=-1) # S,

            x0 = None
            if args.temperatures and args.temperatures[i].item() > 0:
                temperature = args.temperatures[i].item()
                p_temp = F.softmax(req_logits / temperature, dim=-1)
                # x0 = torch.multinomial(p_temp.view(-1, p_temp.shape[-1]), 1).view(req_logits.shape[:2])
                x0 = torch.multinomial(p_temp, 1).squeeze(-1).to(torch.int32)
            else:
                x0 = torch.argmax(req_logits, dim=-1).to(torch.int32) # S,

            entropy_full = torch.full_like(req.host_ids, torch.inf, dtype=entropy.dtype, device=entropy.device) # Full S,
            entropy_full[req.cached_len : req.device_len] = entropy

            masked_locs = req.masked_locs.to(entropy.device) # FULL S
            logger.debug_rank0(f"forward dllm: {masked_locs=}")
            masked_locs[req.active_range[1]:] = 0 # ignore forwarded part after the active blocks.
            transfer_locs = (entropy_full < req.config.accept_threshold) & masked_locs # FULL S
            logger.debug_rank0(f"{masked_locs.sum().item()=} \n {transfer_locs.sum().item()=}")

            # Ensure greedy unmask 1 token in 1st active block.
            if req.active_start_bid is not None:
                block_start = req.block_states[req.active_start_bid].start
                block_end = req.block_states[req.active_start_bid].end
                block_transfer = transfer_locs[block_start:block_end] # block S,
                if not block_transfer.any():
                    block_mask = masked_locs[block_start:block_end]
                    block_entropy = entropy_full[block_start:block_end]
                    block_entropy = torch.where(block_mask, block_entropy, torch.inf)
                    best_offset = block_entropy.argmin()
                    transfer_locs[block_start + best_offset] = True

                    logger.debug_rank0(f"first active need to greedy decode. after: transfer count: {transfer_locs.sum().item()=}")

            
            x_gpu = req.host_ids.to(x0.device) # FULL S
            x0_full = x_gpu.clone() # FULL S
            x0_full[req.cached_len:req.device_len] = x0 # INPUT S
            logger.debug_rank0(f"{req.device_len=}, {req.cached_len=}, {req.active_range=}, {x0.shape=}, {transfer_locs.shape=}, {req.host_ids.shape=}")
            x_gpu[transfer_locs] = x0_full[transfer_locs] # Full S
            x_write = x_gpu[req.active_range[0]: req.active_range[1]] # Active (Write) S.
            out_tokens_list.append(x_write)
            logger.debug_rank0(f"{x_write=}")


        out_tokens_gpu = torch.cat(out_tokens_list, dim=0)
        out_tokens_cpu = out_tokens_gpu.to("cpu", non_blocking=True)
            
            
        # for req in batch.reqs:
            # req.complete_one()
        # next_tokens_gpu = self.sampler.sample(logits[: batch.size], args).to(torch.int32)
        # next_tokens_cpu = next_tokens_gpu.to("cpu", non_blocking=True)
        copy_done_event = torch.cuda.Event()
        copy_done_event.record()
        return ForwardOutput(out_tokens_gpu, out_tokens_cpu, copy_done_event)
 
    def shutdown(self) -> None:
        self.graph_runner.destroy_cuda_graphs()
        torch.distributed.destroy_process_group()
        destroy_distributed()
