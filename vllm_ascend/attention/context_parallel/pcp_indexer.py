# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request-selective indexing over contiguous logical K blocks on replicated PCP caches."""

from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np
import torch
from vllm.distributed import get_pcp_group

from vllm_ascend.device.device_op import DeviceOperator

SFA_INDEXER_KERNEL_BLOCK_SIZE = 128
_SMALL_GRAPH_SLOTS = 2


@dataclass(frozen=True)
class PCPIndexerPlan:
    """Global scheduled batch rows, in slot order, for one model step."""

    requests: tuple[int, ...]
    slots: int
    full_graph: bool


def pcp_indexer_graph_slot_sizes(capacity: int) -> tuple[int, ...]:
    """Fixed collective widths for one FULL decode bucket, smallest first."""
    return (capacity,) if capacity <= _SMALL_GRAPH_SLOTS else (_SMALL_GRAPH_SLOTS, capacity)


def plan_pcp_indexer_step(
    batch, minimum: int, world_size: int, *, graph_capacity: int | None = None
) -> PCPIndexerPlan | None:
    """Minimize the longest visible KV scan, then the number of shared decode requests."""
    n = batch.num_reqs
    scheduled = batch.num_scheduled_tokens[:n]
    lengths = batch.num_computed_tokens_np[:n] + scheduled
    decode = (scheduled == 1) & ~batch.is_prefilling_np[:n]
    longest = int(lengths.max(where=decode, initial=0))
    if longest == 0 or longest < minimum:
        return None

    # With pages split at floor(num_pages * rank / world_size), every full
    # cycle gives each rank one page. Of the remaining tokens the largest
    # shard gets at most one extra page (the last rank gets a lone partial
    # page). This maximum is monotone in length, so only compute it once.
    page = SFA_INDEXER_KERNEL_BLOCK_SIZE
    cycles, tail = divmod(longest, world_size * page)
    target = cycles * page + min(page, tail)
    if not decode.all():
        # Eager batches can contain prefill or multi-token rows. Keep their
        # full visible lengths as a lower bound and ignore unscheduled rows.
        target = max(target, int(lengths.max(where=(scheduled > 0) & ~decode, initial=0)))
    requests = tuple(np.flatnonzero(decode & (lengths > target)).tolist())
    if not requests:
        return None
    if graph_capacity is None:
        return PCPIndexerPlan(requests, len(requests), False)
    assert len(requests) <= graph_capacity, "The FULL graph bucket must cover the selected global decode rows"
    slots = next(size for size in pcp_indexer_graph_slot_sizes(graph_capacity) if len(requests) <= size)
    return PCPIndexerPlan(requests, slots, True)


@dataclass
class PCPIndexerMetadata:
    query_start_loc: torch.Tensor
    key_lens: torch.Tensor
    visible_lengths: torch.Tensor
    block_table: torch.Tensor
    query_row: torch.Tensor  # Owner's local Q row, or -1 on a helper/unused slot.
    query_source: torch.Tensor  # TND row -> row in [padded local Q | shared Q].
    shared_row: torch.Tensor  # Slot -> native QLI row that produced this rank's candidates.
    key_start: torch.Tensor
    shard_seq_len: torch.Tensor
    output_source: torch.Tensor  # Local model row -> row in [local results | merged results | padding].
    native_metadata: dict[tuple[int, int, int], torch.Tensor] = field(default_factory=dict)


@dataclass
class UnshardedIndexerV2Inputs:
    """Full-history inputs shared by the ordinary decode layers for one forward."""

    query_start_loc: torch.Tensor
    key_lens: torch.Tensor
    block_table: torch.Tensor
    tokens: int
    match_sharded: bool
    native_metadata: dict[tuple[int, int, int], torch.Tensor] = field(default_factory=dict)

    @cached_property
    def visible_lengths(self) -> torch.Tensor:
        # Single-token decode. Repeated offsets skip empty request rows.
        ends = self.query_start_loc[1:]
        rows = torch.arange(self.tokens, dtype=torch.long, device=ends.device)
        request = torch.searchsorted(ends.long(), rows, right=True).clamp(max=ends.numel() - 1)
        return torch.where(rows < ends[-1], self.key_lens.index_select(0, request), 0).to(torch.int32).view(-1, 1)

    def scan(
        self,
        query: torch.Tensor,
        weights: torch.Tensor,
        query_scale: torch.Tensor,
        key_cache: torch.Tensor,
        key_scale: torch.Tensor,
        topk: int,
    ) -> torch.Tensor:
        if self.match_sharded:
            ids, _ = select_pcp_indexer_candidates(query, weights, query_scale, key_cache, key_scale, self, topk)
            return ids
        metadata = _v2_metadata(self, query, topk, mask_mode=3)
        ids, _ = torch.ops._C_ascend.npu_quant_lightning_indexer_v2(
            query.contiguous(),
            key_cache,
            weights.to(torch.float16).contiguous(),
            query_scale.reshape(query.shape[:-1]).to(torch.float16).contiguous(),
            key_scale.squeeze(2),
            topk,
            2,  # INT8
            cu_seqlens_q=self.query_start_loc,
            seqused_k=self.key_lens,
            block_table=self.block_table,
            metadata=metadata,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=1,
            return_value=0,
        )
        return ids


@dataclass
class PCPIndexerInputs:
    """Stable inputs to the mixed graph. The QLI layout is computed inside the model forward."""

    selection: torch.Tensor  # Global request/token rows, followed by slot count and local token count.
    restored: torch.Tensor
    lengths: torch.Tensor
    selected_table: torch.Tensor
    local_offsets: torch.Tensor
    local_lengths: torch.Tensor
    local_table: torch.Tensor
    tokens: int
    block_size: int

    @cached_property
    def metadata(self) -> PCPIndexerMetadata:
        return _build_native_layout(self)


def build_pcp_indexer_metadata(
    common, context, cache_group: int, block_size: int, graph_buffers: dict
) -> PCPIndexerInputs | None:
    plan = context.indexer_plan
    if plan is None:
        return None

    slots = plan.slots
    batch = context.global_batch
    count = len(plan.requests)
    # New host storage for each nonblocking transfer, including back-to-back steps.
    selection = np.zeros((2, slots + 1), dtype=np.int64)
    selection[0, :count] = plan.requests
    selection[1, :count] = batch.query_start_loc_np[selection[0, :count]]
    selection[:, -1] = (count, common.num_actual_tokens)

    n, tokens = common.num_reqs, common.num_input_tokens
    local_table = common.block_table_tensor[:n]
    global_table = context.global_block_tables[cache_group]
    key = (cache_group, tokens, n, slots)
    buffers = graph_buffers.get(key) if plan.full_graph else None
    if buffers is None:
        buffers = PCPIndexerInputs(
            selection=torch.empty(selection.shape, dtype=torch.long, device=common.seq_lens.device),
            restored=context.hidden_restore_idx.new_empty((slots,)),
            lengths=batch.seq_lens.new_empty((slots,)),
            selected_table=global_table.new_empty((slots, global_table.shape[1])),
            local_offsets=torch.empty_like(common.query_start_loc[: n + 1]),
            local_lengths=torch.empty_like(common.seq_lens[:n]),
            local_table=torch.empty_like(local_table),
            tokens=tokens,
            block_size=block_size,
        )
        if plan.full_graph:
            graph_buffers[key] = buffers
    elif buffers.selected_table.shape[1] != global_table.shape[1] or buffers.local_table.shape != local_table.shape:
        raise RuntimeError("PCP indexer block-table shape changed within a captured bucket")
    buffers.selection.copy_(torch.from_numpy(selection), non_blocking=True)
    request_rows, token_rows = buffers.selection[:, :slots].unbind()
    torch.index_select(context.hidden_restore_idx, 0, token_rows, out=buffers.restored)
    torch.index_select(batch.seq_lens, 0, request_rows, out=buffers.lengths)
    torch.index_select(global_table, 0, request_rows, out=buffers.selected_table)
    buffers.local_offsets.copy_(common.query_start_loc[: n + 1])
    buffers.local_lengths.copy_(common.seq_lens[:n])
    buffers.local_table.copy_(local_table)
    # Share captured addresses, but create fresh per-forward caches. This records
    # both layout and QLI metadata producers during capture, even after warmup.
    return replace(buffers)


def _build_native_layout(inputs: PCPIndexerInputs) -> PCPIndexerMetadata:
    group = get_pcp_group()
    device = inputs.selection.device
    slot_count = inputs.restored.numel()
    slots = torch.arange(slot_count, dtype=torch.long, device=device)
    count, actual = inputs.selection[:, -1].unbind()
    active = slots < count
    restored = inputs.restored.long()
    tokens, block_size = inputs.tokens, inputs.block_size
    owner_rank = restored // max(tokens, 1)
    local_row = restored - group.rank_in_group * tokens
    owns = active & (owner_rank == group.rank_in_group) & (local_row >= 0) & (local_row < actual)
    query_row = torch.where(owns, local_row, -1)

    # Keep helpers adjacent to the actual local tokens and leave padding at the end.
    ends = torch.minimum(inputs.local_offsets[1:], actual.to(inputs.local_offsets.dtype))
    local_reqs = ends.numel()
    helper = active & ~owns
    helper_ends = actual + helper.cumsum(0)
    shared_row = torch.where(owns, query_row, torch.where(helper, helper_ends - 1, 0))
    rows = torch.arange(tokens + slot_count, device=device)
    query_ends = torch.cat((ends, helper_ends.to(ends.dtype)))
    # The same right-sided lookup skips empty rows for Q routing and causal prefixes.
    request = torch.searchsorted(query_ends.long(), rows, right=True).clamp(max=query_ends.numel() - 1)
    helper_slot = (request - local_reqs).clamp_min(0)
    query_source = torch.where(rows < actual, rows, tokens + helper_slot)

    owner_request = request.index_select(0, query_row.clamp_min(0))
    # The plan selects unique single-token requests. Non-owners write to their
    # own appended rows, so the copy indices are unique even in padded buckets.
    request_dst = torch.where(owns & (owner_request < local_reqs), owner_request, local_reqs + slots)
    shared_sources = rows[tokens:]
    output_dst = torch.where(owns, query_row, shared_sources)
    output_source = rows.clone().index_copy_(0, output_dst, shared_sources)[:tokens]
    output_source = torch.where(rows[:tokens] < actual, output_source, tokens + slot_count)

    lengths = torch.where(active, inputs.lengths, 0)
    blocks = (lengths + block_size - 1) // block_size
    first = blocks * group.rank_in_group // group.world_size
    end = blocks * (group.rank_in_group + 1) // group.world_size
    key_start = first * block_size
    shard_len = (torch.minimum(lengths, end * block_size) - key_start).clamp_min(0)
    local_table = inputs.local_table
    full_table = inputs.selected_table
    columns = first[:, None] + torch.arange(local_table.shape[1], device=device)
    shard_table = torch.where(
        columns < end[:, None], full_table.gather(1, columns.clamp(max=full_table.shape[1] - 1)), 0
    )
    block_table = torch.cat((local_table, shard_table))
    block_table.index_copy_(0, request_dst, shard_table.to(block_table.dtype))
    # Native QLI can require a placeholder key even when this rank owns no visible blocks.
    native_len = shard_len.clamp_min(1)
    key_lens = torch.cat((inputs.local_lengths, native_len))
    key_lens.index_copy_(0, request_dst, native_len.to(key_lens.dtype))
    # Apply causal visibility using the true shard lengths, including empty shards.
    true_lens = torch.cat((inputs.local_lengths, shard_len))
    true_lens.index_copy_(0, request_dst, shard_len.to(true_lens.dtype))
    remaining = query_ends.index_select(0, request) - 1 - rows
    visible = torch.where(rows < query_ends[-1], (true_lens.index_select(0, request) - remaining).clamp_min(0), 0)
    return PCPIndexerMetadata(
        visible_lengths=visible.to(torch.int32).reshape(-1, 1),
        query_start_loc=torch.nn.functional.pad(query_ends, (1, 0)),
        key_lens=key_lens,
        block_table=block_table,
        query_row=query_row,
        query_source=query_source,
        shared_row=shared_row,
        key_start=key_start,
        shard_seq_len=shard_len,
        output_source=output_source,
    )


def _v2_metadata(
    metadata: PCPIndexerMetadata | UnshardedIndexerV2Inputs, query: torch.Tensor, topk: int, mask_mode: int
) -> torch.Tensor:
    heads, dim = query.shape[1:]
    shape_key = (heads, dim, topk)
    if shape_key not in metadata.native_metadata:
        metadata.native_metadata[shape_key] = torch.ops._C_ascend.npu_quant_lightning_indexer_v2_metadata(
            heads,
            1,
            dim,
            topk,
            2,  # V2 QUANT_MODE_INT8 (the old torch_npu API used 0).
            cu_seqlens_q=metadata.query_start_loc,
            seqused_k=metadata.key_lens,
            batch_size=metadata.key_lens.shape[0],
            max_seqlen_q=-1,
            max_seqlen_k=-1,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=mask_mode,
            cmp_ratio=1,
        )
    return metadata.native_metadata[shape_key]


def select_pcp_indexer_candidates(
    query: torch.Tensor,
    weights: torch.Tensor,
    query_scale: torch.Tensor,
    key_cache: torch.Tensor,
    key_scale: torch.Tensor,
    metadata: PCPIndexerMetadata | UnshardedIndexerV2Inputs,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scan the supplied PA_BBND pages and return indices and native A3 FP32 comparator scores."""
    return DeviceOperator.indexer_select_local_candidates(
        query,
        weights,
        key_cache,
        key_scale,
        metadata.block_table,
        metadata.query_start_loc,
        metadata.key_lens,
        query_scale,
        metadata.visible_lengths,
        qli_metadata=_v2_metadata(metadata, query, topk, mask_mode=0),
        topk=topk,
    )


def _exchange_pcp_query_fields(
    fields: tuple[torch.Tensor, ...], metadata: PCPIndexerMetadata
) -> tuple[torch.Tensor, ...]:
    """Exchange the owner's query fields in one fixed-size byte collective."""
    slots = metadata.query_row.numel()
    tokens = metadata.output_source.numel()
    widths = tuple(field.shape[1:].numel() * field.element_size() for field in fields)
    if fields[0].shape[0]:
        row = metadata.query_row.clamp_min(0)
        payload = torch.cat(
            tuple(
                field.index_select(0, row).contiguous().view(torch.int8).reshape(slots, width)
                for field, width in zip(fields, widths)
            ),
            dim=1,
        )
        payload = torch.where(metadata.query_row[:, None] >= 0, payload, 0)
    else:
        payload = fields[0].new_zeros((slots, sum(widths)), dtype=torch.int8)
    # Each active slot has one owner and the other ranks contribute zero bytes.
    shared = get_pcp_group().all_reduce(payload)

    result = []
    for local, raw in zip(fields, shared.split(widths, dim=1)):
        remote = raw.contiguous().view(local.dtype).reshape(slots, *local.shape[1:])
        # The source map uses the padded model extent as the base of the shared rows.
        if local.shape[0] < tokens:
            local = torch.cat((local, local.new_zeros((tokens - local.shape[0], *local.shape[1:]))))
        result.append(torch.cat((local[:tokens], remote)).index_select(0, metadata.query_source))
    return tuple(result)


def prepare_pcp_indexer_queries(
    query: torch.Tensor, weights: torch.Tensor, query_scale: torch.Tensor, metadata: PCPIndexerMetadata
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exchange C8 queries with FP16 weights and scales."""
    scales = query_scale.reshape(-1, query.shape[1]).to(torch.float16)
    query, weights, scales = _exchange_pcp_query_fields((query, weights.to(torch.float16), scales), metadata)
    return query, weights, scales


def run_pcp_indexer_bf16(
    query: torch.Tensor,
    weights: torch.Tensor,
    key_cache: torch.Tensor,
    inputs: PCPIndexerInputs,
    topk: int,
) -> torch.Tensor:
    """Scan paged shards and re-rank only their candidate union with native BF16 Top-K."""
    if query.dtype != torch.bfloat16 or key_cache.dtype != torch.bfloat16:
        raise ValueError("Native BF16 PCP indexer requires BF16 queries and key cache")
    output_tokens = query.shape[0]
    metadata = inputs.metadata
    query, weights = _exchange_pcp_query_fields((query, weights), metadata)
    indices = DeviceOperator.indexer_select_bf16(
        query,
        key_cache,
        weights,
        metadata.key_lens.to(torch.int32),
        topk=topk,
        query_ends=metadata.query_start_loc[1:].to(torch.int32),
        block_table=metadata.block_table.to(torch.int32),
    )
    return _merge_pcp_bf16_candidates(indices, query, weights, key_cache, inputs, output_tokens)


def _merge_pcp_bf16_candidates(
    indices: torch.Tensor,
    query: torch.Tensor,
    weights: torch.Tensor,
    key_cache: torch.Tensor,
    inputs: PCPIndexerInputs,
    output_tokens: int,
) -> torch.Tensor:
    metadata = inputs.metadata
    local_ids = indices.index_select(0, metadata.shared_row).squeeze(1)
    slots, topk = local_ids.shape
    sentinel = torch.iinfo(torch.int32).max
    valid = (local_ids >= 0) & (local_ids < metadata.shard_seq_len[:, None])
    global_ids = torch.where(valid, local_ids + metadata.key_start.to(local_ids.dtype)[:, None], sentinel)
    group = get_pcp_group()
    gathered = group.all_gather(global_ids, dim=0)
    if output_tokens == 0:
        return indices[:0]

    # One request can occupy at most one local token. Bound the dense workspace
    # by the local model shape even when the global graph captures many slots.
    slot_ids = torch.arange(slots, device=indices.device)
    owned = metadata.query_row >= 0
    selected = torch.argsort(torch.where(owned, slot_ids, slot_ids + slots))[: min(slots, output_tokens)]
    candidates = gathered.view(group.world_size, slots, topk).index_select(1, selected)
    candidates = candidates.transpose(0, 1).reshape(selected.numel(), -1).sort(dim=1).values
    valid = (candidates != sentinel) & owned.index_select(0, selected)[:, None]
    lengths = valid.sum(dim=1, dtype=torch.int32)
    safe_ids = torch.where(valid, candidates, 0).long()
    tables = inputs.selected_table.index_select(0, selected)
    pages = torch.where(valid, tables.gather(1, safe_ids // inputs.block_size), 0).long()
    keys = key_cache[pages, safe_ids % inputs.block_size]
    rows = metadata.shared_row.index_select(0, selected)
    # PA_BSND inference returns IDs only. Run the same native operator on the
    # gathered keys, with padding excluded by lengths and the final ID mask.
    positions = DeviceOperator.indexer_select_bf16(
        query.index_select(0, rows).unsqueeze(1),
        keys,
        weights.index_select(0, rows).unsqueeze(1),
        lengths.clamp_min(1),
        topk=topk,
    )[:, 0, 0]
    valid_positions = (positions >= 0) & (positions < lengths[:, None])
    positions = torch.where(valid_positions, positions, 0).long()
    merged_ids = torch.where(valid_positions, candidates.gather(1, positions), -1)
    merged = indices.new_full((slots, 1, topk), -1).index_copy_(0, selected, merged_ids.unsqueeze(1))
    padding = indices.new_full((1, 1, topk), -1)
    sources = torch.cat((indices[: inputs.tokens], merged, padding))
    return sources.index_select(0, metadata.output_source[:output_tokens])


def finish_pcp_indexer_topk(topk_indices, topk_scores, metadata: PCPIndexerMetadata, output_tokens: int):
    """Exchange one packet per slot and merge directly into the owner's output rows."""
    # Ordinary graphs and installations without Triton never load these kernels.
    from vllm_ascend.ops.triton.pcp_indexer_candidates import merge_sorted_candidates, pack_sorted_candidates

    group = get_pcp_group()
    pairs = pack_sorted_candidates(
        topk_indices, topk_scores, metadata.shared_row, metadata.key_start, metadata.shard_seq_len
    )
    gathered = group.all_gather(pairs, dim=0)
    return merge_sorted_candidates(
        gathered, topk_indices, metadata.output_source, output_tokens, metadata.shared_row.numel(), group.world_size
    )
