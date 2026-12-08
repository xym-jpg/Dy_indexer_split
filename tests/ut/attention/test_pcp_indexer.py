# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from tests.pcp_indexer_utils import merge_candidates_torch, pack_topk_candidates
from vllm_ascend.attention.context_parallel import pcp_indexer


@pytest.mark.parametrize(
    "lengths,minimum,expected",
    [
        ([262144] + [2048] * 7, 131073, (0,)),
        ([2048, 159744, 165888] + [2048] * 5, 160000, (1, 2)),
        ([159744, 159744, 2048], 159744, (0, 1)),
        ([165888, 159744, 131072, 2048], 160000, (0, 1, 2)),
        ([159744, 159744], 159745, ()),
        ([262144, 32768, 32769], 131073, (0, 2)),
        ([262145, 32769, 32770], 131073, (0, 2)),
        ([128, 64], 0, ()),
        ([], 0, ()),
    ],
)
@pytest.mark.parametrize("graph_capacity", [None, 8])
def test_step_plan(lengths, minimum, expected, graph_capacity):
    n = len(lengths)
    # The backing arrays also contain a stale row beyond the real requests.
    batch = SimpleNamespace(
        num_reqs=n,
        num_scheduled_tokens=np.ones(n + 1, dtype=np.int32),
        num_computed_tokens_np=np.array([*lengths, 999999]) - 1,
        is_prefilling_np=np.zeros(n + 1, dtype=bool),
    )
    plan = pcp_indexer.plan_pcp_indexer_step(batch, minimum, 8, graph_capacity=graph_capacity)
    if expected:
        slots = len(expected) if graph_capacity is None else (2 if len(expected) <= 2 else 8)
        assert plan == pcp_indexer.PCPIndexerPlan(expected, slots, graph_capacity is not None)
    else:
        assert plan is None


def test_mixed_step_keeps_full_scans_and_ignores_unscheduled_rows():
    batch = SimpleNamespace(
        num_reqs=5,
        num_scheduled_tokens=np.array([1, 1, 1, 3, 0]),
        num_computed_tokens_np=np.array([159999, 119999, 99999, 119997, 999999]),
        is_prefilling_np=np.array([False, False, True, False, False]),
    )
    assert pcp_indexer.plan_pcp_indexer_step(batch, 150000, 8).requests == (0,)
    batch.num_computed_tokens_np[2] = 160000
    assert pcp_indexer.plan_pcp_indexer_step(batch, 150000, 8) is None


@pytest.mark.parametrize("world", [2, 3, 8])
def test_step_plan_minimizes_peak_then_number_selected(world):
    # Independent oracle. Partition the actual pages on every rank and try
    # every subset, including ties and lengths near a partial last page.
    page = pcp_indexer.SFA_INDEXER_KERNEL_BLOCK_SIZE

    def native_peak(length):
        pages = (length + page - 1) // page
        ends = [min(length, (pages * r // world) * page) for r in range(world + 1)]
        return max(end - start for start, end in zip(ends, ends[1:]))

    for longest in range(world * page - 1, 2 * world * page + 2):
        peak = native_peak(longest)
        lengths = np.array([longest, longest, peak, peak + 1])
        batch = SimpleNamespace(
            num_reqs=len(lengths),
            num_scheduled_tokens=np.ones(4, dtype=int),
            num_computed_tokens_np=lengths - 1,
            is_prefilling_np=np.zeros(4, dtype=bool),
        )
        shard_peaks = [native_peak(length) for length in lengths]

        def objective(selected, lengths=lengths, shard_peaks=shard_peaks):
            return max(shard_peaks[i] if i in selected else length for i, length in enumerate(lengths)), len(selected)

        plan = pcp_indexer.plan_pcp_indexer_step(batch, 0, world)
        best = min(objective({i for i in range(4) if mask & (1 << i)}) for mask in range(16))
        assert objective(plan.requests if plan else ()) == best


def score_row(query, weights, scales, cache, table, length, topk):
    keys = cache[table.long()].reshape(-1, query.shape[-1])[:length].float()
    logits = ((query.float() @ keys.T).relu() * (weights * scales).float()[:, None]).sum(0)
    order = torch.argsort(logits, descending=True, stable=True)[:topk]
    return order.to(torch.int32), logits[order]


def score_batch(query, weights, scales, cache, metadata, topk):
    indices = torch.full((query.shape[0], 1, topk), -1, dtype=torch.int32)
    scores = torch.full(indices.shape, -torch.inf)
    bounds = metadata.query_start_loc.tolist()
    for i, (start, end) in enumerate(zip(bounds, bounds[1:])):
        for row in range(start, end):
            visible = int(metadata.visible_lengths[row, 0])
            order, values = score_row(
                query[row], weights[row], scales[row], cache, metadata.block_table[i], visible, topk
            )
            indices[row, 0, : order.numel()] = order
            scores[row, 0, : order.numel()] = values
    return indices, scores


def native_bf16_topk_reference(query, key, weights, key_lens, *, topk, query_ends=None, block_table=None):
    assert query.dtype == key.dtype == torch.bfloat16
    assert weights.dtype == torch.float32
    if block_table is not None:
        ends = [0, *query_ends.tolist()]
        visible = torch.zeros(query.shape[0], 1, dtype=torch.int32)
        for req, (start, end) in enumerate(zip(ends, ends[1:])):
            visible[start:end, 0] = (key_lens[req] - torch.arange(end - start - 1, -1, -1)).clamp_min(0)
        metadata = SimpleNamespace(query_start_loc=torch.tensor(ends), visible_lengths=visible, block_table=block_table)
        return score_batch(query, weights, torch.ones_like(weights), key.squeeze(2), metadata, topk)[0]

    indices = torch.full((query.shape[0], 1, 1, topk), -1, dtype=torch.int32)
    for batch, length in enumerate(key_lens.tolist()):
        w = weights[batch, 0]
        selected, _ = score_row(query[batch, 0], w, torch.ones_like(w), key[batch], torch.arange(length), length, topk)
        indices[batch, 0, 0, : selected.numel()] = selected
    return indices


@pytest.mark.parametrize("bf16", [False, True], ids=["int8", "bf16"])
@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("full_graph", [False, True])
def test_multiple_requests_exchange_real_rank_payloads_and_restore_outputs(monkeypatch, world, full_graph, bf16):
    # Both collectives exchange the actual tensors emitted by every participant.
    # Keep one model bucket across steps while changing owners, lengths and physical pages.
    # Simulate both collectives with real per-rank packets. Single-card replay
    # tests compare the production Triton kernels to these same reference ops.
    def reference_pack(ids, scores, shared, start, length):
        return pack_topk_candidates(ids[shared, 0], scores[shared, 0], start, length)

    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ops.triton.pcp_indexer_candidates",
        SimpleNamespace(pack_sorted_candidates=reference_pack, merge_sorted_candidates=merge_candidates_torch),
    )
    rank_local = threading.local()
    monkeypatch.setattr(pcp_indexer, "get_pcp_group", lambda: rank_local.group)
    monkeypatch.setattr(pcp_indexer.DeviceOperator, "indexer_select_bf16", native_bf16_topk_reference)
    barrier = threading.Barrier(world, timeout=15)
    packets = [None] * world
    tokens, block, topk, heads, dim = 5, 4, 5, 2, 4
    generator = torch.Generator().manual_seed(193)
    cache = torch.randint(-3, 4, (24, block, dim), generator=generator, dtype=torch.int8)
    if bf16:
        cache = cache.bfloat16()
    storage = [{} for _ in range(world)]
    scenarios = [
        ([0, 1, 0], [7, 12, 1], [1, 1, 1], (0,)),
        ([1, 0, 1], [12, 4, 15], [1, 1, 1], (0, 2)),
        ([1, 0, 1], [1, 15, 16], [1, 1, 1], (0, 1, 2)),
        ([0, 1, 0], [8, 2, 3], [1, 1, 1] if full_graph else [3, 1, 1], (1, 2)),
        ([1], [1], [1], (0,)),
    ]

    def run_step(owners, lengths, scheduled, selected):
        offsets = np.cumsum([0, *scheduled])
        table = torch.randperm(24, generator=generator).view(6, 4)[: len(owners)].int()
        q = torch.randint(-3, 4, (offsets[-1], heads, dim), generator=generator, dtype=torch.int8)
        w = torch.randint(-3, 4, (offsets[-1], heads), generator=generator).half()
        scale = torch.randint(1, 5, w.shape, generator=generator).half() / 2
        q[:, 0, :2] = torch.tensor([-128, 127], dtype=torch.int8)
        w[:, 0] = -0.0
        scale[:, 0] = 0.333251953125
        if bf16:
            q = q.bfloat16()
            w = w.float()
            w[:, 1] += 0.3349609375
            scale = torch.ones_like(w)
        rows_by_rank = [[i for i, owner in enumerate(owners) if owner == r] for r in range(world)]
        restore = torch.empty(offsets[-1], dtype=torch.int32)
        for r, reqs in enumerate(rows_by_rank):
            pos = r * tokens
            for i in reqs:
                restore[offsets[i] : offsets[i + 1]] = torch.arange(pos, pos + scheduled[i])
                pos += scheduled[i]
        batch = SimpleNamespace(query_start_loc_np=offsets, seq_lens=torch.tensor(lengths, dtype=torch.int32))
        slots = (2 if len(selected) <= 2 else 8) if full_graph else len(selected)
        context = SimpleNamespace(
            global_batch=batch,
            global_block_tables=(table,),
            hidden_restore_idx=restore,
            indexer_plan=pcp_indexer.PCPIndexerPlan(selected, slots, full_graph),
        )

        def run_rank(rank):
            def all_gather(packet, dim):
                assert packet.numel() == slots * topk * (1 if bf16 else 2)
                assert packet.dtype == torch.int32
                packets[rank] = packet
                barrier.wait()
                gathered = torch.cat(packets, dim=dim)
                barrier.wait()
                return gathered

            def all_reduce(packet):
                assert packet.dtype == torch.int8
                assert packet.shape == (slots, heads * ((2 if bf16 else 1) * dim + 4))
                for slot in range(slots):
                    if slot >= len(selected) or owners[selected[slot]] != rank:
                        assert (packet[slot] == 0).all()
                packets[rank] = packet
                barrier.wait()
                reduced = torch.stack(packets).sum(dim=0, dtype=torch.int8)
                barrier.wait()
                return reduced

            rank_local.group = SimpleNamespace(
                rank_in_group=rank, world_size=world, all_gather=all_gather, all_reduce=all_reduce
            )
            reqs = rows_by_rank[rank]
            local_rows = [j for i in reqs for j in range(offsets[i], offsets[i + 1])]
            actual = len(local_rows)
            local_ends = np.cumsum([0, *(scheduled[i] for i in reqs)]).tolist()
            padded_reqs = tokens if full_graph else len(reqs)
            # FULL FIA gives its padding rows real model offsets, including on idle ranks.
            local_ends += list(range(actual + 1, actual + 1 + padded_reqs - len(reqs)))
            local_table = torch.zeros((padded_reqs, table.shape[1]), dtype=table.dtype)
            local_table[: len(reqs)] = table[reqs]
            common = SimpleNamespace(
                num_actual_tokens=actual,
                num_input_tokens=tokens,
                num_reqs=padded_reqs,
                query_start_loc=torch.tensor(local_ends, dtype=torch.int32),
                block_table_tensor=local_table,
                seq_lens=torch.tensor([lengths[i] for i in reqs] + [0] * (padded_reqs - len(reqs)), dtype=torch.int32),
            )
            inputs = pcp_indexer.build_pcp_indexer_metadata(common, context, 0, block, storage[rank])
            layout = inputs.metadata
            assert inputs.metadata is layout
            if full_graph:
                saved = storage[rank][0, tokens, padded_reqs, slots]
                assert saved.local_table.data_ptr() == inputs.local_table.data_ptr()
                assert "metadata" not in vars(saved)
            else:
                assert not storage[rank]
            for s, req in enumerate(selected):
                blocks = (lengths[req] + block - 1) // block
                first = blocks * rank // world * block
                last = min(lengths[req], blocks * (rank + 1) // world * block)
                assert (layout.key_start[s].item(), layout.shard_seq_len[s].item()) == (first, last - first)
            local_q, local_w, local_scale = (x[local_rows] for x in (q, w, scale))
            if full_graph or actual:

                def pad(x):
                    return torch.cat((x, x.new_zeros((tokens - actual, *x.shape[1:]))))

                local_q, local_w, local_scale = (pad(x) for x in (local_q, local_w, local_scale))
            if bf16:
                result = pcp_indexer.run_pcp_indexer_bf16(local_q, local_w, cache.unsqueeze(2), inputs, topk)
            else:
                nq, nw, ns = pcp_indexer.prepare_pcp_indexer_queries(local_q, local_w, local_scale, layout)
                for s, req in enumerate(selected):
                    native_row = layout.shared_row[s]
                    torch.testing.assert_close(nq[native_row], q[offsets[req]])
                    torch.testing.assert_close(nw[native_row].view(torch.int16), w[offsets[req]].view(torch.int16))
                    torch.testing.assert_close(ns[native_row].view(torch.int16), scale[offsets[req]].view(torch.int16))
                ids, scores = score_batch(nq, nw, ns, cache, layout, topk)
                result = pcp_indexer.finish_pcp_indexer_topk(ids, scores, layout, local_q.shape[0])
            for row, global_row in enumerate(local_rows):
                req = int(np.searchsorted(offsets, global_row, side="right") - 1)
                visible = lengths[req] - (offsets[req + 1] - global_row - 1)
                expected, _ = score_row(
                    q[global_row], w[global_row], scale[global_row], cache, table[req], visible, topk
                )
                torch.testing.assert_close(result[row, 0, : len(expected)], expected)
                assert (result[row, 0, len(expected) :] == -1).all()
            assert (result[actual:] == -1).all()

        with ThreadPoolExecutor(max_workers=world) as pool:
            list(pool.map(run_rank, range(world)))

    for scenario in scenarios:
        run_step(*scenario)
    if full_graph:
        for buffers in storage:
            assert set(buffers) == {(0, tokens, tokens, 2), (0, tokens, tokens, 8)}
            assert len({entry.selection.data_ptr() for entry in buffers.values()}) == 2


def test_layout_preserves_empty_rows_and_prefill_while_routing_owned_slots(monkeypatch):
    monkeypatch.setattr(pcp_indexer, "get_pcp_group", lambda: SimpleNamespace(rank_in_group=1, world_size=3))
    local_table = torch.arange(1, 25, dtype=torch.int32).view(6, 4)
    local_lengths = torch.tensor([0, 1, 0, 12, 7, 0], dtype=torch.int32)
    inputs = pcp_indexer.PCPIndexerInputs(
        selection=torch.tensor([[0, 0, 0, 0, 0, 4], [0, 0, 0, 0, 0, 5]]),
        restored=torch.tensor([11, 2, 7, 14, 8]),
        lengths=torch.tensor([7, 5, 1, 13, 100], dtype=torch.int32),
        selected_table=torch.arange(101, 121, dtype=torch.int32).view(5, 4),
        local_offsets=torch.tensor([0, 0, 1, 1, 4, 5, 6], dtype=torch.int32),
        local_lengths=local_lengths,
        local_table=local_table,
        tokens=7,
        block_size=4,
    )
    layout = inputs.metadata

    assert layout.query_start_loc.tolist() == [0, 0, 1, 1, 4, 5, 5, 5, 6, 6, 7, 7]
    assert layout.query_source.tolist() == [0, 1, 2, 3, 4, 8, 10, 11, 11, 11, 11, 11]
    assert layout.shared_row.tolist() == [4, 5, 0, 6, 0]
    assert layout.output_source.tolist() == [9, 1, 2, 3, 7, 12, 12]
    assert layout.visible_lengths.flatten().tolist() == [0, 10, 11, 12, 4, 4, 4, 0, 0, 0, 0, 0]
    assert layout.key_lens.tolist() == [0, 1, 0, 12, 4, 0, 4, 4, 1, 4, 1]
    assert layout.block_table[1].tolist() == [0, 0, 0, 0]
    assert layout.block_table[4].tolist() == [101, 0, 0, 0]
    assert layout.block_table[9].tolist() == [114, 0, 0, 0]
    torch.testing.assert_close(layout.block_table[[0, 2, 3, 5]], local_table[[0, 2, 3, 5]])
    torch.testing.assert_close(local_table, torch.arange(1, 25, dtype=torch.int32).view(6, 4))
    assert local_lengths.tolist() == [0, 1, 0, 12, 7, 0]


def test_traced_layout_reads_new_lengths_owners_and_slot_counts(monkeypatch):
    monkeypatch.setattr(pcp_indexer, "get_pcp_group", lambda: SimpleNamespace(rank_in_group=0, world_size=2))

    class Layout(torch.nn.Module):
        def forward(self, selection, restored, lengths, selected_table, offsets, local_lengths, local_table):
            inputs = pcp_indexer.PCPIndexerInputs(
                selection,
                restored,
                lengths,
                selected_table,
                offsets,
                local_lengths,
                local_table,
                tokens=2,
                block_size=4,
            )
            batch = inputs.metadata
            return (
                batch.query_start_loc,
                batch.key_lens,
                batch.block_table,
                batch.query_row,
                batch.query_source,
                batch.shared_row,
                batch.key_start,
                batch.shard_seq_len,
                batch.output_source,
                batch.visible_lengths,
            )

    selection = torch.zeros(2, 3, dtype=torch.int64)
    selection[:, -1] = torch.tensor([1, 2])
    restored = torch.tensor([0, 0])
    lengths = torch.tensor([1, 1], dtype=torch.int32)
    table = torch.arange(8, dtype=torch.int32).view(2, 4)
    args = (
        selection,
        restored,
        lengths,
        table,
        torch.tensor([0, 1, 2], dtype=torch.int32),
        lengths.clone(),
        table.clone(),
    )
    layout = Layout()
    traced = torch.export.export(layout, args).module()
    for count, actual, owners, kv in [(2, 2, [2, 1], [13, 7]), (1, 0, [2, 0], [3, 1])]:
        selection[:, -1] = torch.tensor([count, actual])
        restored.copy_(torch.tensor(owners))
        lengths.copy_(torch.tensor(kv))
        table.copy_(table.flip(1))
        torch.testing.assert_close(traced(*args), layout(*args))


def test_v2_returns_scores_once_and_reuses_batch_metadata_across_layers(monkeypatch):
    q = torch.zeros(3, 32, 128, dtype=torch.int8)
    cache = torch.zeros(8, 128, 1, 128, dtype=torch.int8)[::2]
    scales = torch.ones(8, 128, 1, 1, dtype=torch.float16)[::2]
    batch = SimpleNamespace(
        query_start_loc=torch.tensor([0, 2, 2], dtype=torch.int32),
        key_lens=torch.tensor([129, 128], dtype=torch.int32),
        block_table=torch.tensor([[0, 1], [2, 3]], dtype=torch.int32),
        visible_lengths=torch.tensor([[128], [129], [0]], dtype=torch.int32),
        native_metadata={},
    )
    produced = torch.zeros(1024, dtype=torch.int32)
    outputs = (torch.zeros(3, 1, 2048, dtype=torch.int32), torch.ones(3, 1, 2048))
    producer, native = Mock(return_value=produced), Mock(return_value=outputs)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_quant_lightning_indexer_v2_metadata", producer, raising=False)
    monkeypatch.setattr(pcp_indexer.DeviceOperator, "indexer_select_local_candidates", native)
    for _ in range(2):
        assert (
            pcp_indexer.select_pcp_indexer_candidates(
                q, torch.ones(3, 32), torch.ones(3, 32), cache, scales, batch, 2048
            )
            is outputs
        )
    assert producer.call_count == 1
    assert native.call_count == 2
    assert producer.call_args.kwargs["mask_mode"] == 0
    assert producer.call_args.kwargs["cmp_ratio"] == 1
    assert native.call_args.kwargs == {"qli_metadata": produced, "topk": 2048}
    assert native.call_args.args[2] is cache
    assert native.call_args.args[3] is scales
    assert native.call_args.args[4] is batch.block_table
    assert native.call_args.args[5] is batch.query_start_loc
    assert native.call_args.args[6] is batch.key_lens
    assert native.call_args.args[8] is batch.visible_lengths


@pytest.mark.parametrize("match_sharded", [False, True])
def test_ordinary_v2_scans_full_cache_without_collectives(monkeypatch, match_sharded):
    offsets = torch.tensor([0, 1, 1, 2], dtype=torch.int32)
    lengths = torch.tensor([131073, 0, 159744], dtype=torch.int32)
    table = torch.tensor([[9, 3], [0, 0], [7, 1]], dtype=torch.int32)
    query = torch.zeros(4, 32, 128, dtype=torch.int8)
    key = torch.zeros(8, 128, 1, 128, dtype=torch.int8)[::2]
    kscale = torch.ones(8, 128, 1, 1, dtype=torch.float16)[::2]
    weights = torch.ones(4, 32)
    ids = torch.zeros(4, 1, 2048, dtype=torch.int32)
    public = Mock(return_value=(ids, None))
    candidates = Mock(return_value=(ids, torch.zeros_like(ids, dtype=torch.float32)))
    producer = Mock(return_value=torch.empty(1024, dtype=torch.int32))
    monkeypatch.setattr(pcp_indexer, "get_pcp_group", Mock(side_effect=AssertionError("unexpected PCP collective")))
    monkeypatch.setattr(torch.ops._C_ascend, "npu_quant_lightning_indexer_v2_metadata", producer, raising=False)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_quant_lightning_indexer_v2", public, raising=False)
    monkeypatch.setattr(pcp_indexer.DeviceOperator, "indexer_select_local_candidates", candidates)
    for step in range(2):
        lengths[0] += step
        inputs = pcp_indexer.UnshardedIndexerV2Inputs(offsets, lengths, table, 4, match_sharded)
        for _ in range(2):  # two indexer layers using the same per-forward metadata
            assert inputs.scan(query, weights, weights, key, kscale, 2048) is ids
        assert producer.call_count == step + 1
        assert producer.call_args.kwargs["mask_mode"] == (0 if match_sharded else 3)
        assert producer.call_args.kwargs["cu_seqlens_q"] is offsets
        assert producer.call_args.kwargs["seqused_k"] is lengths
        if match_sharded:
            public.assert_not_called()
            args = candidates.call_args.args
            assert args[2] is key and args[4] is table and args[6] is lengths
            assert args[8].flatten().tolist() == [131073 + step, 159744, 0, 0]
        else:
            candidates.assert_not_called()
            assert public.call_args.kwargs["return_value"] == 0
            assert public.call_args.kwargs["mask_mode"] == 3
            assert public.call_args.kwargs["block_table"] is table
            assert public.call_args.args[4].stride(0) == kscale.stride(0)
            assert public.call_args.args[2].dtype == public.call_args.args[3].dtype == torch.float16


def test_ordinary_candidate_prefixes_follow_replayed_request_rows():
    class Visible(torch.nn.Module):
        def forward(self, offsets, lengths):
            return pcp_indexer.UnshardedIndexerV2Inputs(offsets, lengths, torch.empty(0), 4, True).visible_lengths

    offsets = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    lengths = torch.tensor([127, 4096, 159744], dtype=torch.int32)
    traced = torch.export.export(Visible(), (offsets, lengths)).module()
    offsets.copy_(torch.tensor([0, 0, 1, 2]))
    lengths.copy_(torch.tensor([0, 160001, 262144]))
    assert traced(offsets, lengths).flatten().tolist() == [160001, 262144, 0, 0]
    offsets.zero_()
    assert traced(offsets, lengths).flatten().tolist() == [0, 0, 0, 0]
