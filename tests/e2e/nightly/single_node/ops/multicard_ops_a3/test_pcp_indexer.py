# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay both decode indexers with new request owners and paged KV inputs on PCP2/4/8."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    init_distributed_environment,
    init_model_parallel_group,
)

from vllm_ascend.attention.context_parallel import pcp_indexer
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.utils import enable_custom_op

torch_npu = pytest.importorskip("torch_npu")
WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))
pytestmark = pytest.mark.skipif(WORLD_SIZE not in (2, 4, 8), reason="requires PCP2/4/8")


@pytest.mark.parametrize("ordinary_v2", [False, True, "match_sharded", "bf16"])
@torch.inference_mode()
def test_threshold_changes_and_owner_switch_in_the_same_captured_bucket(monkeypatch, ordinary_v2):
    topk, minimum = 2048, 131073
    bf16 = ordinary_v2 == "bf16"
    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    if not bf16:
        assert enable_custom_op()
    init_distributed_environment(
        world_size=WORLD_SIZE, rank=rank, local_rank=local_rank, distributed_init_method="env://", backend="hccl"
    )
    group = init_model_parallel_group(
        [list(range(WORLD_SIZE))],
        local_rank=local_rank,
        backend="hccl",
        group_name="pcp_indexer_test",
        use_device_communicator=True,
    )
    monkeypatch.setattr(pcp_indexer, "get_pcp_group", lambda: group)
    try:
        tokens, heads, dim, block = 2, 32, 128, 128
        capacity = tokens * WORLD_SIZE
        scenarios = [
            ([0, 1, 0], [minimum - 1, 1, 128], ()),
            ([0, 1, 0], [minimum, 128, 1], (0,)),
            ([1, 0, 1], [minimum + block, minimum - block, 1], (0, 1)),
            ([0, 1, 0], [minimum + block, minimum + 1, minimum + 3], (0, 1, 2)),
            ([WORLD_SIZE - 1], [minimum], (0,)),
            ([1, 0], [1, 127], ()),
        ]
        width = (max(max(lengths) for _, lengths, _ in scenarios) + block - 1) // block
        rng = torch.Generator().manual_seed(24)
        keys_cpu = torch.randint(-4, 5, (3 * width, block, 1, dim), dtype=torch.int8, generator=rng)
        if bf16:
            keys_cpu = keys_cpu.bfloat16()
        cache = keys_cpu.npu()
        kscale = None if bf16 else torch.ones(cache.shape[:3] + (1,), device="npu", dtype=torch.float16)
        q = torch.zeros(tokens, heads, dim, device="npu", dtype=cache.dtype)
        w = torch.ones(tokens, heads, device="npu", dtype=torch.bfloat16 if bf16 else torch.float16)
        scale = torch.ones_like(w)
        local_table = torch.zeros(tokens, width, dtype=torch.int32, device="npu")
        local_lens = torch.zeros(tokens, dtype=torch.int32, device="npu")
        offsets = torch.arange(tokens + 1, device="npu", dtype=torch.int32)
        common = SimpleNamespace(
            num_reqs=tokens,
            num_input_tokens=tokens,
            query_start_loc=offsets,
            block_table_tensor=local_table,
            seq_lens=local_lens,
        )
        graph_buffers = {}

        def stage(owners, lengths, capture_slots=0):
            local = [i for i, owner in enumerate(owners) if owner == rank]
            n = len(owners)
            pages = torch.randperm(3 * width, generator=rng).view(3, width)[:n].int()
            query = torch.randint(-3, 4, (n, heads, dim), generator=rng, dtype=torch.int8)
            weights = torch.randint(-3, 4, (n, heads), generator=rng).half()
            scales = torch.exp2(-torch.randint(0, 4, (n, heads), generator=rng).float()).half()
            if bf16:
                # Keep scores exactly representable in BF16 so the test checks
                # the selected score set independently of native tie ordering.
                query[..., 8:] = 0
                weights[:, 0] = 1
                weights[:, 1:] = 0
                scales.fill_(1)
            if local:
                q[: len(local)].copy_(query[local])
                w[: len(local)].copy_(weights[local])
                scale[: len(local)].copy_(scales[local])
                local_table[: len(local)].copy_(pages[local])
            local_lens.zero_()
            local_lens[: len(local)].copy_(torch.tensor([lengths[i] for i in local], dtype=torch.int32))
            common.num_actual_tokens = len(local)
            restored = [owner * tokens + owners[:i].count(owner) for i, owner in enumerate(owners)]
            batch = SimpleNamespace(
                num_reqs=n,
                num_scheduled_tokens=np.ones(n, dtype=np.int32),
                is_prefilling_np=np.zeros(n, dtype=np.bool_),
                num_computed_tokens_np=np.array(lengths) - 1,
                query_start_loc_np=np.arange(n + 1),
                seq_lens=torch.tensor(lengths, device="npu", dtype=torch.int32),
            )
            plan = pcp_indexer.plan_pcp_indexer_step(batch, minimum, WORLD_SIZE, graph_capacity=capacity)
            if capture_slots:
                plan = pcp_indexer.PCPIndexerPlan((0,), capture_slots, True)
            context = SimpleNamespace(
                indexer_plan=plan,
                global_batch=batch,
                hidden_restore_idx=torch.tensor(restored, device="npu", dtype=torch.int32),
                global_block_tables=(pages.npu(),),
            )
            inputs = pcp_indexer.build_pcp_indexer_metadata(common, context, 0, block, graph_buffers)
            return inputs, local, query, weights, scales, pages, context

        def forward(inputs):
            if bf16:
                if inputs is not None:
                    return pcp_indexer.run_pcp_indexer_bf16(q, w, cache, inputs, topk)
                return DeviceOperator.indexer_select_bf16(
                    q, cache, w, local_lens, topk=topk, query_ends=offsets[1:], block_table=local_table
                )
            assert kscale is not None
            if inputs is None:
                if ordinary_v2:
                    full_scan = pcp_indexer.UnshardedIndexerV2Inputs(
                        offsets, local_lens, local_table, tokens, ordinary_v2 == "match_sharded"
                    )
                    return full_scan.scan(q, w, scale, cache, kscale, topk)
                return DeviceOperator.indexer_select_post_process(
                    q,
                    scale,
                    q.shape,
                    w,
                    (cache, kscale),
                    0,
                    1,
                    SimpleNamespace(block_table=local_table),
                    offsets[1:],
                    local_lens,
                    True,
                    False,
                    True,
                    topk=topk,
                )
            metadata = inputs.metadata
            packed_q, packed_w, packed_s = pcp_indexer.prepare_pcp_indexer_queries(q, w, scale, metadata)
            ids, scores = pcp_indexer.select_pcp_indexer_candidates(
                packed_q, packed_w, packed_s, cache, kscale, metadata, topk
            )
            return pcp_indexer.finish_pcp_indexer_topk(ids, scores, metadata, tokens)

        graphs = {}
        for slots in (*reversed(pcp_indexer.pcp_indexer_graph_slot_sizes(capacity)), 0):
            for _ in range(2):
                inputs, *_ = stage([0, 1, 0], [1, 1, 1], capture_slots=slots)
                forward(inputs)
            torch.npu.synchronize()
            inputs, *_ = stage([0, 1, 0], [1, 1, 1], capture_slots=slots)
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                output = forward(inputs)
            graphs[slots] = graph, output

        # No matches, one match, two on different owners, all selected, an idle
        # helper and a return to ordinary replay in the same model bucket.
        for owners, lengths, selected in scenarios:
            inputs, local, query, weights, scales, pages, context = stage(owners, lengths)
            plan = context.indexer_plan
            assert (plan.requests if plan else ()) == selected
            replay_slots = plan.slots if plan else 0
            expected_slots = 2 if len(selected) <= 2 else capacity
            assert replay_slots == (expected_slots if selected else 0)
            graph, result = graphs[replay_slots]
            graph.replay()
            result_cpu = result.cpu()
            replays = [result_cpu]
            if replay_slots == 2:
                # Refill the full-capacity graph with exactly the same inputs.
                context.indexer_plan = pcp_indexer.PCPIndexerPlan(selected, capacity, True)
                pcp_indexer.build_pcp_indexer_metadata(common, context, 0, block, graph_buffers)
                full_graph, full_result = graphs[capacity]
                full_graph.replay()
                if bf16:
                    replays.append(full_result.cpu())
                else:
                    torch.testing.assert_close(full_result.cpu(), result_cpu)
            for result_cpu in replays:
                for row, req in enumerate(local):
                    length = lengths[req]
                    page_ids = pages[req, : (length + block - 1) // block].long()
                    keys = keys_cpu[page_ids].view(-1, dim)[:length].float()
                    weighted = (scales[req] * weights[req]).float()[:, None]
                    scores = ((query[req].float() @ keys.T).relu() * weighted).sum(0)
                    ids = result_cpu[row, 0].long()
                    ids = ids[ids >= 0]
                    assert ids.numel() == ids.unique().numel() == min(topk, length)
                    assert (ids < length).all()
                    # Kernel layouts can choose different IDs at a tied cutoff.
                    actual_scores = scores[ids].sort(descending=True).values
                    torch.testing.assert_close(actual_scores, scores.topk(ids.numel()).values)
                if inputs is not None:
                    assert (result_cpu[len(local) :] == -1).all()
    finally:
        group.destroy()
        destroy_distributed_environment()
