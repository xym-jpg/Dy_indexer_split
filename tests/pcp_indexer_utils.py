# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Torch reference for the fixed-size candidate packet and global output routing."""

import torch


def pack_topk_candidates(indices, scores, key_start, shard_len):
    """Produce [slot, K, (global ID, FP32 score bits)] in local ID order."""
    valid = (indices >= 0) & (indices < shard_len[:, None]) & ~torch.isnan(scores) & (scores > -float("inf"))
    ids = torch.where(valid, indices + key_start[:, None], -1).to(torch.int32)
    ids, order = torch.sort(ids, dim=-1, stable=True)
    values = scores.masked_fill(~valid, -float("inf")).gather(1, order).contiguous()
    return torch.stack((ids, values.view(torch.int32)), dim=-1)


def merge_candidates_torch(gathered, topk_indices, output_source, output_tokens, slots, world):
    k = topk_indices.shape[-1]
    gathered = gathered.reshape(world, slots, k, 2).transpose(0, 1).reshape(slots, world * k, 2)
    # Both packers put equal-score candidates in ascending ID order within
    # each shard. Contiguous shards arrive in rank order.
    scores = gathered[:, :, 1].contiguous().view(torch.float32)
    order = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :k]
    merged = gathered[:, :, 0].gather(1, order).unsqueeze(1)
    tokens = output_source.numel()
    padding = merged.new_full((1, 1, k), -1)
    combined = torch.cat((topk_indices[:tokens], merged, padding))
    return combined.index_select(0, output_source[:output_tokens])
