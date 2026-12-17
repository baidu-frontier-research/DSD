# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Response-token selection for direction-stratified distillation."""

import torch


def _top_40_percent(score: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
    # Stable sorting gives earlier positions priority when scores tie.
    ranked = score.masked_fill(~candidates, float("-inf"))
    order = ranked.argsort(dim=-1, descending=True, stable=True)
    rank = torch.empty_like(order)
    positions = torch.arange(score.shape[-1], device=score.device).expand_as(order)
    rank.scatter_(-1, order, positions)
    # ceil(2N / 5), using integer arithmetic for the fixed 40% retention rate.
    keep_count = (2 * candidates.sum(-1, keepdim=True) + 4) // 5
    return candidates & (rank < keep_count)


def build_dsd_mask(
    student_logp: torch.Tensor,
    teacher_logp: torch.Tensor,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    """Keep the largest log-probability gaps within each direction of each response."""
    if response_mask.ndim != 2 or not (student_logp.shape == teacher_logp.shape == response_mask.shape):
        raise ValueError("student_logp, teacher_logp and response_mask must share shape [B, R]")

    valid = response_mask.bool()
    student_logp = student_logp.detach().to(valid.device)
    teacher_logp = teacher_logp.detach().to(valid.device)
    invalid = ~torch.isfinite(student_logp) | torch.isnan(teacher_logp) | torch.isposinf(teacher_logp)
    if (valid & invalid).any():
        raise ValueError("DSD requires finite student log-probs and teacher log-probs without NaN or +inf")

    gap = (teacher_logp - student_logp).abs().masked_fill(~valid, 0)
    positive = valid & (teacher_logp > student_logp)
    negative = valid & (student_logp > teacher_logp)
    return (_top_40_percent(gap, positive) | _top_40_percent(gap, negative)).to(response_mask.dtype)


def pack_response_aligned_ids(
    response_ids: torch.Tensor,
    indices: torch.Tensor,
    seqlen: int,
    response_length: int,
) -> torch.Tensor:
    """Pack response-aligned token IDs directly to remove-padding order."""
    if response_ids.ndim != 3 or response_ids.shape[1] != response_length:
        raise ValueError("response-aligned IDs must have shape [B, response_length, K]")
    flat_indices = indices.reshape(-1)
    packed = torch.zeros(
        (flat_indices.numel(), response_ids.shape[-1]),
        dtype=response_ids.dtype,
        device=response_ids.device,
    )
    positions = flat_indices.remainder(seqlen)
    response_start = seqlen - response_length - 1
    response_positions = (positions >= response_start) & (positions < seqlen - 1)
    if response_positions.any():
        rows = torch.div(flat_indices, seqlen, rounding_mode="floor")
        response_offsets = positions[response_positions] - response_start
        packed[response_positions] = response_ids[rows[response_positions], response_offsets]
    return packed
