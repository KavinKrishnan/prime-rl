"""Select contiguous receiver regions from the engine's recorded copy operations."""

from math import prod

import msgspec
import torch

from prime_rl.transports.weights.m2n.layout import leading_destination
from prime_rl.transports.weights.m2n.plan import TransferGeometry
from prime_rl.transports.weights.nixl.graph import RecordedCopy, TensorReplayPlan, plan_tensor_replay


def copy_sources(geometry: TransferGeometry, copies: list[RecordedCopy]) -> list[TensorReplayPlan]:
    tensors = {tensor.name: tensor for tensor in geometry.tensors}
    used = {copy.source_name for copy in copies}
    if used != tensors.keys():
        raise ValueError(
            f"M2N loader coverage mismatch: unused={sorted(tensors.keys() - used)}, unknown={sorted(used - tensors.keys())}"
        )
    return [
        plan_tensor_replay(tensors[copy.source_name].shape, getattr(torch, tensors[copy.source_name].dtype), copy.ops)
        for copy in copies
    ]


def receive_candidates(
    geometry: TransferGeometry, copies: list[RecordedCopy], sources: list[TensorReplayPlan], rank: int
) -> tuple[str, ...]:
    if not 0 <= rank < geometry.inference_world_size:
        raise ValueError("M2N receiver rank is outside the inference mesh")
    by_name: dict[str, list[TensorReplayPlan]] = {}
    for copy, source in zip(copies, sources, strict=True):
        by_name.setdefault(copy.source_name, []).append(source)
    candidates = []
    for tensor in geometry.tensors:
        if prod(tensor.shape) != prod(tensor.source.global_shape):
            continue
        if not tensor.shape or tensor.shape[0] % geometry.inference_world_size:
            continue
        if leading_destination(tensor.source.global_shape, geometry.inference_world_size) is None:
            continue
        size = prod(tensor.shape) // geometry.inference_world_size
        start, end = rank * size, (rank + 1) * size
        if all(
            start <= view.source_offset and view.source_offset + prod(view.source_shape) <= end
            for view in by_name[tensor.name]
        ):
            candidates.append(tensor.name)
    return tuple(candidates)


def agree_receive_shards(geometry: TransferGeometry, candidates: list[tuple[str, ...]]) -> TransferGeometry:
    if len(candidates) != geometry.inference_world_size:
        raise ValueError("M2N needs a receive-layout proposal from every inference rank")
    names = {tensor.name for tensor in geometry.tensors}
    if any(not set(proposal) <= names for proposal in candidates):
        raise ValueError("M2N receive proposal includes unknown tensor names")
    selected = tuple(
        tensor.name for tensor in geometry.tensors if all(tensor.name in proposal for proposal in candidates)
    )
    agreed = msgspec.structs.replace(geometry, receive_shards=selected)
    agreed.plan()
    return agreed


def replay_source(buffer: torch.Tensor, source: TensorReplayPlan, shard_start: int) -> torch.Tensor:
    offset = source.source_offset - shard_start
    size = prod(source.source_shape)
    if offset < 0 or offset + size > buffer.numel():
        raise ValueError("M2N recorded copy reads outside the agreed receive region")
    return buffer.flatten().narrow(0, offset, size).view(source.source_shape)
