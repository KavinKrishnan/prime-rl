"""Select receiver shards proved by the engine's recorded copy operations."""

from math import prod

import msgspec
import torch

from prime_rl.transports.weights.m2n.layout import leading_destination
from prime_rl.transports.weights.m2n.plan import TransferGeometry
from prime_rl.transports.weights.nixl.graph import (
    OperationChain,
    RecordedCopy,
    TensorReplayPlan,
    apply_chain,
    is_view_of,
    plan_tensor_replay,
)


def shard_replay(
    shape: tuple[int, ...], dtype: torch.dtype, ops: OperationChain, axis: int, rank: int, world_size: int
) -> TensorReplayPlan | None:
    """Rebase a captured rectangular shard prefix onto a compact local buffer.

    Only same-dtype views may precede the exact shard. Materialization ends
    the search; all processing after the shard remains in the replay chain.
    """
    if not 0 <= rank < world_size or not 0 <= axis < len(shape) or shape[axis] % world_size:
        return None
    root = torch.empty(shape, dtype=dtype, device="meta")
    length = shape[axis] // world_size
    required = root.narrow(axis, rank * length, length)
    for prefix in range(1, len(ops) + 1):
        if prefix < len(ops) and ops[prefix].name == "tuple_getitem":
            continue
        candidate = apply_chain(root, ops[:prefix])
        if candidate.dtype != dtype or not is_view_of(candidate, root):
            break
        if (
            candidate.shape == required.shape
            and candidate.stride() == required.stride()
            and candidate.storage_offset() == required.storage_offset()
        ):
            return plan_tensor_replay(tuple(required.shape), dtype, ops[prefix:])
    return None


def copy_sources(
    geometry: TransferGeometry, copies: list[RecordedCopy], *, rank: int | None = None
) -> list[TensorReplayPlan]:
    tensors = {tensor.name: tensor for tensor in geometry.tensors}
    used = {copy.source_name for copy in copies}
    if used != tensors.keys():
        raise ValueError(
            f"M2N loader coverage mismatch: unused={sorted(tensors.keys() - used)}, unknown={sorted(used - tensors.keys())}"
        )
    plans = []
    for copy in copies:
        tensor = tensors[copy.source_name]
        dtype = getattr(torch, tensor.dtype)
        axis = geometry.receive_shards.get(copy.source_name, 0)
        if axis:
            if rank is None:
                raise ValueError("M2N non-leading source replay requires the receiver rank")
            plan = shard_replay(tensor.shape, dtype, copy.ops, axis, rank, geometry.inference_world_size)
            if plan is None:
                raise ValueError(f"Recorded loader read does not match the agreed receiver shard for {tensor.name}")
        else:
            plan = plan_tensor_replay(tensor.shape, dtype, copy.ops)
        plans.append(plan)
    return plans


def receive_candidates(
    geometry: TransferGeometry, copies: list[RecordedCopy], sources: list[TensorReplayPlan], rank: int
) -> dict[str, int]:
    if not 0 <= rank < geometry.inference_world_size:
        raise ValueError("M2N receiver rank is outside the inference mesh")
    by_name: dict[str, list[TensorReplayPlan]] = {}
    for copy, source in zip(copies, sources, strict=True):
        by_name.setdefault(copy.source_name, []).append(source)
    copies_by_name: dict[str, list[RecordedCopy]] = {}
    for copy in copies:
        copies_by_name.setdefault(copy.source_name, []).append(copy)
    candidates = {}
    for tensor in geometry.tensors:
        if prod(tensor.shape) != prod(tensor.source.global_shape):
            continue
        if (
            tensor.shape
            and tensor.shape[0] % geometry.inference_world_size == 0
            and leading_destination(tensor.source.global_shape, geometry.inference_world_size) is not None
        ):
            size = prod(tensor.shape) // geometry.inference_world_size
            start, end = rank * size, (rank + 1) * size
            if all(
                start <= view.source_offset and view.source_offset + prod(view.source_shape) <= end
                for view in by_name[tensor.name]
            ):
                candidates[tensor.name] = 0
                continue
        if tensor.source.global_shape != tensor.shape or geometry.inference_world_size <= 1:
            continue
        for axis in range(1, len(tensor.shape)):
            if all(
                shard_replay(
                    tensor.shape, getattr(torch, tensor.dtype), copy.ops, axis, rank, geometry.inference_world_size
                )
                is not None
                for copy in copies_by_name[tensor.name]
            ):
                candidates[tensor.name] = axis
                break
    return candidates


def agree_receive_shards(geometry: TransferGeometry, candidates: list[dict[str, int]]) -> TransferGeometry:
    if len(candidates) != geometry.inference_world_size:
        raise ValueError("M2N needs a receive-layout proposal from every inference rank")
    names = {tensor.name for tensor in geometry.tensors}
    if any(not set(proposal) <= names for proposal in candidates):
        raise ValueError("M2N receive proposal includes unknown tensor names")
    selected = {
        tensor.name: candidates[0][tensor.name]
        for tensor in geometry.tensors
        if tensor.name in candidates[0]
        and all(proposal.get(tensor.name) == candidates[0][tensor.name] for proposal in candidates)
    }
    agreed = msgspec.structs.replace(geometry, receive_shards=selected)
    agreed.plan()
    return agreed


def replay_source(buffer: torch.Tensor, source: TensorReplayPlan, shard_start: int) -> torch.Tensor:
    offset = source.source_offset - shard_start
    size = prod(source.source_shape)
    if offset < 0 or offset + size > buffer.numel():
        raise ValueError("M2N recorded copy reads outside the agreed receive region")
    return buffer.flatten().narrow(0, offset, size).view(source.source_shape)
