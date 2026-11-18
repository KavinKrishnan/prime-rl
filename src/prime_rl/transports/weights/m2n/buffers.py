"""Stable receive storage reused after each M2N group is installed."""

from dataclasses import dataclass
from math import prod

import torch

from prime_rl.transports.weights.m2n.plan import TransferGeometry


@dataclass(frozen=True)
class ReceiveBufferLayout:
    offsets: dict[str, int]
    group_bytes: tuple[int, ...]
    logical_bytes: int  # Per receiver, summed across groups, excluding alignment padding.
    physical_bytes: int  # Includes source padding transferred for uneven FSDP chunks.

    @property
    def arena_bytes(self) -> int:
        return max(self.group_bytes, default=0)


def receive_buffer_layout(geometry: TransferGeometry) -> ReceiveBufferLayout:
    """Pack each group separately; groups share the same arena starting at byte 0."""
    if geometry.receive_buffer_bytes <= 0:
        raise ValueError("M2N receive_buffer_bytes must be positive")
    offsets = {}
    group_bytes: dict[str, int] = {}
    logical_bytes = 0
    physical_bytes = 0
    for tensor in geometry.tensors:
        if tensor.name in offsets:
            raise ValueError(f"Duplicate M2N tensor name: {tensor.name}")
        if any(size <= 0 for size in tensor.shape):
            raise ValueError(f"M2N receive tensor {tensor.name} must have positive dimensions")
        itemsize = torch.empty((), dtype=getattr(torch, tensor.dtype), device="meta").element_size()
        nbytes = prod(geometry.destination(tensor).local_shape) * itemsize
        # CUDA allocations are aligned; align each view as well, including mixed wire dtypes.
        offset = (group_bytes.get(tensor.group, 0) + 255) // 256 * 256
        end = offset + nbytes
        if end > geometry.receive_buffer_bytes:
            raise ValueError(
                f"M2N group {tensor.group!r} needs at least {end} receive bytes, "
                f"exceeding receive_buffer_bytes={geometry.receive_buffer_bytes}. "
                "Increase the budget or use a supported smaller transfer group."
            )
        offsets[tensor.name] = offset
        group_bytes[tensor.group] = end
        physical_bytes += nbytes
        logical_bytes += prod(geometry.receive_shape(tensor)) * itemsize
    return ReceiveBufferLayout(offsets, tuple(group_bytes.values()), logical_bytes, physical_bytes)


def receive_buffer_views(
    geometry: TransferGeometry, layout: ReceiveBufferLayout, arena: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Return physical buffers; replay views select the useful logical contents."""
    if arena.dtype != torch.uint8 or arena.ndim != 1 or not arena.is_contiguous():
        raise ValueError("M2N receive arena must be a contiguous one-dimensional byte tensor")
    if arena.numel() < layout.arena_bytes:
        raise ValueError("M2N receive arena is smaller than its planned layout")
    buffers = {}
    for tensor in geometry.tensors:
        dtype = getattr(torch, tensor.dtype)
        itemsize = torch.empty((), dtype=dtype, device="meta").element_size()
        buffers[tensor.name] = (
            arena.narrow(0, layout.offsets[tensor.name], prod(geometry.destination(tensor).local_shape) * itemsize)
            .view(dtype)
            .view(geometry.destination(tensor).local_shape)
        )
    return buffers
