"""Communicator rank order for supported contiguous DTensor shards."""

from dataclasses import dataclass
from math import prod

from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.placement_types import _StridedShard


@dataclass(frozen=True)
class SourceLayout:
    global_shape: tuple[int, ...]
    mesh_shape: tuple[int, ...]
    shard_dims: tuple[int | None, ...]
    trainer_ranks: tuple[int, ...]

    @property
    def local_shape(self) -> tuple[int, ...]:
        shape = list(self.global_shape)
        for size, dim in zip(self.mesh_shape, self.shard_dims, strict=True):
            if dim is not None:
                shape[dim] //= size
        return tuple(shape)


def source_layout(shape: tuple[int, ...], mesh_shape: tuple[int, ...], placements: tuple) -> SourceLayout:
    """Order communicator participants by their logical leading-axis shard.

    EP-first/FSDP-second shards are contiguous, but their ownership order differs
    from the process rank order. Only the collective participant order changes.
    """
    if not shape or any(size <= 0 for size in shape):
        raise ValueError("M2N source dimensions must be positive")
    if not 1 <= len(mesh_shape) <= 2 or any(size <= 0 for size in mesh_shape):
        raise ValueError("M2N requires a positive one- or two-dimensional source mesh")
    if len(placements) != len(mesh_shape):
        raise ValueError("M2N needs one placement per source mesh dimension")
    if len(shape) > 3:
        raise ValueError("M2N source tensors support at most three dimensions")
    world_size = prod(mesh_shape)
    if len(mesh_shape) == 2 and isinstance(placements[0], _StridedShard):
        fsdp, ep = mesh_shape
        outer, inner = placements
        if outer.dim != 0 or type(inner) is not Shard or inner.dim != 0 or outer.split_factor != ep:
            raise ValueError("M2N only supports leading-axis EP-first/FSDP-second strided sharding")
        if shape[0] % (fsdp * ep):
            raise ValueError("M2N requires uniformly sized EP/FSDP shards")
        order = tuple(f * ep + e for e in range(ep) for f in range(fsdp))
        return SourceLayout(shape, (world_size,), (0,), order)
    active = [p for size, p in zip(mesh_shape, placements, strict=True) if size > 1]
    if all(type(p) is Replicate for p in placements):
        return SourceLayout(shape, (world_size,), (None,), tuple(range(world_size)))
    if any(type(p) not in (Replicate, Shard) for p in placements):
        raise ValueError(f"M2N does not support source placements {placements}")
    if len(active) != 1 or type(active[0]) is not Shard or active[0].dim != 0 or shape[0] % world_size:
        raise ValueError("M2N requires one evenly divided leading-axis shard without replication")
    return SourceLayout(shape, (world_size,), (0,), tuple(range(world_size)))
