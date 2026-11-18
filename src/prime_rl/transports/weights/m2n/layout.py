"""Physical transfer layouts for supported DTensor ownership."""

from dataclasses import dataclass
from math import prod

from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.placement_types import _StridedShard


@dataclass(frozen=True)
class TensorLayout:
    global_shape: tuple[int, ...]
    mesh_shape: tuple[int, ...]
    shard_dims: tuple[int | None, ...]

    @property
    def local_shape(self) -> tuple[int, ...]:
        shape = list(self.global_shape)
        for size, dim in zip(self.mesh_shape, self.shard_dims, strict=True):
            if dim is not None:
                shape[dim] //= size
        return tuple(shape)


def leading_destination(shape: tuple[int, ...], world_size: int) -> TensorLayout | None:
    """Split the flattened leading region into equal contiguous receiver chunks."""
    if world_size <= 0 or any(size <= 0 for size in shape):
        raise ValueError("M2N destination mesh and tensor dimensions must be positive")
    if not shape or world_size <= 1:
        return None
    if shape[0] % world_size == 0:
        return TensorLayout(shape, (world_size,), (0,))
    if len(shape) >= 2 and world_size % shape[0] == 0 and shape[1] % (world_size // shape[0]) == 0:
        return TensorLayout(shape, (shape[0], world_size // shape[0]), (0, 1))
    return None


def leading_shard_shape(shape: tuple[int, ...], world_size: int, rank: int) -> tuple[int, ...]:
    """Torch's leading chunk shape, including a partial or empty final chunk."""
    if not shape or world_size <= 0 or not 0 <= rank < world_size:
        raise ValueError("M2N leading shard needs a tensor dimension and a valid source rank")
    chunk = (shape[0] + world_size - 1) // world_size
    return (max(0, min(chunk, shape[0] - rank * chunk)), *shape[1:])


def source_layout(shape: tuple[int, ...], mesh_shape: tuple[int, ...], placements: tuple) -> TensorLayout:
    """Represent source ownership using divisible ordinary shard axes.

    EP/FSDP views flatten the unsharded tail to fit the three-dimensional limit.
    Uneven one-axis leading chunks instead pad the physical extent; their typed
    staging buffers supply zero padding without changing logical weight shapes.
    """
    if any(size <= 0 for size in shape):
        raise ValueError("M2N source dimensions must be positive")
    if not 1 <= len(mesh_shape) <= 2 or any(size <= 0 for size in mesh_shape):
        raise ValueError("M2N requires a positive one- or two-dimensional source mesh")
    if len(placements) != len(mesh_shape):
        raise ValueError("M2N needs one placement per source mesh dimension")
    if len(mesh_shape) == 2 and isinstance(placements[0], _StridedShard):
        fsdp, ep = mesh_shape
        outer, inner = placements
        if outer.dim != 0 or type(inner) is not Shard or inner.dim != 0 or outer.split_factor != ep:
            raise ValueError("M2N only supports leading-axis EP-first/FSDP-second strided sharding")
        if shape[0] % (fsdp * ep):
            raise ValueError("M2N requires uniformly sized EP/FSDP shards")
        return TensorLayout((ep, shape[0] // ep, prod(shape[1:])), mesh_shape, (1, 0))
    if len(shape) > 3:
        raise ValueError("M2N ordinary source tensors support at most three dimensions")
    if len(mesh_shape) == 1 and type(placements[0]) is Shard and placements[0].dim == 0 and shape:
        size = mesh_shape[0]
        padded = ((shape[0] + size - 1) // size * size, *shape[1:])
        return TensorLayout(padded, mesh_shape, (0,))
    shard_dims = []
    for size, placement in zip(mesh_shape, placements, strict=True):
        if type(placement) is Replicate:
            shard_dims.append(None)
        elif type(placement) is Shard:
            dim = placement.dim
            if dim < 0 or dim >= len(shape) or dim in shard_dims or shape[dim] % size:
                raise ValueError("M2N requires distinct, evenly divided source shard dimensions")
            shard_dims.append(dim)
        else:
            raise ValueError(f"M2N does not support source placement {placement}")
    return TensorLayout(shape, mesh_shape, tuple(shard_dims))
