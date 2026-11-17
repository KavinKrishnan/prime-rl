"""Explicit trainer geometry shared by both sides of an M2N update."""

from collections.abc import Callable

import msgspec
import torch
from modelexpress_rl.collective import LocalParamSpec
from modelexpress_rl.collective.spi import RefitCtx
from modelexpress_rl.collective.types import MeshSpec, ParamPlan, Placement, ReshardPlan
from torch.distributed.tensor import DTensor

from prime_rl.transports.weights.nixl.trainer_tensor_table import TrainerGroup, TrainerTensor, TrainerTensorTable


class TensorGeometry(msgspec.Struct, frozen=True):
    name: str
    shape: tuple[int, ...]
    dtype: str
    shard_dim: int | None
    group: str


class TransferGeometry(msgspec.Struct, frozen=True):
    trainer_world_size: int
    inference_world_size: int
    tensors: list[TensorGeometry]
    aliases: dict[str, str] = msgspec.field(default_factory=dict)
    receive_buffer_bytes: int = 1024**3

    def encode(self) -> bytes:
        return msgspec.msgpack.encode(self)

    @classmethod
    def decode(cls, data: bytes) -> "TransferGeometry":
        return msgspec.msgpack.decode(data, type=cls)

    def groups(self) -> list[list[str]]:
        groups: dict[str, list[str]] = {}
        for tensor in self.tensors:
            groups.setdefault(tensor.group, []).append(tensor.name)
        return list(groups.values())

    def plan(self) -> ReshardPlan:
        return ReshardPlan(
            bulk=[
                ParamPlan(
                    name=t.name,
                    global_shape=t.shape,
                    dtype=t.dtype,
                    partition_id=0,
                    src_mesh=MeshSpec((self.trainer_world_size,)),
                    src_placements=(Placement.replicate() if t.shard_dim is None else Placement.shard(t.shard_dim),),
                    dst_mesh=MeshSpec((self.inference_world_size,), rank_offset=self.trainer_world_size),
                    dst_placements=(Placement.replicate(),),
                    group_key=t.group,
                )
                for t in self.tensors
            ],
            source_partition_count=1,
        )

    def tensor_table(self) -> TrainerTensorTable:
        groups: dict[str, list[TrainerTensor]] = {}
        for t in self.tensors:
            groups.setdefault(t.group, []).append(TrainerTensor(t.name, t.dtype, t.shape, []))
        return TrainerTensorTable([], 1, [TrainerGroup(name, tensors) for name, tensors in groups.items()])


def local_tensor(value: torch.Tensor, world_size: int, rank: int) -> tuple[torch.Tensor, int | None]:
    """Validate the rank grid before passing local storage to a collective."""
    if not isinstance(value, DTensor):
        return value.detach(), None
    mesh = value.device_mesh.mesh
    if mesh.ndim != 1 or mesh.tolist() != list(range(world_size)) or value.device_mesh.get_local_rank() != rank:
        raise ValueError("M2N requires a one-dimensional trainer mesh in global rank order")
    (placement,) = value.placements
    if placement.is_replicate():
        shard_dim = None
    elif placement.is_shard() and placement.dim == 0:
        shard_dim = 0
        if value.shape[0] % world_size:
            raise ValueError("M2N requires uniformly sized FSDP shards")
    else:
        raise ValueError(f"M2N does not support trainer placement {placement}")
    local = value.to_local().detach()
    expected = list(value.shape)
    if shard_dim is not None:
        expected[shard_dim] //= world_size
    if tuple(local.shape) != tuple(expected):
        raise ValueError(f"Local tensor shape {tuple(local.shape)} does not match declared shape {tuple(expected)}")
    return local, shard_dim


def parameter_aliases(model: torch.nn.Module) -> dict[str, str]:
    canonical: dict[int, str] = {}
    aliases = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        source = canonical.setdefault(id(parameter), name)
        if source != name:
            aliases[name] = source
    return aliases


class TrainerPublisher:
    def __init__(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        trainer_world_size: int,
        inference_world_size: int,
        rank: int,
        keep_in_fp32: Callable[[str], bool],
        aliases: dict[str, str] | None = None,
        receive_buffer_bytes: int = 1024**3,
    ) -> None:
        import re

        aliases = aliases or {}
        tensors = []
        self._specs: dict[str, LocalParamSpec] = {}
        for name, value in sorted(state_dict.items()):
            if name in aliases or not value.is_floating_point():
                continue
            local, shard_dim = local_tensor(value, trainer_world_size, rank)
            dtype = torch.float32 if keep_in_fp32(name) else torch.bfloat16
            match = re.search(r"(?:^|\.)layers\.(\d+)(?=\.|$)", name)
            group = f"layer.{int(match.group(1))}" if match else "non_layer"
            tensors.append(
                TensorGeometry(name, tuple(value.shape), str(dtype).removeprefix("torch."), shard_dim, group)
            )
            staging = torch.empty(local.shape, dtype=dtype, device=local.device)
            self._specs[name] = LocalParamSpec(base=local, pre=self._stage(staging))
        if not tensors:
            raise ValueError("M2N requires at least one floating-point weight")
        self.geometry = TransferGeometry(
            trainer_world_size, inference_world_size, tensors, aliases, receive_buffer_bytes
        )

    @staticmethod
    def _stage(staging: torch.Tensor):
        def stage(source: torch.Tensor) -> RefitCtx:
            staging.copy_(source)
            return RefitCtx(buf=staging)

        return stage

    def capture(self) -> ReshardPlan:
        return self.geometry.plan()

    def parameter_names(self) -> list[str]:
        return [t.name for t in self.geometry.tensors]

    def local_params(self) -> dict[str, LocalParamSpec]:
        return self._specs

    def start_new_round(self, version: str) -> None:
        # Order optimizer writes before M2N's transfer streams consume the source.
        torch.cuda.synchronize()

    def cleanup(self) -> None:
        self._specs.clear()
