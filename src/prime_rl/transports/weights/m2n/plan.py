"""Explicit trainer geometry shared by both sides of an M2N update."""

from collections.abc import Callable

import msgspec
import torch
from modelexpress_rl.collective import LocalParamSpec
from modelexpress_rl.collective.spi import RefitCtx
from modelexpress_rl.collective.types import MeshSpec, ParamPlan, Placement, ReshardPlan
from torch.distributed.tensor import DTensor

from prime_rl.transports.weights.m2n.layout import TensorLayout, leading_destination, leading_shard_shape, source_layout
from prime_rl.transports.weights.m2n.profile import UpdateProfile, stage
from prime_rl.transports.weights.nixl.trainer_tensor_table import TrainerGroup, TrainerTensor, TrainerTensorTable


class TensorGeometry(msgspec.Struct, frozen=True):
    name: str
    shape: tuple[int, ...]
    dtype: str
    source: TensorLayout
    group: str


class TransferGeometry(msgspec.Struct, frozen=True):
    trainer_world_size: int
    inference_world_size: int
    tensors: list[TensorGeometry]
    aliases: dict[str, str] = msgspec.field(default_factory=dict)
    receive_buffer_bytes: int = 1024**3
    receive_shards: dict[str, int] = msgspec.field(default_factory=dict)
    inference_replica_count: int = 1

    def __post_init__(self) -> None:
        if self.trainer_world_size < 1 or self.inference_world_size < 1:
            raise ValueError("M2N trainer and inference worker counts must be positive")
        if self.inference_replica_count < 1 or self.inference_world_size % self.inference_replica_count:
            raise ValueError("M2N inference workers must divide evenly across replicas")

    @property
    def replica_world_size(self) -> int:
        return self.inference_world_size // self.inference_replica_count

    def replica_rank(self, rank: int) -> int:
        """Map the collective membership rank to the rank used by the engine's loader."""
        if not 0 <= rank < self.inference_world_size:
            raise ValueError("M2N receiver rank is outside the inference mesh")
        return rank % self.replica_world_size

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
        if not set(self.receive_shards) <= {tensor.name for tensor in self.tensors}:
            raise ValueError("M2N receive shards must name known tensors")
        return ReshardPlan(
            bulk=[
                ParamPlan(
                    name=t.name,
                    global_shape=t.source.global_shape,
                    dtype=t.dtype,
                    partition_id=0,
                    src_mesh=MeshSpec(t.source.mesh_shape),
                    src_placements=tuple(
                        Placement.replicate() if dim is None else Placement.shard(dim) for dim in t.source.shard_dims
                    ),
                    dst_mesh=MeshSpec(self.destination(t).mesh_shape, rank_offset=self.trainer_world_size),
                    dst_placements=tuple(
                        Placement.replicate() if dim is None else Placement.shard(dim)
                        for dim in self.destination(t).shard_dims
                    ),
                    group_key=t.group,
                )
                for t in self.tensors
            ],
            source_partition_count=1,
        )

    def destination(self, tensor: TensorGeometry) -> TensorLayout:
        if tensor.name not in self.receive_shards:
            return self._replicate_destination(
                TensorLayout(tensor.source.global_shape, (self.replica_world_size,), (None,))
            )
        if torch.Size(tensor.shape).numel() != torch.Size(tensor.source.global_shape).numel():
            raise ValueError("M2N padded source tensors require a replicated receive region")
        axis = self.receive_shards[tensor.name]
        if type(axis) is not int or not 0 <= axis < len(tensor.shape):
            raise ValueError(f"Invalid M2N receiver shard axis for {tensor.name}: {axis}")
        if axis:
            if tensor.source.global_shape != tensor.shape or tensor.shape[axis] % self.replica_world_size:
                raise ValueError(f"M2N cannot represent a non-leading receiver shard for {tensor.name}")
            return self._replicate_destination(TensorLayout(tensor.shape, (self.replica_world_size,), (axis,)))
        layout = leading_destination(tensor.source.global_shape, self.replica_world_size)
        if not tensor.shape or tensor.shape[0] % self.replica_world_size or layout is None:
            raise ValueError(f"M2N cannot represent a contiguous leading receiver shard for {tensor.name}")
        return self._replicate_destination(layout)

    def _replicate_destination(self, layout: TensorLayout) -> TensorLayout:
        if self.inference_replica_count == 1:
            return layout
        if len(layout.mesh_shape) != 1:
            raise ValueError("M2N replica destinations support only one shard axis within each replica")
        return TensorLayout(
            layout.global_shape,
            (self.inference_replica_count, *layout.mesh_shape),
            (None, *layout.shard_dims),
        )

    def receive_shape(self, tensor: TensorGeometry) -> tuple[int, ...]:
        if tensor.name not in self.receive_shards:
            return tensor.shape
        self.destination(tensor)
        shape = list(tensor.shape)
        shape[self.receive_shards[tensor.name]] //= self.replica_world_size
        return tuple(shape)

    def tensor_table(self) -> TrainerTensorTable:
        groups: dict[str, list[TrainerTensor]] = {}
        for t in self.tensors:
            groups.setdefault(t.group, []).append(TrainerTensor(t.name, t.dtype, t.shape, []))
        return TrainerTensorTable([], 1, [TrainerGroup(name, tensors) for name, tensors in groups.items()])


def local_tensor(value: torch.Tensor, world_size: int, rank: int) -> tuple[torch.Tensor, TensorLayout]:
    """Validate the rank grid before passing local storage to a collective."""
    if not isinstance(value, DTensor):
        local = value.detach()
        layout = TensorLayout(tuple(value.shape), (world_size,), (None,))
    else:
        mesh = value.device_mesh.mesh
        coordinate = value.device_mesh.get_coordinate()
        if mesh.flatten().tolist() != list(range(world_size)) or coordinate is None or mesh[tuple(coordinate)] != rank:
            raise ValueError("M2N requires a trainer mesh in global rank order containing every trainer")
        layout = source_layout(tuple(value.shape), tuple(mesh.shape), value.placements)
        local = value.to_local().detach()
    if torch.Size(layout.global_shape).numel() != value.numel():
        expected = leading_shard_shape(tuple(value.shape), world_size, rank)
        if tuple(local.shape) != expected:
            raise ValueError(f"M2N uneven local source shape {tuple(local.shape)} differs from {expected}")
        return local, layout
    if local.numel() != torch.Size(layout.local_shape).numel():
        raise ValueError(f"Local tensor shape {tuple(local.shape)} does not match transfer shape {layout.local_shape}")
    # The pre hook packs logical element order into the typed physical staging view.
    return local, layout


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
        inference_replica_count: int = 1,
    ) -> None:
        import re

        aliases = aliases or {}
        tensors = []
        self.profile: UpdateProfile | None = None
        group_ids: dict[str, int] = {}
        self._specs: dict[str, LocalParamSpec] = {}
        for name, value in sorted(state_dict.items()):
            if name in aliases or not value.is_floating_point():
                continue
            local, source = local_tensor(value, trainer_world_size, rank)
            if rank == 0 and not local.is_contiguous():
                from prime_rl.utils.logger import get_logger

                get_logger().info(f"Packing M2N source {name}: shape={tuple(local.shape)}, stride={local.stride()}")
            dtype = torch.float32 if keep_in_fp32(name) else torch.bfloat16
            match = re.search(r"(?:^|\.)layers\.(\d+)(?=\.|$)", name)
            group = f"layer.{int(match.group(1))}" if match else "non_layer"
            group_id = group_ids.setdefault(group, len(group_ids))
            tensors.append(TensorGeometry(name, tuple(value.shape), str(dtype).removeprefix("torch."), source, group))
            staging = torch.empty(source.local_shape, dtype=dtype, device=local.device)
            if local.numel() != staging.numel():
                staging.zero_()
            target = staging.flatten().narrow(0, 0, local.numel()).view_as(local)
            self._specs[name] = LocalParamSpec(base=local, pre=self._stage(staging, target, group_id))
        if not tensors:
            raise ValueError("M2N requires at least one floating-point weight")
        self.geometry = TransferGeometry(
            trainer_world_size,
            inference_world_size,
            tensors,
            aliases,
            receive_buffer_bytes,
            inference_replica_count=inference_replica_count,
        )

    def _stage(self, staging: torch.Tensor, target: torch.Tensor, group_id: int):
        nbytes = target.numel() * target.element_size()

        def prepare(source: torch.Tensor) -> RefitCtx:
            profile = self.profile
            if profile is None:
                target.copy_(source)
            else:
                started = profile.clock()
                target.copy_(source)
                profile.aggregate("source_stage_cpu", group_id, started, profile.clock(), nbytes=nbytes)
            return RefitCtx(buf=staging)

        return prepare

    def capture(self) -> ReshardPlan:
        return self.geometry.plan()

    def refresh_source_tensors(self, state_dict: dict[str, torch.Tensor], rank: int) -> None:
        names = {
            name
            for name, value in state_dict.items()
            if value.is_floating_point() and name not in self.geometry.aliases
        }
        if names != set(self._specs):
            raise ValueError("M2N source tensor inventory changed after initialization")
        current = {}
        for tensor in self.geometry.tensors:
            value = state_dict[tensor.name]
            local, layout = local_tensor(value, self.geometry.trainer_world_size, rank)
            previous = self._specs[tensor.name].base
            if (
                tuple(value.shape) != tensor.shape
                or layout != tensor.source
                or local.shape != previous.shape
                or local.dtype != previous.dtype
                or local.device != previous.device
            ):
                raise ValueError(f"M2N source geometry changed for {tensor.name}")
            current[tensor.name] = local
        # Keep the spec objects and their registered staging buffers stable.
        for name, local in current.items():
            self._specs[name].base = local

    def parameter_names(self) -> list[str]:
        return [t.name for t in self.geometry.tensors]

    def local_params(self) -> dict[str, LocalParamSpec]:
        return self._specs

    def start_new_round(self, version: str) -> None:
        # Order optimizer writes before M2N's transfer streams consume the source.
        with stage(self.profile, "publisher_start_sync"):
            torch.cuda.synchronize()

    def cleanup(self) -> None:
        self._specs.clear()
