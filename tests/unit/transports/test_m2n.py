import re

import pytest
import torch
from pydantic import TypeAdapter, ValidationError

from prime_rl.configs.shared import WeightBroadcastConfig
from prime_rl.transports.weights.m2n.buffers import receive_buffer_layout, receive_buffer_views
from prime_rl.transports.weights.m2n.layout import TensorLayout
from prime_rl.transports.weights.m2n.plan import TensorGeometry, TrainerPublisher, TransferGeometry
from prime_rl.transports.weights.m2n.profile import UpdateProfile
from prime_rl.transports.weights.m2n.receiver import (
    agree_receive_shards,
    copy_sources,
    receive_candidates,
    replay_source,
)
from prime_rl.transports.weights.nixl.graph import RecordedCopy, TensorOperation, apply_chain


def test_operation_reference_is_complete_and_cannot_be_replaced(tmp_path):
    from prime_rl.transports.weights.m2n.operation import OperationReference, wait_operation

    reference = OperationReference("session", "3", "group", 2, "geometry", "operation")
    expected = OperationReference("session", "3", "group", 2, "geometry", "")
    path = tmp_path / "operation.json"
    reference.publish(path)
    assert wait_operation(path, expected, 0) == "operation"
    with pytest.raises(FileExistsError):
        OperationReference("session", "3", "group", 2, "geometry", "other").publish(path)
    assert wait_operation(path, expected, 0) == "operation"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    "field,value",
    [
        ("session_id", "old"),
        ("version", "2"),
        ("group_id", "old"),
        ("epoch", 1),
        ("geometry_digest", "old"),
        ("operation_id", " "),
    ],
)
def test_operation_reference_rejects_wrong_identity(tmp_path, field, value):
    import msgspec

    from prime_rl.transports.weights.m2n.operation import OperationReference, wait_operation

    reference = OperationReference("session", "3", "group", 2, "geometry", "operation")
    expected = msgspec.structs.replace(reference, operation_id="")
    path = tmp_path / "operation.json"
    msgspec.structs.replace(reference, **{field: value}).publish(path)
    with pytest.raises(ValueError, match="does not match"):
        wait_operation(path, expected, 0)


def test_operation_reference_missing_or_malformed_fails(tmp_path):
    import msgspec

    from prime_rl.transports.weights.m2n.operation import OperationReference, wait_operation

    expected = OperationReference("session", "3", "group", 2, "geometry", "")
    path = tmp_path / "operation.json"
    with pytest.raises(TimeoutError, match="No M2N operation"):
        wait_operation(path, expected, 0)
    path.write_bytes(b'{"session_id":')
    with pytest.raises(msgspec.DecodeError):
        wait_operation(path, expected, 0)


def test_m2n_requires_explicit_run_identity():
    adapter = TypeAdapter(WeightBroadcastConfig)
    with pytest.raises(ValidationError):
        adapter.validate_python({"type": "nccl_m2n"})
    config = adapter.validate_python({"type": "nccl_m2n", "session_id": "run-17", "inference_world_size": 2})
    assert config.type == "nccl_m2n"
    assert config.inference_world_size == 2
    assert config.inference_replica_count == 1
    assert config.receive_buffer_bytes == 1024**3
    with pytest.raises(ValidationError):
        adapter.validate_python({"type": "nccl_m2n", "session_id": "run-17", "receive_buffer_bytes": 0})
    for count in (0, 3):
        with pytest.raises(ValidationError):
            adapter.validate_python(
                {
                    "type": "nccl_m2n",
                    "session_id": "run-17",
                    "inference_world_size": 4,
                    "inference_replica_count": count,
                }
            )


def test_geometry_and_staging_preserve_precision_and_source_values():
    state = {
        "layers.0.weight": torch.arange(16, dtype=torch.float32).reshape(4, 4),
        "layers.1.weight": torch.arange(8, dtype=torch.float32).reshape(4, 2),
        "norm.weight": torch.tensor([1.000001, 1.000002]),
        "counter": torch.tensor(9),
    }
    publisher = TrainerPublisher(
        {name: value.clone() for name, value in state.items()},
        trainer_world_size=2,
        inference_world_size=3,
        rank=0,
        keep_in_fp32=lambda name: name == "norm.weight",
    )
    geometry = TransferGeometry.decode(publisher.geometry.encode())
    assert geometry == publisher.geometry
    plan = geometry.plan()
    assert set(plan.parameter_names()) == set(state) - {"counter"}
    assert plan.bulk[0].src_mesh.ranks() == [0, 1]
    assert plan.bulk[0].dst_mesh.ranks() == [2, 3, 4]
    assert geometry.groups() == [["layers.0.weight"], ["layers.1.weight"], ["norm.weight"]]
    specs = publisher.local_params()
    staging_addresses = {name: spec.enter().buf.data_ptr() for name, spec in specs.items()}
    publisher.profile = UpdateProfile(session_id="test", worker_id="trainer:0", role="trainer", rank=0, version="0")
    for version in range(3):
        state["layers.0.weight"].add_(version)
        publisher.refresh_source_tensors({name: value.clone() for name, value in state.items()}, rank=0)
        for name, spec in specs.items():
            value = spec.enter().buf
            dtype = torch.float32 if name == "norm.weight" else torch.bfloat16
            assert value.data_ptr() == staging_addresses[name]
            assert publisher.local_params()[name] is spec
            assert value.dtype == dtype
            torch.testing.assert_close(value, state[name].to(dtype), rtol=0, atol=0)
            assert value.data_ptr() != state[name].data_ptr()
    assert geometry.tensor_table().groups[0].tensors[0].shape == (4, 4)
    aggregates = publisher.profile.record("completed")["aggregated_host_spans"]
    assert {item["group_id"] for item in aggregates} == {0, 1, 2}
    assert all(item["count"] == 3 for item in aggregates)
    assert sum(item["copied_output_bytes"] for item in aggregates) == 3 * (16 * 2 + 8 * 2 + 2 * 4)


def test_empty_weight_set_is_rejected():
    with pytest.raises(ValueError, match="at least one"):
        TrainerPublisher({}, trainer_world_size=1, inference_world_size=1, rank=0, keep_in_fp32=lambda _: False)


def test_rl_config_propagates_m2n_to_trainer_orchestrator_and_inference():
    from prime_rl.configs.rl import RLConfig

    config = RLConfig.model_validate(
        {
            "trainer": {},
            "orchestrator": {},
            "inference": {"vllm": {"tensor_parallel_size": 2}},
            "deployment": {"type": "single_node", "gpus_per_node": 4, "num_train_gpus": 2, "num_infer_gpus": 2},
            "weight_broadcast": {"type": "nccl_m2n", "session_id": "run-17"},
        }
    )
    assert config.trainer.weight_broadcast.type == "nccl_m2n"
    assert config.trainer.weight_broadcast.inference_world_size == 2
    assert config.orchestrator.weight_broadcast == config.trainer.weight_broadcast
    assert config.inference.weight_broadcast.type == "nccl_m2n"
    assert config.inference.vllm.data_parallel_size == 1


def test_tied_parameters_have_one_canonical_transfer():
    from prime_rl.transports.weights.m2n.plan import parameter_aliases

    model = torch.nn.Module()
    model.embed = torch.nn.Embedding(8, 4)
    model.head = torch.nn.Linear(4, 8, bias=False)
    model.head.weight = model.embed.weight
    aliases = parameter_aliases(model)
    assert aliases == {"head.weight": "embed.weight"}
    publisher = TrainerPublisher(
        model.state_dict(),
        trainer_world_size=1,
        inference_world_size=1,
        rank=0,
        keep_in_fp32=lambda _: False,
        aliases=aliases,
    )
    assert publisher.parameter_names() == ["embed.weight"]
    assert TransferGeometry.decode(publisher.geometry.encode()).aliases == aliases


def test_bounded_receive_views_reuse_storage_only_between_groups():
    geometry = TransferGeometry(
        2,
        3,
        [
            TensorGeometry(f"layers.{group}.{name}", shape, dtype, TensorLayout(shape, (2,), (None,)), f"layer.{group}")
            for group in range(3)
            for name, shape, dtype in (("weight", (16, 16), "bfloat16"), ("bias", (3,), "float32"))
        ],
        receive_buffer_bytes=524,
    )
    layout = receive_buffer_layout(geometry)
    assert layout.logical_bytes == 3 * 524 > geometry.receive_buffer_bytes
    assert layout.group_bytes == (524, 524, 524)
    assert layout.arena_bytes == 524
    arena = torch.empty(layout.arena_bytes, dtype=torch.uint8)
    buffers = receive_buffer_views(geometry, layout, arena)
    assert buffers["layers.0.weight"].data_ptr() == buffers["layers.2.weight"].data_ptr()
    assert buffers["layers.0.bias"].data_ptr() - arena.data_ptr() == 512
    for version in range(3):
        for group in geometry.groups():
            expected = {}
            for name in group:
                buffer = buffers[name]
                expected[name] = torch.full_like(buffer, 1.000001 if buffer.dtype == torch.float32 else version + 1)
                buffer.copy_(expected[name])
            for name in group:
                torch.testing.assert_close(buffers[name], expected[name], rtol=0, atol=0)
    too_small = TransferGeometry(2, 3, geometry.tensors, receive_buffer_bytes=523)
    with pytest.raises(ValueError, match="exceeding receive_buffer_bytes=523"):
        receive_buffer_layout(too_small)


def test_receive_alignment_and_duplicate_names():
    tensors = [
        TensorGeometry("a", (1,), "bfloat16", TensorLayout((1,), (1,), (None,)), "g"),
        TensorGeometry("b", (), "float32", TensorLayout((), (1,), (None,)), "g"),
    ]
    layout = receive_buffer_layout(TransferGeometry(1, 1, tensors, receive_buffer_bytes=260))
    assert layout.offsets == {"a": 0, "b": 256}
    assert layout.arena_bytes == 260
    with pytest.raises(ValueError, match="Duplicate M2N tensor name"):
        receive_buffer_layout(TransferGeometry(1, 1, [tensors[0], tensors[0]]))


def test_factored_metadata_keeps_engine_shape_and_transfer_view_separate():
    source = TensorLayout((2, 8, 512), (2, 2), (1, 0))
    tensor = TensorGeometry("layers.0.expert", (16, 16, 32), "bfloat16", source, "layer.0")
    geometry = TransferGeometry.decode(TransferGeometry(4, 4, [tensor]).encode())
    parameter = geometry.plan().bulk[0]
    assert parameter.global_shape == (2, 8, 512)
    assert parameter.src_mesh.nested() == [[0, 1], [2, 3]]
    assert [p.dim for p in parameter.src_placements] == [1, 0]
    assert geometry.tensor_table().groups[0].tensors[0].shape == (16, 16, 32)
    layout = receive_buffer_layout(geometry)
    arena = torch.empty(layout.arena_bytes, dtype=torch.uint8)
    logical = receive_buffer_views(geometry, layout, arena)[tensor.name].view(tensor.shape)
    physical = logical.view(source.global_shape)
    expected = torch.arange(logical.numel(), dtype=torch.float32).reshape_as(logical).bfloat16()
    physical.copy_(expected.view_as(physical))
    torch.testing.assert_close(logical, expected, rtol=0, atol=0)


@pytest.mark.parametrize("fp32", [False, True])
@pytest.mark.parametrize("view", ["transpose", "slice", "expert", "gate", "up"])
def test_noncontiguous_source_packs_into_stable_typed_staging(fp32, view):
    base = torch.arange(120, dtype=torch.float32)
    source = {
        "transpose": base.reshape(10, 12).t(),
        "slice": base.reshape(10, 12)[:, ::2],
        "expert": base.reshape(3, 5, 8).transpose(1, 2),
        "gate": base.reshape(3, 10, 4)[:, :5],
        "up": base.reshape(3, 10, 4)[:, 5:],
    }[view]
    assert not source.is_contiguous()
    publisher = TrainerPublisher(
        {"weight": source}, trainer_world_size=1, inference_world_size=1, rank=0, keep_in_fp32=lambda _: fp32
    )
    spec = publisher.local_params()["weight"]
    assert spec.base.data_ptr() == source.data_ptr()
    staging = spec.enter().buf
    assert staging.is_contiguous()
    for version in range(3):
        source.add_(0.001 + version)
        expected = torch.tensor(source.tolist(), dtype=torch.float32 if fp32 else torch.bfloat16)
        actual = spec.enter().buf
        assert actual.data_ptr() == staging.data_ptr()
        torch.testing.assert_close(actual.view_as(expected), expected, rtol=0, atol=0)


def test_receiver_agreement_and_replay_preserve_expert_values_and_precision():
    tensors = [
        TensorGeometry("expert", (16, 3, 5), "bfloat16", TensorLayout((2, 8, 15), (2, 2), (1, 0)), "g"),
        TensorGeometry("bias", (16,), "float32", TensorLayout((16,), (4,), (0,)), "g"),
    ]
    geometry = TransferGeometry(4, 4, tensors)
    full = {
        "expert": torch.arange(240, dtype=torch.float32).reshape(16, 3, 5).bfloat16(),
        "bias": torch.linspace(1.000001, 1.000009, 16),
    }
    copies_by_rank, sources_by_rank, candidates = [], [], []
    for rank in range(4):
        copies = [
            RecordedCopy(
                "expert", (TensorOperation("select", (0, expert)), TensorOperation("t")), None, "w", 0, (5, 3), (3, 1)
            )
            for expert in range(rank * 4, (rank + 1) * 4)
        ]
        # The float conversion must remain in the replay suffix even after rebasing.
        copies.append(
            RecordedCopy(
                "bias",
                (TensorOperation("narrow", (0, rank * 4, 4)), TensorOperation("bfloat16")),
                None,
                "bias",
                0,
                (4,),
                (1,),
            )
        )
        sources = copy_sources(geometry, copies)
        copies_by_rank.append(copies)
        sources_by_rank.append(sources)
        candidates.append(receive_candidates(geometry, copies, sources, rank))
    agreed = agree_receive_shards(geometry, candidates)
    assert agreed.receive_shards == {"expert": 0, "bias": 0}
    assert TransferGeometry.decode(agreed.encode()) == agreed
    assert agreed.plan().bulk[0].dst_mesh.nested() == [[4, 5], [6, 7]]
    layout = receive_buffer_layout(agreed)
    assert layout.logical_bytes == (480 + 64) // 4
    assert layout.arena_bytes < receive_buffer_layout(geometry).arena_bytes
    for rank, (copies, sources) in enumerate(zip(copies_by_rank, sources_by_rank, strict=True)):
        arena = torch.empty(layout.arena_bytes, dtype=torch.uint8)
        buffers = receive_buffer_views(agreed, layout, arena)
        for tensor in tensors:
            expected = full[tensor.name].chunk(4)[rank]
            buffers[tensor.name].view_as(expected).copy_(expected)
            assert buffers[tensor.name].numel() == torch.Size(agreed.destination(tensor).local_shape).numel()
        for copy, source in zip(copies, sources, strict=True):
            buffer = buffers[copy.source_name]
            actual = apply_chain(replay_source(buffer, source, rank * buffer.numel()), source.replay_ops)
            expected = apply_chain(full[copy.source_name], copy.ops)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # One rank requiring the full tensor prevents every rank from choosing a partial receive.
    candidates[-1] = {}
    assert agree_receive_shards(geometry, candidates).receive_shards == {}
    with pytest.raises(ValueError, match="every inference rank"):
        agree_receive_shards(geometry, candidates[:-1])
    with pytest.raises(ValueError, match="outside"):
        replay_source(torch.empty(60), sources_by_rank[3][0], 0)


def test_noncontiguous_loader_read_can_select_column_shard():
    geometry = TransferGeometry(
        2, 2, [TensorGeometry("weight", (8, 4), "bfloat16", TensorLayout((8, 4), (2,), (0,)), "g")]
    )
    copies = [RecordedCopy("weight", (TensorOperation("narrow", (1, 0, 2)),), None, "w", 0, (8, 2), (2, 1))]
    sources = copy_sources(geometry, copies)
    assert sources[0].source_shape == (8, 4)
    assert receive_candidates(geometry, copies, sources, 0) == {"weight": 1}
    with pytest.raises(ValueError, match="coverage mismatch"):
        copy_sources(geometry, [])


@pytest.mark.parametrize("replicas", [1, 2, 4])
@pytest.mark.parametrize("width", [1, 4])
def test_replica_shards_preserve_payload_and_replay_each_complete_model(replicas, width):
    tensors = [
        TensorGeometry("expert", (16, 3, 5), "bfloat16", TensorLayout((4, 4, 15), (2, 4), (1, 0)), "g"),
        TensorGeometry("norm", (3,), "float32", TensorLayout((3,), (8,), (None,)), "g"),
    ]
    geometry = TransferGeometry(8, replicas * width, tensors, inference_replica_count=replicas)
    copies_by_rank, proposals = [], []
    for rank in range(geometry.inference_world_size):
        local_rank = rank % width
        copies = [
            RecordedCopy(
                "expert", (TensorOperation("select", (0, expert)), TensorOperation("t")), None, "w", 0, (5, 3), (3, 1)
            )
            for expert in range(local_rank * 16 // width, (local_rank + 1) * 16 // width)
        ]
        copies.append(RecordedCopy("norm", (), None, "norm", 0, (3,), (1,)))
        copies_by_rank.append(copies)
        proposals.append(receive_candidates(geometry, copies, copy_sources(geometry, copies), rank))
    agreed = agree_receive_shards(geometry, proposals)
    assert agreed.receive_shards == ({"expert": 0} if width > 1 else {})
    assert TransferGeometry.decode(agreed.encode()) == agreed
    for parameter in agreed.plan().bulk:
        assert parameter.dst_mesh.ranks() == list(range(8, 8 + replicas * width))
        assert parameter.dst_mesh.shape == ((width,) if replicas == 1 else (replicas, width))
        if replicas > 1:
            assert parameter.dst_placements[0].dim is None
    layout = receive_buffer_layout(agreed)
    # Adding replicas changes fan-out, not each worker's tensor payload or arena.
    assert layout.physical_bytes == 480 // width + 12
    covered_experts = [set() for _ in range(replicas)]
    for rank, copies in enumerate(copies_by_rank):
        arena = torch.empty(layout.arena_bytes, dtype=torch.uint8)
        buffers = receive_buffer_views(agreed, layout, arena)
        sources = copy_sources(agreed, copies, rank=rank)
        for version in range(3):
            full = {
                "expert": ((torch.arange(240).reshape(16, 3, 5) + 7 * version) % 127).bfloat16(),
                "norm": torch.tensor([1.000001, 1.000002, 1.000003]) + version,
            }
            expert = full["expert"].chunk(width)[rank % width]
            buffers["expert"].view_as(expert).copy_(expert)
            buffers["norm"].copy_(full["norm"])
            for copy, source in zip(copies, sources, strict=True):
                buffer = buffers[copy.source_name]
                start = geometry.replica_rank(rank) * buffer.numel() if copy.source_name == "expert" else 0
                actual = apply_chain(replay_source(buffer, source, start), source.replay_ops)
                torch.testing.assert_close(actual, apply_chain(full[copy.source_name], copy.ops), rtol=0, atol=0)
        covered_experts[rank // width].update(copy.ops[0].args[1] for copy in copies if copy.source_name == "expert")
    assert covered_experts == [set(range(16)) for _ in range(replicas)]
    with pytest.raises(ValueError, match="outside the inference mesh"):
        geometry.replica_rank(geometry.inference_world_size)


def test_replica_geometry_rejects_invalid_width_and_three_axis_destinations():
    tensor = TensorGeometry("expert", (16, 3, 5), "bfloat16", TensorLayout((2, 8, 15), (2, 2), (1, 0)), "g")
    for world, replicas in ((0, 1), (4, 0), (4, 3)):
        with pytest.raises(ValueError):
            TransferGeometry(4, world, [tensor], inference_replica_count=replicas)
    geometry = TransferGeometry(4, 8, [tensor], receive_shards={"expert": 0}, inference_replica_count=2)
    with pytest.raises(ValueError, match="only one shard axis"):
        geometry.plan()
    with pytest.raises(ValueError, match="only one shard axis"):
        receive_buffer_layout(geometry)


def test_padded_storage_counts_physical_bytes_and_hides_padding_from_replay():
    geometry = TransferGeometry(
        4,
        2,
        [TensorGeometry("weight", (3, 5), "float32", TensorLayout((4, 5), (4,), (0,)), "g")],
        receive_buffer_bytes=80,
    )
    copies = [RecordedCopy("weight", (), None, "w", 0, (3, 5), (5, 1))]
    sources = copy_sources(geometry, copies)
    assert receive_candidates(geometry, copies, sources, 0) == {}
    layout = receive_buffer_layout(geometry)
    assert layout.logical_bytes == 60
    assert layout.physical_bytes == layout.arena_bytes == 80
    buffer = receive_buffer_views(geometry, layout, torch.empty(80, dtype=torch.uint8))["weight"]
    buffer.copy_(torch.arange(20).reshape(4, 5))
    torch.testing.assert_close(replay_source(buffer, sources[0], 0), torch.arange(15).reshape(3, 5).float())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("axis", [1, 2])
@pytest.mark.parametrize("replicas", [1, 2, 4])
def test_nonleading_receiver_shards_replay_exact_current_values(dtype, axis, replicas):
    shape, world = (8, 12, 16), 4
    tensor = TensorGeometry("weight", shape, str(dtype).removeprefix("torch."), TensorLayout(shape, (2,), (0,)), "g")
    geometry = TransferGeometry(2, world * replicas, [tensor], inference_replica_count=replicas)
    copies, proposals = [], []
    for rank in range(world * replicas):
        ops = (
            TensorOperation("narrow", (axis, (rank % world) * shape[axis] // world, shape[axis] // world)),
            TensorOperation("transpose", (0, 2)),
            TensorOperation("float"),
            TensorOperation("contiguous"),
        )
        copy = RecordedCopy("weight", ops, None, "w", 0, (), ())
        copies.append([copy])
        proposals.append(receive_candidates(geometry, [copy], copy_sources(geometry, [copy]), rank))
    agreed = agree_receive_shards(geometry, proposals)
    assert agreed.receive_shards == {"weight": axis}
    assert TransferGeometry.decode(agreed.encode()) == agreed
    assert agreed.plan().bulk[0].dst_placements[-1].dim == axis
    layout = receive_buffer_layout(agreed)
    assert layout.physical_bytes * world == receive_buffer_layout(geometry).physical_bytes
    for rank in range(world * replicas):
        arena = torch.empty(layout.arena_bytes, dtype=torch.uint8)
        buffer = receive_buffer_views(agreed, layout, arena)["weight"]
        [source] = copy_sources(agreed, copies[rank], rank=rank)
        for version in range(3):
            full = ((torch.arange(8 * 12 * 16).reshape(shape) + version * 7) % 127).to(dtype)
            buffer.copy_(full.chunk(world, dim=axis)[rank % world])
            actual = apply_chain(replay_source(buffer, source, 0), source.replay_ops)
            expected = apply_chain(full, copies[rank][0].ops)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="receiver rank"):
        copy_sources(agreed, copies[0])
    with pytest.raises(ValueError, match="does not match"):
        copy_sources(agreed, copies[0], rank=1)


def test_nonleading_shard_requires_all_reads_and_ranks_to_agree():
    from prime_rl.transports.weights.m2n.receiver import shard_replay

    tensor = TensorGeometry("weight", (8, 8), "bfloat16", TensorLayout((8, 8), (2,), (0,)), "g")
    geometry = TransferGeometry(2, 2, [tensor])
    partial = RecordedCopy("weight", (TensorOperation("narrow", (1, 0, 4)),), None, "w", 0, (), ())
    full = RecordedCopy("weight", (), None, "alias", 0, (), ())
    assert receive_candidates(geometry, [partial, full], copy_sources(geometry, [partial, full]), 0) == {}
    assert agree_receive_shards(geometry, [{"weight": 1}, {}]).receive_shards == {}
    assert agree_receive_shards(geometry, [{"weight": 1}, {"weight": 0}]).receive_shards == {}
    # A dtype-changing prefix must retain the full source and run locally.
    assert shard_replay((8, 8), torch.bfloat16, (TensorOperation("float"), *partial.ops), 1, 0, 2) is None
    assert shard_replay((8, 7), torch.bfloat16, partial.ops, 1, 0, 2) is None
    for axis in (-1, 2):
        bad = TransferGeometry(2, 2, [tensor], receive_shards={"weight": axis})
        with pytest.raises(ValueError, match="Invalid M2N receiver shard axis"):
            bad.plan()


@pytest.mark.parametrize("role,rank", [("trainer", 0), ("inference", 3)])
def test_bootstrap_worker_ids_match_metadata_api_contract(role, rank):
    from prime_rl.transports.weights.m2n.bootstrap import M2NBootstrap

    bootstrap = M2NBootstrap("localhost:8001", "test-session", role, rank, 30)
    for peer in (bootstrap.sources, bootstrap.plans):
        assert re.fullmatch(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", peer.worker_id)
        assert peer.rank == rank
        assert peer.role == role


def test_nixl_refreshes_snapshot_sources_without_replacing_staging():
    from types import SimpleNamespace

    from prime_rl.transports.weights.nixl.nixl import NIXLWeightSender

    model = torch.nn.Linear(4, 2, bias=False)
    model.keep_in_fp32_for_weight_transfer = lambda _: False

    def snapshot_hook(module, state_dict, prefix, local_metadata):
        for name, value in list(state_dict.items()):
            state_dict[name] = value.clone()

    model.register_state_dict_post_hook(snapshot_hook)
    sender = object.__new__(NIXLWeightSender)
    sender.world = SimpleNamespace(is_master=True)
    sender.parallel_dims = SimpleNamespace(dp_replicate_enabled=False)
    initial = model.state_dict()
    groups = sender.build_transfer_group_index(initial)
    sender.transfer_group_names = groups.group_names
    sender.staged_shards = sender.collect_local_tensor_shards(initial, groups, model.keep_in_fp32_for_weight_transfer)
    shard = sender.staged_shards[0]
    arena = torch.empty(shard.source_tensor.numel(), dtype=shard.wire_dtype)
    shard.assign_staging_tensor(arena, 0)
    address = shard.staging_tensor.data_ptr()
    with torch.no_grad():
        model.weight.add_(1)
    assert not torch.equal(shard.source_tensor, model.weight)
    sender.refresh_source_tensors(model)
    shard.copy_to_staging()
    assert sender.staged_shards[0] is shard
    assert shard.staging_tensor.data_ptr() == address
    torch.testing.assert_close(shard.staging_tensor, model.weight.to(shard.wire_dtype), rtol=0, atol=0)
    model.register_parameter("extra", torch.nn.Parameter(torch.ones(1)))
    with pytest.raises(ValueError, match="geometry changed"):
        sender.refresh_source_tensors(model)


@pytest.mark.parametrize("change", ["missing", "shape", "dtype"])
def test_m2n_source_refresh_rejects_changed_geometry_without_rebinding(change):
    state = {"weight": torch.ones(4, 4)}
    publisher = TrainerPublisher(
        state, trainer_world_size=1, inference_world_size=1, rank=0, keep_in_fp32=lambda _: False
    )
    before = publisher.local_params()["weight"].base
    replacement = {"weight": torch.zeros(4, 4)}
    if change == "missing":
        replacement.clear()
    elif change == "shape":
        replacement["weight"] = torch.zeros(2, 8)
    else:
        replacement["weight"] = replacement["weight"].to(torch.float64)
    with pytest.raises(ValueError, match="source .*changed"):
        publisher.refresh_source_tensors(replacement, rank=0)
    assert publisher.local_params()["weight"].base is before
