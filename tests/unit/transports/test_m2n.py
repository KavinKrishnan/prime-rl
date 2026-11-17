import pytest
import torch
from pydantic import TypeAdapter, ValidationError

from prime_rl.configs.shared import WeightBroadcastConfig
from prime_rl.transports.weights.m2n.buffers import receive_buffer_layout, receive_buffer_views
from prime_rl.transports.weights.m2n.layout import SourceLayout
from prime_rl.transports.weights.m2n.plan import TensorGeometry, TrainerPublisher, TransferGeometry


def test_m2n_requires_explicit_run_identity():
    adapter = TypeAdapter(WeightBroadcastConfig)
    with pytest.raises(ValidationError):
        adapter.validate_python({"type": "nccl_m2n"})
    config = adapter.validate_python({"type": "nccl_m2n", "session_id": "run-17", "inference_world_size": 2})
    assert config.type == "nccl_m2n"
    assert config.inference_world_size == 2
    assert config.receive_buffer_bytes == 1024**3
    with pytest.raises(ValidationError):
        adapter.validate_python({"type": "nccl_m2n", "session_id": "run-17", "receive_buffer_bytes": 0})


def test_geometry_and_staging_preserve_precision_and_source_values():
    state = {
        "layers.0.weight": torch.arange(16, dtype=torch.float32).reshape(4, 4),
        "layers.1.weight": torch.arange(8, dtype=torch.float32).reshape(4, 2),
        "norm.weight": torch.tensor([1.000001, 1.000002]),
        "counter": torch.tensor(9),
    }
    publisher = TrainerPublisher(
        state,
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
    for version in range(3):
        state["layers.0.weight"].add_(version)
        for name, spec in specs.items():
            value = spec.enter().buf
            dtype = torch.float32 if name == "norm.weight" else torch.bfloat16
            assert value.dtype == dtype
            torch.testing.assert_close(value, state[name].to(dtype), rtol=0, atol=0)
            assert value.data_ptr() != state[name].data_ptr()
    assert geometry.tensor_table().groups[0].tensors[0].shape == (4, 4)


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
            TensorGeometry(f"layers.{group}.{name}", shape, dtype, SourceLayout(shape, (2,), (None,)), f"layer.{group}")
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
        TensorGeometry("a", (1,), "bfloat16", SourceLayout((1,), (1,), (None,)), "g"),
        TensorGeometry("b", (), "float32", SourceLayout((), (1,), (None,)), "g"),
    ]
    layout = receive_buffer_layout(TransferGeometry(1, 1, tensors, receive_buffer_bytes=260))
    assert layout.offsets == {"a": 0, "b": 256}
    assert layout.arena_bytes == 260
    with pytest.raises(ValueError, match="Duplicate M2N tensor name"):
        receive_buffer_layout(TransferGeometry(1, 1, [tensors[0], tensors[0]]))


def test_factored_metadata_keeps_engine_shape_and_transfer_view_separate():
    source = SourceLayout((2, 8, 512), (2, 2), (1, 0))
    tensor = TensorGeometry("layers.0.expert", (16, 16, 32), "bfloat16", source, "layer.0")
    geometry = TransferGeometry.decode(TransferGeometry(4, 4, [tensor]).encode())
    parameter = geometry.plan().bulk[0]
    assert parameter.global_shape == (2, 8, 512)
    assert parameter.src_mesh.nested() == [[0, 1], [2, 3]]
    assert [p.dim for p in parameter.src_placements] == [1, 0]
    assert geometry.tensor_table().groups[0].tensors[0].shape == (16, 16, 32)
    layout = receive_buffer_layout(geometry)
    arena = torch.empty(layout.arena_bytes, dtype=torch.uint8)
    logical = receive_buffer_views(geometry, layout, arena)[tensor.name]
    physical = logical.view(source.global_shape)
    expected = torch.arange(logical.numel(), dtype=torch.float32).reshape_as(logical).bfloat16()
    physical.copy_(expected.view_as(physical))
    torch.testing.assert_close(logical, expected, rtol=0, atol=0)


def test_noncontiguous_source_is_rejected_before_capture():
    with pytest.raises(ValueError, match="contiguous"):
        TrainerPublisher(
            {"weight": torch.empty(4, 8).t()},
            trainer_world_size=1,
            inference_world_size=1,
            rank=0,
            keep_in_fp32=lambda _: False,
        )
