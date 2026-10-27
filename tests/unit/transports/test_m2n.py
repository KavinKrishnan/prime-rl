import pytest
import torch
from pydantic import TypeAdapter, ValidationError

from prime_rl.configs.shared import WeightBroadcastConfig
from prime_rl.transports.weights.m2n.plan import TrainerPublisher, TransferGeometry


def test_m2n_requires_explicit_run_identity():
    adapter = TypeAdapter(WeightBroadcastConfig)
    with pytest.raises(ValidationError):
        adapter.validate_python({"type": "nccl_m2n"})
    config = adapter.validate_python({"type": "nccl_m2n", "session_id": "run-17", "inference_world_size": 2})
    assert config.type == "nccl_m2n"
    assert config.inference_world_size == 2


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
