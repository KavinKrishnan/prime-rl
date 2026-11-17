"""MX-session correctness for dense and EP/FSDP tensors in one changing version."""

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from modelexpress_rl.collective import LocalParamSpec
from modelexpress_rl.collective.types import MeshSpec, ParamPlan, Placement, ReshardPlan
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor.parallel import parallelize_module

from prime_rl.trainer.distributed.expert_parallel import ExpertWeightParallel
from prime_rl.transports.weights.m2n.layout import source_layout
from prime_rl.transports.weights.m2n.plan import TensorGeometry, TransferGeometry
from prime_rl.transports.weights.m2n.session import M2NSession


class ProbeEngine:
    def __init__(self, tensor, shape, sharded_destination):
        self.tensor = tensor
        self.plan = ReshardPlan(
            bulk=[
                ParamPlan(
                    name="weight",
                    global_shape=shape,
                    dtype=str(tensor.dtype).removeprefix("torch."),
                    partition_id=0,
                    src_mesh=MeshSpec((4,)),
                    src_placements=(Placement.shard(0),),
                    dst_mesh=MeshSpec((4,), 4),
                    dst_placements=(Placement.shard(0) if sharded_destination else Placement.replicate(),),
                    group_key="g",
                )
            ]
        )

    def capture(self):
        return self.plan

    def parameter_names(self):
        return ["weight"]

    def local_params(self):
        return {"weight": LocalParamSpec(base=self.tensor)}

    def start_new_round(self, version):
        torch.cuda.synchronize()

    def install(self, group):
        pass

    def finish(self):
        torch.cuda.synchronize()

    def cleanup(self):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server")
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=10)
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("cpu:gloo,cuda:nccl", timeout=timedelta(seconds=120))
    rank = dist.get_rank()
    if dist.get_world_size() != 8:
        raise ValueError("Use four trainers plus four receivers")
    mesh = DeviceMesh("cuda", torch.arange(4).reshape(2, 2), mesh_dim_names=("fsdp", "ep"))
    shape = (16, 16, 32)
    base = (torch.arange(16 * 16 * 32, device="cuda") % 127).float().reshape(shape) / 8
    expert = None
    order = [None]
    if rank < 4:
        module = nn.Module()
        module.register_parameter("weight", nn.Parameter(base.clone()))
        parallelize_module(module, mesh["ep"], ExpertWeightParallel())
        fully_shard(module, mesh=mesh["fsdp"])
        value = module.state_dict()["weight"]
        layout = source_layout(tuple(value.shape), tuple(value.device_mesh.shape), value.placements)
        expert = value.to_local()
        torch.testing.assert_close(value.full_tensor(), base, rtol=0, atol=0)
        order[0] = layout.trainer_ranks
    dist.broadcast_object_list(order, src=0)
    dense_buffer = torch.empty(shape if rank >= 4 else (4, 16, 32), dtype=torch.float32, device="cuda")
    expert_buffer = torch.empty((4, 16, 32), dtype=torch.bfloat16, device="cuda")
    sessions = []
    for name, buffer, trainer_order, sharded_destination in (
        ("dense", dense_buffer, tuple(range(4)), False),
        ("expert", expert_buffer, tuple(order[0]), True),
    ):
        engine = ProbeEngine(buffer, shape, sharded_destination)
        geometry = TransferGeometry(
            4, 4, [TensorGeometry("weight", shape, str(buffer.dtype).removeprefix("torch."), 0, "g")]
        )
        session = M2NSession(
            server_url=args.server,
            session_id=f"ep-sessions-{os.environ.get('SLURM_JOB_ID', 'local')}-{name}",
            geometry=geometry,
            rank=rank if rank < 4 else rank - 4,
            trainer=rank < 4,
            engine=engine,
            device=buffer.device,
            timeout=90,
            trainer_rank_order=trainer_order,
        )
        sessions.append(session)
    rows = []
    for version in range(args.rounds):
        if rank < 4:
            dense_buffer.copy_((base + version * 0.125).chunk(4, dim=0)[rank])
            if version:
                expert.add_(0.125)
            expert_buffer.copy_(expert)
        else:
            dense_buffer.fill_(float("nan"))
            expert_buffer.fill_(float("nan"))
        rounds = [s.start(version) for s in sessions]
        for session, (v, _) in zip(sessions, rounds, strict=True):
            if rank < 4:
                session.client.publish_weights(v, 0)
            else:
                session.client.update_weights(v, 0)
        for session, (v, operation) in zip(sessions, rounds, strict=True):
            session.finish(v, operation)
        torch.cuda.synchronize()
        if rank >= 4:
            expected = base + version * 0.125
            torch.testing.assert_close(dense_buffer, expected, rtol=0, atol=0)
            torch.testing.assert_close(expert_buffer, expected.chunk(4, dim=0)[rank - 4].bfloat16(), rtol=0, atol=0)
        dist.barrier()
        if rank == 0:
            rows.append({"version": version, "dense_exact": True, "expert_exact": True, "trainer_order": order[0]})
            print(f"PASS version {version}: dense FP32 + EP/FSDP BF16 via MX", flush=True)
    for session in reversed(sessions):
        session.close()
    dist.barrier()
    if rank == 0:
        args.output.write_text(json.dumps({"status": "passed", "rows": rows}, indent=2) + "\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
