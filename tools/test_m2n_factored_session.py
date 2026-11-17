"""Exact mixed dense/EP-FSDP transfers through one MX session; no inference engine."""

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
from torch.distributed.tensor import Shard
from torch.distributed.tensor.parallel import parallelize_module
from torch.distributed.tensor.placement_types import _StridedShard

from prime_rl.trainer.distributed.expert_parallel import ExpertWeightParallel
from prime_rl.transports.weights.m2n.layout import TensorLayout
from prime_rl.transports.weights.m2n.plan import TensorGeometry, TransferGeometry
from prime_rl.transports.weights.m2n.session import M2NSession


class ProbeEngine:
    def __init__(self, dense, expert):
        self.tensors = {"dense": dense, "expert": expert}
        self.plan = ReshardPlan(
            bulk=[
                ParamPlan(
                    name="dense",
                    global_shape=(16, 16, 32),
                    dtype="float32",
                    partition_id=0,
                    src_mesh=MeshSpec((4,)),
                    src_placements=(Placement.shard(0),),
                    dst_mesh=MeshSpec((4,), 4),
                    dst_placements=(Placement.replicate(),),
                    group_key="dense",
                ),
                ParamPlan(
                    name="expert",
                    global_shape=(2, 8, 512),
                    dtype="bfloat16",
                    partition_id=0,
                    src_mesh=MeshSpec((2, 2)),
                    src_placements=(Placement.shard(1), Placement.shard(0)),
                    dst_mesh=MeshSpec((2, 2), 4),
                    dst_placements=(Placement.shard(0), Placement.shard(1)),
                    group_key="expert",
                ),
            ]
        )

    def capture(self):
        return self.plan

    def parameter_names(self):
        return list(self.tensors)

    def local_params(self):
        return {name: LocalParamSpec(base=tensor) for name, tensor in self.tensors.items()}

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
    if dist.get_world_size() != 8 or args.rounds < 2:
        raise ValueError("Use four trainers plus four receivers and at least two changing versions")
    mesh = DeviceMesh("cuda", torch.arange(4).reshape(2, 2), mesh_dim_names=("fsdp", "ep"))
    shape = (16, 16, 32)
    base = (torch.arange(16 * 16 * 32, device="cuda") % 127).float().reshape(shape) / 8
    source = None
    if rank < 4:
        module = nn.Module()
        module.register_parameter("weight", nn.Parameter(base.clone()))
        parallelize_module(module, mesh["ep"], ExpertWeightParallel())
        fully_shard(module, mesh=mesh["fsdp"])
        value = module.state_dict()["weight"]
        assert value.placements == (_StridedShard(0, split_factor=2), Shard(0)), value.placements
        source = value.to_local()
        assert source.is_contiguous() and tuple(source.shape) == (4, 16, 32)
        torch.testing.assert_close(value.full_tensor(), base, rtol=0, atol=0)
    dense = torch.empty(shape if rank >= 4 else (4, 16, 32), dtype=torch.float32, device="cuda")
    expert = torch.empty((1, 4, 512), dtype=torch.bfloat16, device="cuda")
    engine = ProbeEngine(dense, expert)
    geometry = TransferGeometry(
        4,
        4,
        [
            TensorGeometry("dense", shape, "float32", TensorLayout(shape, (4,), (0,)), "dense"),
            TensorGeometry("expert", shape, "bfloat16", TensorLayout((2, 8, 512), (2, 2), (1, 0)), "expert"),
        ],
    )
    session = M2NSession(
        server_url=args.server,
        session_id=f"factored-{os.environ.get('SLURM_JOB_ID', 'local')}",
        geometry=geometry,
        rank=rank if rank < 4 else rank - 4,
        trainer=rank < 4,
        engine=engine,
        device=dense.device,
        timeout=90,
    )
    rows = []
    for step in range(args.rounds):
        if rank < 4:
            dense.copy_((base + step * 0.125).chunk(4, dim=0)[rank])
            if step:
                source.add_(0.125)
            expert.copy_(source.view_as(expert))
        else:
            dense.fill_(float("nan"))
            expert.fill_(float("nan"))
        version, operation = session.start(step)
        for group in range(len(session.groups)):
            if rank < 4:
                session.client.publish_weights(version, group)
            else:
                session.client.update_weights(version, group)
        session.finish(version, operation)
        torch.cuda.synchronize()
        if rank >= 4:
            expected = base + step * 0.125
            torch.testing.assert_close(dense, expected, rtol=0, atol=0)
            # Logical expert order is independent of the source's physical rank order.
            torch.testing.assert_close(
                expert.flatten(), expected.chunk(4, dim=0)[rank - 4].bfloat16().flatten(), rtol=0, atol=0
            )
        dist.barrier()
        if rank == 0:
            rows.append({"version": step, "dense_exact": True, "expert_exact": True})
            print(f"PASS version {step}: dense FP32 + factored EP/FSDP BF16 in one MX session", flush=True)
    session.close()
    dist.barrier()
    if rank == 0:
        args.output.write_text(json.dumps({"status": "passed", "rows": rows}, indent=2) + "\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
