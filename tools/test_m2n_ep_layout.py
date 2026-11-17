"""Exact native transfers from real Torch EP/FSDP shards on disjoint GPUs."""

import argparse
import json
import os
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import nccl.core as nccl
import numpy as np
import torch
import torch.distributed as dist
from nccl.m2n import Handle, Replicate, Shard, reshard
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor.parallel import parallelize_module

from prime_rl.trainer.distributed.expert_parallel import ExpertWeightParallel
from prime_rl.transports.weights.m2n.layout import TensorLayout, source_layout


def run_case(comm, rank, ep, dtype, rounds):
    mesh = DeviceMesh("cuda", torch.arange(4).reshape(4 // ep, ep), mesh_dim_names=("fsdp", "ep"))
    shape = (16, 16, 32)
    expected = (torch.arange(np.prod(shape), device="cuda") % 127).float().reshape(shape) / 8
    value = local = None
    metadata = [None]
    if rank < 4:
        module = nn.Module()
        module.register_parameter("weight", nn.Parameter(expected.clone()))
        parallelize_module(module, mesh["ep"], ExpertWeightParallel())
        fully_shard(module, mesh=mesh["fsdp"])
        value = module.state_dict()["weight"]
        layout = source_layout(tuple(value.shape), tuple(value.device_mesh.shape), value.placements)
        local = value.to_local()
        assert local.is_contiguous()
        torch.testing.assert_close(value.full_tensor(), expected, rtol=0, atol=0)
        metadata[0] = asdict(layout)
    dist.broadcast_object_list(metadata, src=0)
    layout = TensorLayout(**metadata[0])
    physical_shape = layout.global_shape
    placements = [Replicate() if dim is None else Shard(dim) for dim in layout.shard_dims]
    src_mesh = torch.arange(4).reshape(layout.mesh_shape).tolist()
    source = torch.empty(layout.local_shape, dtype=dtype, device="cuda") if rank < 4 else None
    rows = []
    for destination in ("replicated", "expert_shards"):
        if destination == "replicated":
            dst_mesh, dst_placements, dst_shape = [4, 5, 6, 7], [Replicate()], physical_shape
        elif len(physical_shape) == 3 and layout.shard_dims == (1, 0):
            dst_mesh = torch.arange(4, 8).reshape(ep, 4 // ep).tolist()
            dst_placements = [Shard(0), Shard(1)]
            dst_shape = (physical_shape[0] // ep, physical_shape[1] // (4 // ep), physical_shape[2])
        else:
            dst_mesh, dst_placements = [4, 5, 6, 7], [Shard(0)]
            dst_shape = (physical_shape[0] // 4, *physical_shape[1:])
        received = torch.empty(dst_shape, dtype=dtype, device="cuda") if rank >= 4 else None
        handle = Handle.create()
        for version in range(rounds):
            if rank < 4:
                if version:
                    local.add_(0.125)
                source.copy_(local.view(layout.local_shape))
            if received is not None:
                received.fill_(float("nan"))
            torch.cuda.synchronize()
            dist.barrier()
            reshard(
                source,
                received,
                comm,
                stream=torch.cuda.current_stream().cuda_stream,
                handle=handle,
                src_mesh=src_mesh,
                src_placements=placements,
                src_dtype=dtype,
                dst_mesh=dst_mesh,
                dst_placements=dst_placements,
                dst_dtype=dtype,
            )
            torch.cuda.synchronize()
            if rank >= 4:
                # The oracle uses logical expert order, never the proposed layout conversion.
                reference = expected + version * 0.125
                if destination == "expert_shards":
                    reference = reference.chunk(4, dim=0)[rank - 4]
                torch.testing.assert_close(received.flatten(), reference.to(dtype).flatten(), rtol=0, atol=0)
            dist.barrier()
            rows.append(
                {
                    "ep": ep,
                    "fsdp": 4 // ep,
                    "dtype": str(dtype),
                    "destination": destination,
                    "version": version,
                    "exact": True,
                    "layout": asdict(layout),
                }
            )
        handle.destroy()
        if local is not None:
            local.sub_((rounds - 1) * 0.125)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("cpu:gloo,cuda:nccl", timeout=timedelta(seconds=120))
    rank = dist.get_rank()
    if dist.get_world_size() != 8 or args.rounds < 2:
        raise ValueError("Use eight ranks and at least two changing versions")
    uid = nccl.get_unique_id(empty=rank != 0)
    raw = np.asarray(uid.as_ndarray).view(np.uint8).reshape(-1)
    message = [raw.tobytes() if rank == 0 else None]
    dist.broadcast_object_list(message, src=0)
    raw[:] = np.frombuffer(message[0], dtype=np.uint8)
    comm = nccl.Communicator.init(nranks=8, rank=rank, unique_id=uid)
    rows = []
    for ep in (2, 4):
        for dtype in (torch.bfloat16, torch.float32):
            rows.extend(run_case(comm, rank, ep, dtype, args.rounds))
            if rank == 0:
                print(f"PASS EP{ep} FSDP{4 // ep} {dtype}: replicated + sharded destinations", flush=True)
    comm.destroy()
    dist.barrier()
    if rank == 0:
        args.output.write_text(json.dumps({"status": "passed", "rows": rows}, indent=2) + "\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
