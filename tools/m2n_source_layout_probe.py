"""Inspect real EP/FSDP source ownership before extending the M2N adapter.

Run with torchrun on four GPUs. The fixture uses PrimeRL's expert partitioner
and Torch fully_shard; it does not run a model forward or transfer weights.
"""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from nccl.m2n.placement import normalize_placements
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor.parallel import parallelize_module

from prime_rl.trainer.distributed.expert_parallel import ExpertWeightParallel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    if dist.get_world_size() != 4:
        raise ValueError("This ownership probe requires four ranks")
    mesh = init_device_mesh("cuda", (2, 2), mesh_dim_names=("fsdp", "ep"))
    expected = torch.arange(8 * 16 * 32, dtype=torch.float32, device="cuda").reshape(8, 16, 32)
    rows = []
    for case in ("ep_only", "fsdp_only", "ep_fsdp"):
        module = nn.Module()
        module.register_parameter("weight", nn.Parameter(expected.clone()))
        if case != "fsdp_only":
            parallelize_module(module, mesh["ep"], ExpertWeightParallel())
        if case != "ep_only":
            fully_shard(module, mesh=mesh["fsdp"] if case == "ep_fsdp" else mesh._flatten())
        value = module.state_dict()["weight"]
        # Full reconstruction is an oracle, never part of the proposed data path.
        torch.testing.assert_close(value.full_tensor(), expected, rtol=0, atol=0)
        local = value.to_local()
        try:
            native_placements = list(normalize_placements(value.placements))
            native_error = None
        except (TypeError, ValueError) as error:
            native_placements = None
            native_error = str(error)
        row = {
            "rank": dist.get_rank(),
            "case": case,
            "mesh": value.device_mesh.mesh.tolist(),
            "mesh_names": value.device_mesh.mesh_dim_names,
            "placements": [str(placement) for placement in value.placements],
            "placement_classes": [type(placement).__name__ for placement in value.placements],
            "global_shape": list(value.shape),
            "local_shape": list(local.shape),
            "local_stride": list(local.stride()),
            "first_element": local.flatten()[0].item(),
            "last_element": local.flatten()[-1].item(),
            "native_placements": native_placements,
            "native_placement_error": native_error,
            "full_reconstruction_exact": True,
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
        del value, local, module
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, rows)
    if dist.get_rank() == 0:
        args.output.write_text(json.dumps(gathered, indent=2) + "\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
