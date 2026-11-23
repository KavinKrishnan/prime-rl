"""Export agreed M2N receive descriptors and per-rank payload accounting."""

import argparse
import csv
from math import prod
from pathlib import Path

import msgspec
import torch

from prime_rl.transports.weights.m2n.plan import TransferGeometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    geometry = msgspec.json.decode(args.geometry.read_bytes(), type=TransferGeometry)
    geometry.plan()
    rows = []
    for tensor in geometry.tensors:
        destination = geometry.destination(tensor)
        itemsize = torch.empty((), dtype=getattr(torch, tensor.dtype), device="meta").element_size()
        rows.append(
            dict(
                tensor=tensor.name,
                group=tensor.group,
                dtype=tensor.dtype,
                source_shape=str(tensor.source.global_shape),
                source_mesh=str(tensor.source.mesh_shape),
                source_shard_axes=str(tensor.source.shard_dims),
                destination_shape=str(destination.local_shape),
                destination_mesh=str(destination.mesh_shape),
                destination_shard_axes=str(destination.shard_dims),
                receiver_axis=geometry.receive_shards.get(tensor.name, "replicated"),
                logical_bytes_per_rank=prod(geometry.receive_shape(tensor)) * itemsize,
                physical_bytes_per_rank=prod(destination.local_shape) * itemsize,
            )
        )
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print({key: sum(row[key] for row in rows) for key in ("logical_bytes_per_rank", "physical_bytes_per_rank")})


if __name__ == "__main__":
    main()
