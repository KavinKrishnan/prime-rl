"""Qualify actual uneven/empty FSDP shards through MX, without an inference engine."""

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from modelexpress_rl.collective import LocalParamSpec
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import fully_shard

from prime_rl.transports.weights.m2n.buffers import receive_buffer_layout, receive_buffer_views
from prime_rl.transports.weights.m2n.plan import TrainerPublisher, TransferGeometry
from prime_rl.transports.weights.m2n.session import M2NSession


class Receiver:
    def __init__(self, geometry):
        self.geometry = geometry
        self.layout = receive_buffer_layout(geometry)
        self.arena = torch.empty(self.layout.arena_bytes, dtype=torch.uint8, device="cuda")
        self.buffers = receive_buffer_views(geometry, self.layout, self.arena)

    def capture(self):
        return self.geometry.plan()

    def parameter_names(self):
        return [tensor.name for tensor in self.geometry.tensors]

    def local_params(self):
        return {name: LocalParamSpec(base=buffer) for name, buffer in self.buffers.items()}

    def start_new_round(self, version):
        for buffer in self.buffers.values():
            buffer.fill_(float("nan"))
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
        raise ValueError("Use four sources and four receivers, with at least two versions")
    mesh = DeviceMesh("cuda", torch.arange(4))
    expected = {
        "matrix": torch.arange(15, device="cuda").reshape(3, 5).float() / 8,
        "norm": torch.arange(5, device="cuda").float() / 8,
        "even": torch.arange(8, device="cuda").float() / 8,
    }
    encoded = [None]
    if rank < 4:
        module = torch.nn.Module()
        for name, tensor in expected.items():
            module.register_parameter(name, torch.nn.Parameter(tensor.clone()))
        fully_shard(module, mesh=mesh)
        publisher = TrainerPublisher(
            module.state_dict(),
            trainer_world_size=4,
            inference_world_size=4,
            rank=rank,
            keep_in_fp32=lambda name: name == "norm",
        )
        if rank == 3:
            assert module.matrix.to_local().numel() == module.norm.to_local().numel() == 0
        print(
            "FSDP_SOURCE "
            + json.dumps({name: list(value.to_local().shape) for name, value in module.state_dict().items()}),
            flush=True,
        )
        if rank == 0:
            encoded[0] = publisher.geometry.encode()
    dist.broadcast_object_list(encoded, src=0)
    geometry = TransferGeometry.decode(encoded[0])
    engine = publisher if rank < 4 else Receiver(geometry)
    session = M2NSession(
        server_url=args.server,
        session_id=f"padded-{os.environ.get('SLURM_JOB_ID', 'local')}",
        geometry=geometry,
        rank=rank if rank < 4 else rank - 4,
        trainer=rank < 4,
        engine=engine,
        device=torch.device("cuda", torch.cuda.current_device()),
        timeout=90,
    )
    library = str(Path(os.environ["M2N_EXPECT_LIBRARY"]).resolve())
    rows = []
    for step in range(args.rounds):
        if step and rank < 4:
            with torch.no_grad():
                for parameter in module.parameters():
                    parameter.to_local().add_(0.125)
        version, operation = session.start(step)
        for group in range(len(session.groups)):
            if rank < 4:
                session.client.publish_weights(version, group)
            else:
                session.client.update_weights(version, group)
        session.finish(version, operation)
        if step == 0:
            libraries = {
                str(Path(line.split()[-1]).resolve())
                for line in Path("/proc/self/maps").read_text().splitlines()
                if "libnccl_m2n.so" in line
            }
            assert libraries == {library}, libraries
        if rank >= 4:
            for name, original in expected.items():
                buffer = engine.buffers[name].flatten()
                torch.testing.assert_close(
                    buffer[: original.numel()].view_as(original),
                    (original + step * 0.125).to(buffer.dtype),
                    rtol=0,
                    atol=0,
                )
                assert not torch.count_nonzero(buffer[original.numel() :])
        dist.barrier()
        rows.append({"version": step, "logical_exact": True, "padding_zero": True})
    session.close()
    dist.barrier()
    if rank == 0:
        args.output.write_text(
            json.dumps({"status": "passed", "native_library": library, "rows": rows}, indent=2) + "\n"
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
