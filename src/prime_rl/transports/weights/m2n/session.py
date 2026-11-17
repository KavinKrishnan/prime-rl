"""M2N membership and version completion shared by trainer and inference."""

import atexit
import time
from uuid import uuid4

import grpc
import torch
from modelexpress_rl import refit_collective_pb2 as pb
from modelexpress_rl.collective import RefitClientGenerator, RefitClientTrainer
from modelexpress_rl.collective.backend import require_nccl_m2n
from modelexpress_rl.collective.rendezvous import CollectiveRendezvous

from prime_rl.transports.weights.m2n.plan import TransferGeometry


class M2NSession:
    def __init__(
        self,
        *,
        server_url: str,
        session_id: str,
        geometry: TransferGeometry,
        rank: int,
        trainer: bool,
        engine,
        device,
        timeout: int,
    ) -> None:
        require_nccl_m2n()
        self.timeout = timeout
        self.session_id = session_id
        self.channel = grpc.insecure_channel(server_url)
        self.rendezvous = CollectiveRendezvous(self.channel, rpc_timeout_s=min(timeout, 30))
        trainers = [f"{session_id}:trainer:{i}" for i in range(geometry.trainer_world_size)]
        generators = [f"{session_id}:inference:{i}" for i in range(geometry.inference_world_size)]
        slots = trainers if trainer else generators
        client_type = RefitClientTrainer if trainer else RefitClientGenerator
        self.client = client_type(
            rendezvous=self.rendezvous,
            model_name=f"prime-rl-m2n:{session_id}",
            trainer_slots=trainers,
            generator_slots=generators,
            source_partition_count=1,
            slot_id=slots[rank],
            worker_id=f"{slots[rank]}:{uuid4().hex}",
            index_in_role=rank,
            device=device,
            # vLLM TP workers use a non-default stream; native M2N defaults to stream 0.
            streams=[torch.cuda.current_stream(device)],
        )
        if trainer:
            self.client.initialize(engine, source_partition=0, expected_parameters=engine.parameter_names())
        else:
            self.client.initialize(engine, expected_parameters=engine.parameter_names())
        self.groups = geometry.groups()
        self.client.setup_layer_groups(self.groups)
        atexit.register(self.close)
        self.client.compute_plan()

    def start(self, step: int) -> tuple[str, str]:
        version = str(step)
        operation = self.client.create_operation(version, key_prefix=f"prime-rl:{self.session_id}")
        self.client.start_weight_update(version, operation)
        return version, operation

    def finish(self, version: str, operation: str) -> None:
        self.client.finish_weight_update(version, operation_id=operation)
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            transfer = self.rendezvous.get_transfer(operation)
            if transfer.state == pb.COLLECTIVE_TRANSFER_STATE_COMPLETE:
                return
            if transfer.state in (pb.COLLECTIVE_TRANSFER_STATE_FAILED, pb.COLLECTIVE_TRANSFER_STATE_ABORTED):
                raise RuntimeError(f"M2N update {version} failed: {transfer.failure_message}")
            time.sleep(0.1)
        raise TimeoutError(f"M2N update {version} did not receive every participant's success report")

    def close(self) -> None:
        atexit.unregister(self.close)
        try:
            self.client.cleanup()
        finally:
            self.rendezvous.close()
            self.channel.close()
