"""M2N membership and version completion shared by trainer and inference."""

import atexit
import hashlib
import time
from pathlib import Path
from uuid import uuid4

import grpc
import torch
from modelexpress_rl import refit_collective_pb2 as pb
from modelexpress_rl.collective import RefitClientGenerator, RefitClientTrainer
from modelexpress_rl.collective.backend import require_nccl_m2n
from modelexpress_rl.collective.rendezvous import CollectiveRendezvous

from prime_rl.transports.weights.m2n.operation import OperationReference, wait_operation
from prime_rl.transports.weights.m2n.plan import TransferGeometry
from prime_rl.transports.weights.m2n.profile import UpdateProfile, profile_enabled, stage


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
        self.engine = engine
        self.role = "trainer" if trainer else "generator"
        self.rank = rank
        self.geometry_digest = hashlib.sha256(geometry.encode()).hexdigest()
        self.profile: UpdateProfile | None = None
        self.channel = grpc.insecure_channel(server_url)
        self.rendezvous = CollectiveRendezvous(self.channel, rpc_timeout_s=min(timeout, 30))
        trainers = [f"{session_id}:trainer:{i}" for i in range(geometry.trainer_world_size)]
        generators = [f"{session_id}:inference:{i}" for i in range(geometry.inference_world_size)]
        slots = trainers if trainer else generators
        self.worker_id = f"{slots[rank]}:{uuid4().hex}"
        client_type = RefitClientTrainer if trainer else RefitClientGenerator
        self.client = client_type(
            rendezvous=self.rendezvous,
            model_name=f"prime-rl-m2n:{session_id}",
            trainer_slots=trainers,
            generator_slots=generators,
            source_partition_count=1,
            slot_id=slots[rank],
            worker_id=self.worker_id,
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

    def start(self, step: int, *, operation_path: Path | None = None) -> tuple[str, str]:
        version = str(step)
        self.profile = (
            UpdateProfile(
                session_id=self.session_id,
                worker_id=self.worker_id,
                role=self.role,
                rank=self.rank,
                version=version,
            )
            if profile_enabled()
            else None
        )
        self.engine.profile = self.profile
        if self.profile is not None:
            self.profile.counters["expected_groups"] = len(self.groups)
        try:
            if operation_path is None:
                with stage(self.profile, "create_operation"):
                    operation = self.client.create_operation(version, key_prefix=f"prime-rl:{self.session_id}")
            else:
                membership = self.client.membership
                reference = OperationReference(
                    self.session_id, version, membership.group_id, membership.epoch, self.geometry_digest, ""
                )
                creator = self.role == "trainer" and self.rank == 0
                if self.profile is not None:
                    self.profile.counters["single_operation"] = 1
                    self.profile.counters["operation_creation_requests"] = int(creator)
                if creator:
                    with stage(self.profile, "create_operation"):
                        operation = self.client.create_operation(version, key_prefix=f"prime-rl:{self.session_id}")
                    with stage(self.profile, "publish_operation_reference"):
                        OperationReference(
                            reference.session_id,
                            reference.version,
                            reference.group_id,
                            reference.epoch,
                            reference.geometry_digest,
                            operation,
                        ).publish(operation_path)
                else:
                    with stage(self.profile, "wait_operation_reference"):
                        operation = wait_operation(operation_path, reference, self.timeout)
            # The client combines operation binding with engine preparation.
            with stage(self.profile, "start_weight_update"):
                self.client.start_weight_update(version, operation)
        except BaseException:
            self.finish_profile("failed")
            raise
        return version, operation

    def finish(self, version: str, operation: str) -> None:
        try:
            # Includes remaining transfer work, loader finalization and the success report.
            with stage(self.profile, "finish_weight_update"):
                self.client.finish_weight_update(version, operation_id=operation)
            with stage(self.profile, "global_completion"):
                self._wait_for_completion(version, operation)
        except BaseException:
            self.finish_profile("failed")
            raise
        self.finish_profile("completed")

    def _wait_for_completion(self, version: str, operation: str) -> None:
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            with stage(self.profile, "completion_query"):
                transfer = self.rendezvous.get_transfer(operation)
            if self.profile is not None:
                self.profile.counters["completion_polls"] = self.profile.counters.get("completion_polls", 0) + 1
            if transfer.state == pb.COLLECTIVE_TRANSFER_STATE_COMPLETE:
                return
            if transfer.state in (pb.COLLECTIVE_TRANSFER_STATE_FAILED, pb.COLLECTIVE_TRANSFER_STATE_ABORTED):
                raise RuntimeError(f"M2N update {version} failed: {transfer.failure_message}")
            with stage(self.profile, "completion_poll_sleep"):
                time.sleep(0.1)
        raise TimeoutError(f"M2N update {version} did not receive every participant's success report")

    def finish_profile(self, status: str) -> None:
        profile, self.profile = self.profile, None
        self.engine.profile = None
        if profile is not None:
            profile.emit(status)

    def close(self) -> None:
        atexit.unregister(self.close)
        try:
            self.client.cleanup()
        finally:
            self.rendezvous.close()
            self.channel.close()
