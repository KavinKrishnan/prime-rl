"""PrimeRL sender and receiver for ModelExpress NCCL M2N."""

from pathlib import Path
from typing import cast

import msgspec
import torch
import torch.distributed as dist
import torch.nn as nn

from prime_rl.configs.shared import M2NWeightBroadcastConfig
from prime_rl.orchestrator.clients import init_model_express_broadcast
from prime_rl.trainer.models.base import PreTrainedModelPrimeRL
from prime_rl.trainer.parallel_dims import ParallelDims
from prime_rl.trainer.world import wait_for_master
from prime_rl.transports.weights.base import WeightReceiver, WeightSender
from prime_rl.transports.weights.m2n.bootstrap import M2NBootstrap
from prime_rl.transports.weights.m2n.operation import OPERATION_FILE
from prime_rl.transports.weights.m2n.plan import TrainerPublisher, TransferGeometry, parameter_aliases
from prime_rl.transports.weights.m2n.profile import stage
from prime_rl.transports.weights.m2n.session import M2NSession


class M2NWeightSender(WeightSender):
    def __init__(self, output_dir: Path, config: M2NWeightBroadcastConfig, parallel_dims: ParallelDims) -> None:
        super().__init__(output_dir, config.timeout)
        if any(d != 1 for d in (parallel_dims.dp_replicate, parallel_dims.cp, parallel_dims.pp)):
            raise ValueError("NCCL M2N currently supports FSDP/EP without DP replication, CP or PP")
        self.config = config
        self.session: M2NSession | None = None

    @torch.no_grad()
    def _broadcast(self, model: nn.Module, step: int, step_dir: Path) -> None:
        if self.session is None:
            model = cast(PreTrainedModelPrimeRL, model)
            publisher = TrainerPublisher(
                model.state_dict(),
                trainer_world_size=self.world.world_size,
                inference_world_size=self.config.inference_world_size,
                rank=self.world.rank,
                keep_in_fp32=model.keep_in_fp32_for_weight_transfer,
                aliases=parameter_aliases(model),
                receive_buffer_bytes=self.config.receive_buffer_bytes,
                inference_replica_count=self.config.inference_replica_count,
            )
            encoded = [None]
            if self.world.is_master:
                bootstrap = M2NBootstrap(
                    f"{self.config.host}:{self.config.port}", self.config.session_id, "trainer", 0, self.config.timeout
                )
                bootstrap.publish_source(publisher.geometry)
                encoded[0] = bootstrap.agree(publisher.geometry).encode()
            wait_for_master(f"m2n/plan/{self.config.session_id}", self.config.timeout)
            dist.broadcast_object_list(encoded, src=0)
            agreed = TransferGeometry.decode(encoded[0])
            if msgspec.structs.replace(agreed, receive_shards={}) != publisher.geometry:
                raise ValueError("M2N trainers disagree on source geometry")
            publisher.geometry = agreed
            self.session = M2NSession(
                server_url=f"{self.config.host}:{self.config.port}",
                session_id=self.config.session_id,
                geometry=publisher.geometry,
                rank=self.world.rank,
                trainer=True,
                engine=publisher,
                device=torch.device("cuda", torch.cuda.current_device()),
                timeout=self.config.timeout,
            )
        else:
            if parameter_aliases(model) != self.session.engine.geometry.aliases:
                raise ValueError("M2N source aliases changed after initialization")
            self.session.engine.refresh_source_tensors(model.state_dict(), self.world.rank)
        version, operation = self.session.start(step, operation_path=step_dir / OPERATION_FILE)
        try:
            for group in range(len(self.session.groups)):
                with stage(self.session.profile, "group_publish", group):
                    self.session.client.publish_weights(version, group)
            self.session.finish(version, operation)
        except BaseException:
            self.session.finish_profile("failed")
            raise


class M2NWeightReceiver(WeightReceiver):
    async def initialize(self) -> None:
        from prime_rl.inference.dynamo import DynamoAdminPlane

        if isinstance(self.admin_plane, DynamoAdminPlane):
            raise ValueError("NCCL M2N requires PrimeRL vLLM servers; Dynamo is not supported")
        await init_model_express_broadcast(
            self.admin_plane,
            self.config.host,
            self.config.port,
            self.config.timeout,
            self.config.inference_world_size,
            self.config.session_id,
            control_dir=str(self.broadcast_dir.resolve()),
            inference_replica_count=self.config.inference_replica_count,
        )

    async def receive(self, step: int) -> None:
        await self.admin_plane.update_weights(
            None,
            transport="nccl_m2n",
            step=step,
            on_paused=lambda: self._ack(step),
        )
