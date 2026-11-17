"""PrimeRL sender and receiver for ModelExpress NCCL M2N."""

from pathlib import Path
from typing import cast

import torch
import torch.nn as nn
from modelexpress.client import MxClient

from prime_rl.configs.shared import M2NWeightBroadcastConfig
from prime_rl.orchestrator.clients import init_model_express_broadcast
from prime_rl.trainer.models.base import PreTrainedModelPrimeRL
from prime_rl.trainer.parallel_dims import ParallelDims
from prime_rl.transports.weights.base import WeightReceiver, WeightSender
from prime_rl.transports.weights.m2n.plan import TrainerPublisher, parameter_aliases
from prime_rl.transports.weights.m2n.session import M2NSession
from prime_rl.transports.weights.nixl.model_express import ModelExpressSession


class M2NWeightSender(WeightSender):
    def __init__(self, output_dir: Path, config: M2NWeightBroadcastConfig, parallel_dims: ParallelDims) -> None:
        super().__init__(output_dir, config.timeout)
        if any(d != 1 for d in (parallel_dims.dp_replicate, parallel_dims.cp, parallel_dims.pp, parallel_dims.ep)):
            raise ValueError("NCCL M2N currently supports FSDP without DP replication, CP, PP or EP")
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
            )
            if self.world.is_master:
                discovery = ModelExpressSession(
                    MxClient(server_url=f"{self.config.host}:{self.config.port}"),
                    "trainer",
                    0,
                    f"m2n:{self.config.session_id}",
                    "trainer-table",
                )
                discovery.publish(nixl_metadata=publisher.geometry.encode())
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
        version, operation = self.session.start(step)
        for group in range(len(self.session.groups)):
            self.session.client.publish_weights(version, group)
        self.session.finish(version, operation)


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
        )

    async def receive(self, step: int) -> None:
        await self.admin_plane.update_weights(
            None,
            transport="nccl_m2n",
            step=step,
            on_paused=lambda: self._ack(step),
        )
