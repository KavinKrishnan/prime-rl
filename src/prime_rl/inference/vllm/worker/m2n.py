"""M2N receives with the same composed vLLM loaders used by NIXL."""

import os
from collections import defaultdict
from typing import TYPE_CHECKING

import torch
from modelexpress.client import MxClient
from modelexpress_rl.collective import LocalParamSpec, envs
from modelexpress_rl.collective.spi import RefitCtx
from vllm.config import set_current_vllm_config

from prime_rl.inference.vllm.worker.composed import ComposedWeightUpdateWorker, TensorCopyPlan
from prime_rl.inference.vllm.worker.weight_transfer import update_mla_absorbed_weights
from prime_rl.transports.weights.m2n.buffers import receive_buffer_layout, receive_buffer_views
from prime_rl.transports.weights.m2n.plan import TransferGeometry
from prime_rl.transports.weights.m2n.session import M2NSession
from prime_rl.transports.weights.nixl.model_express import ModelExpressSession

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker
else:
    Worker = object


class GeneratorLoader:
    def __init__(self, worker: "M2NWeightUpdateWorker", geometry: TransferGeometry) -> None:
        self.worker = worker
        self.geometry = geometry
        for alias, source in geometry.aliases.items():
            if worker.raw_model.get_parameter(alias) is not worker.raw_model.get_parameter(source):
                raise ValueError(f"Trainer ties {alias} to {source}, but inference does not")
        self._require_serial_pipeline()
        self.buffer_layout = receive_buffer_layout(geometry)
        copies = worker.trace_weight_loads(geometry.tensor_table())
        unused = {tensor.name for tensor in geometry.tensors} - {copy.source_name for copy in copies}
        if unused:
            raise ValueError(f"vLLM weight loading did not consume trainer tensors: {sorted(unused)}")
        group_for = {name: i for i, group in enumerate(geometry.groups()) for name in group}
        reload_layers = {id(c.destination_module): c.destination_module for c in copies if not c.is_persistent}
        layer_groups = {}
        for copy in copies:
            layer = id(copy.destination_module)
            group = group_for[copy.source_name]
            if layer in reload_layers and layer_groups.setdefault(layer, group) != group:
                raise ValueError("A vLLM reload layer cannot span multiple M2N transfer groups")
        self.stream = torch.cuda.current_stream(worker.device)
        self._installed = torch.cuda.Event()
        self.arena = torch.empty(self.buffer_layout.arena_bytes, dtype=torch.uint8, device=worker.device)
        self.buffers = receive_buffer_views(geometry, self.buffer_layout, self.arena)
        self.layers = []
        for group in range(len(geometry.groups())):
            regular, persistent = defaultdict(list), defaultdict(list)
            for copy in copies:
                if group_for[copy.source_name] != group:
                    continue
                plans = persistent if copy.is_persistent else regular
                plans[id(copy.destination_module)].append(
                    TensorCopyPlan(copy, self.buffers[copy.source_name], copy.ops)
                )
            self.layers.append(worker.build_layer_transfer_plans(reload_layers, regular, persistent))

    def capture(self):
        return self.geometry.plan()

    def parameter_names(self) -> list[str]:
        return [t.name for t in self.geometry.tensors]

    def local_params(self) -> dict[str, LocalParamSpec]:
        return {
            tensor.name: LocalParamSpec(
                base=self.buffers[tensor.name].view(tensor.source.global_shape), pre=self._prepare_receive
            )
            for tensor in self.geometry.tensors
        }

    @staticmethod
    def _require_serial_pipeline() -> None:
        if envs.MX_NCCL_REFIT_PIPELINE_DEPTH != 1:
            raise ValueError("The bounded M2N receive arena requires MX_NCCL_REFIT_PIPELINE_DEPTH=1")

    def _prepare_receive(self, buffer: torch.Tensor) -> RefitCtx:
        # A completed transfer is not enough: replay may still be reading the previous group.
        torch.cuda.current_stream(self.worker.device).wait_event(self._installed)
        return RefitCtx(buf=buffer)

    def start_new_round(self, version: str) -> None:
        from vllm.model_executor.model_loader.reload.layerwise import initialize_layerwise_reload

        self._require_serial_pipeline()
        initialize_layerwise_reload(self.worker.raw_model)

    def install(self, layer_group_id: int) -> None:
        with torch.cuda.stream(self.stream):
            self.worker.replay_layers(self.layers[layer_group_id])
            self._installed.record(self.stream)

    def finish(self) -> None:
        from vllm.model_executor.model_loader.reload.layerwise import finalize_layerwise_reload

        finalize_layerwise_reload(self.worker.raw_model, self.worker.model_runner.model_config)
        update_mla_absorbed_weights(self.worker.raw_model)
        torch.cuda.synchronize(self.worker.device)

    def cleanup(self) -> None:
        self.layers.clear()
        self.buffers.clear()
        self.arena = None


class M2NWeightUpdateWorker(ComposedWeightUpdateWorker, Worker):
    _m2n_config: tuple[str, int, int, int, int, str] | None = None

    def liveness_probe(self) -> None:
        return None

    def init_broadcaster(
        self,
        host: str,
        port: int,
        rank_offset: int,
        inference_world_size: int,
        timeout: int,
        session_id: str = "default",
    ) -> None:
        # One arena requires serial installation; the MX client otherwise defaults to two groups.
        os.environ.setdefault("MX_NCCL_REFIT_PIPELINE_DEPTH", "1")
        GeneratorLoader._require_serial_pipeline()
        config = (host, port, rank_offset, inference_world_size, timeout, session_id)
        if self._m2n_config is not None:
            if self._m2n_config != config:
                raise RuntimeError("Restart inference workers before changing M2N membership")
            return
        if (
            self.parallel_config.pipeline_parallel_size != 1
            or self.parallel_config.enable_expert_parallel
            or self.parallel_config.data_parallel_size != 1
        ):
            raise ValueError("NCCL M2N inference supports tensor parallelism without internal DP, PP or EP")
        self.m2n_rank = rank_offset + self.rank
        if not 0 <= self.m2n_rank < inference_world_size:
            raise ValueError("M2N inference rank is outside the configured worker pool")
        self.m2n_world_size = inference_world_size
        self.m2n_server_url = f"{host}:{port}"
        self.m2n_session_id = session_id
        self.m2n_timeout = timeout
        self.m2n_session: M2NSession | None = None
        self.m2n_failed = False
        self.m2n_version: int | None = None
        self._m2n_config = config

    @torch.no_grad()
    def update_weights_from_path(self, weight_dir: str | None = None, *, weight_version: int) -> None:
        if self.m2n_failed:
            raise RuntimeError("The previous M2N update failed; restart the inference workers before retrying")
        if self.m2n_version == weight_version:
            return
        if self.m2n_version is not None and weight_version < self.m2n_version:
            raise ValueError("M2N policy versions must increase")
        with torch.device(self.device), set_current_vllm_config(self.vllm_config):
            try:
                if self.m2n_session is None:
                    discovery = ModelExpressSession(
                        MxClient(server_url=self.m2n_server_url),
                        "inference",
                        self.m2n_rank,
                        f"m2n:{self.m2n_session_id}",
                        f"inference-{self.m2n_rank}",
                    )
                    trainer = discovery.wait_for("trainer", count=1, timeout=self.m2n_timeout)[0]
                    geometry = TransferGeometry.decode(discovery.fetch(trainer).nixl_metadata)
                    if geometry.inference_world_size != self.m2n_world_size:
                        raise ValueError("Trainer and inference worker counts disagree")
                    loader = GeneratorLoader(self, geometry)
                    self.m2n_session = M2NSession(
                        server_url=self.m2n_server_url,
                        session_id=self.m2n_session_id,
                        geometry=geometry,
                        rank=self.m2n_rank,
                        trainer=False,
                        engine=loader,
                        device=self.device,
                        timeout=self.m2n_timeout,
                    )
                version, operation = self.m2n_session.start(weight_version)
                for group in range(len(self.m2n_session.groups)):
                    self.m2n_session.client.update_weights(version, group)
                self.m2n_session.finish(version, operation)
                self.m2n_version = weight_version
            except BaseException:
                # A partially installed policy must never be served or retried in place.
                self.m2n_failed = True
                raise
