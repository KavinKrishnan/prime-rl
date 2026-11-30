"""M2N receives with the same composed vLLM loaders used by NIXL."""

import os
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import msgspec
import torch
from modelexpress_rl.collective import LocalParamSpec, envs
from modelexpress_rl.collective.spi import RefitCtx
from vllm.config import set_current_vllm_config

from prime_rl.inference.vllm.worker.composed import ComposedWeightUpdateWorker, TensorCopyPlan
from prime_rl.inference.vllm.worker.weight_transfer import update_mla_absorbed_weights
from prime_rl.transports.weights.m2n.bootstrap import M2NBootstrap
from prime_rl.transports.weights.m2n.buffers import receive_buffer_layout, receive_buffer_views
from prime_rl.transports.weights.m2n.operation import OPERATION_FILE
from prime_rl.transports.weights.m2n.plan import TransferGeometry
from prime_rl.transports.weights.m2n.profile import UpdateProfile, stage
from prime_rl.transports.weights.m2n.receiver import copy_sources, receive_candidates, replay_source
from prime_rl.transports.weights.m2n.session import M2NSession
from prime_rl.transports.weights.nixl.graph import RecordedCopy
from prime_rl.utils.pathing import get_step_path

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker
else:
    Worker = object


class GeneratorLoader:
    def __init__(self, worker: "M2NWeightUpdateWorker", geometry: TransferGeometry, copies: list[RecordedCopy]) -> None:
        self.worker = worker
        self.geometry = geometry
        self.profile: UpdateProfile | None = None
        for alias, source in geometry.aliases.items():
            if worker.raw_model.get_parameter(alias) is not worker.raw_model.get_parameter(source):
                raise ValueError(f"Trainer ties {alias} to {source}, but inference does not")
        self._require_serial_pipeline()
        self.buffer_layout = receive_buffer_layout(geometry)
        sources = copy_sources(geometry, copies, rank=worker.m2n_rank)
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
            for copy, source in zip(copies, sources, strict=True):
                if group_for[copy.source_name] != group:
                    continue
                plans = persistent if copy.is_persistent else regular
                buffer = self.buffers[copy.source_name]
                start = (
                    geometry.replica_rank(worker.m2n_rank) * buffer.numel()
                    if geometry.receive_shards.get(copy.source_name) == 0
                    else 0
                )
                plans[id(copy.destination_module)].append(
                    TensorCopyPlan(copy, replay_source(buffer, source, start), source.replay_ops)
                )
            self.layers.append(worker.build_layer_transfer_plans(reload_layers, regular, persistent))

    def capture(self):
        return self.geometry.plan()

    def parameter_names(self) -> list[str]:
        return [t.name for t in self.geometry.tensors]

    def local_params(self) -> dict[str, LocalParamSpec]:
        return {
            tensor.name: LocalParamSpec(
                base=self.buffers[tensor.name].view(self.geometry.destination(tensor).local_shape),
                pre=self._prepare_receive,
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
        with stage(self.profile, "reload_initialize"):
            initialize_layerwise_reload(self.worker.raw_model)

    def install(self, layer_group_id: int) -> None:
        with torch.cuda.stream(self.stream):
            profile = self.profile
            if profile is None:
                self.worker.replay_layers(self.layers[layer_group_id])
            else:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                with stage(profile, "replay_cpu", layer_group_id):
                    start.record(self.stream)
                    self.worker.replay_layers(self.layers[layer_group_id])
                    end.record(self.stream)
                profile.add_cuda_events("replay_stream", layer_group_id, start, end)
            self._installed.record(self.stream)

    def finish(self) -> None:
        from vllm.model_executor.model_loader.reload.layerwise import finalize_layerwise_reload

        with stage(self.profile, "reload_finalize_cpu"):
            finalize_layerwise_reload(self.worker.raw_model, self.worker.model_runner.model_config)
        with stage(self.profile, "mla_refresh_cpu"):
            update_mla_absorbed_weights(self.worker.raw_model)
        with stage(self.profile, "loader_finish_sync"):
            torch.cuda.synchronize(self.worker.device)
        if self.profile is not None:
            with stage(self.profile, "resolve_cuda_timings"):
                self.profile.resolve_cuda_events()

    def cleanup(self) -> None:
        self.layers.clear()
        self.buffers.clear()
        self.arena = None


class M2NWeightUpdateWorker(ComposedWeightUpdateWorker, Worker):
    _m2n_config: tuple[str, int, int, int, int, str, str, int] | None = None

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
        *,
        control_dir: str,
        inference_replica_count: int = 1,
    ) -> None:
        # One arena requires serial installation; the MX client otherwise defaults to two groups.
        os.environ.setdefault("MX_NCCL_REFIT_PIPELINE_DEPTH", "1")
        GeneratorLoader._require_serial_pipeline()
        if not Path(control_dir).is_absolute():
            raise ValueError("M2N control directory must be an absolute shared path")
        config = (
            host,
            port,
            rank_offset,
            inference_world_size,
            timeout,
            session_id,
            control_dir,
            inference_replica_count,
        )
        if self._m2n_config is not None:
            if self._m2n_config != config:
                raise RuntimeError("Restart inference workers before changing M2N membership")
            return
        if self.parallel_config.pipeline_parallel_size != 1 or self.parallel_config.data_parallel_size != 1:
            raise ValueError("NCCL M2N inference supports tensor/expert parallelism without internal DP or PP")
        width = self.parallel_config.tensor_parallel_size
        if inference_replica_count < 1 or inference_world_size != inference_replica_count * width:
            raise ValueError("M2N inference worker count must equal replica count times tensor parallel size")
        if rank_offset % width or not 0 <= self.rank < width:
            raise ValueError("M2N inference ranks must follow contiguous tensor-parallel replicas")
        self.m2n_rank = rank_offset + self.rank
        if not 0 <= self.m2n_rank < inference_world_size:
            raise ValueError("M2N inference rank is outside the configured worker pool")
        self.m2n_world_size = inference_world_size
        self.m2n_replica_count = inference_replica_count
        self.m2n_server_url = f"{host}:{port}"
        self.m2n_session_id = session_id
        self.m2n_timeout = timeout
        self.m2n_control_dir = Path(control_dir)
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
                    bootstrap = M2NBootstrap(
                        self.m2n_server_url, self.m2n_session_id, "inference", self.m2n_rank, self.m2n_timeout
                    )
                    geometry = bootstrap.source()
                    if geometry.inference_world_size != self.m2n_world_size:
                        raise ValueError("Trainer and inference worker counts disagree")
                    if geometry.inference_replica_count != self.m2n_replica_count:
                        raise ValueError("Trainer and inference replica counts disagree")
                    copies = self.trace_weight_loads(geometry.tensor_table())
                    sources = copy_sources(geometry, copies)
                    candidates = receive_candidates(geometry, copies, sources, self.m2n_rank)
                    geometry = bootstrap.propose(geometry, candidates)
                    loader = GeneratorLoader(self, geometry, copies)
                    if self.m2n_rank == 0:
                        (self.m2n_control_dir / "m2n-receive-geometry.json").write_bytes(msgspec.json.encode(geometry))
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
                version, operation = self.m2n_session.start(
                    weight_version, operation_path=get_step_path(self.m2n_control_dir, weight_version) / OPERATION_FILE
                )
                for group in range(len(self.m2n_session.groups)):
                    with stage(self.m2n_session.profile, "group_issue_wait_install", group):
                        self.m2n_session.client.update_weights(version, group)
                self.m2n_session.finish(version, operation)
                self.m2n_version = weight_version
            except BaseException:
                # A partially installed policy must never be served or retried in place.
                self.m2n_failed = True
                if self.m2n_session is not None:
                    self.m2n_session.finish_profile("failed")
                raise
