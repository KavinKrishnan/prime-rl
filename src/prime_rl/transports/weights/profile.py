"""Opt-in host timings for the framework's existing weight broadcast calls."""

import json
import os
import socket
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import Any

MARKER = "WEIGHT_BROADCAST_PROFILE_JSON"


@lru_cache(maxsize=1)
def process_metadata(pid: int) -> dict[str, Any]:
    """Sample process settings once, after the first measured broadcast."""
    import torch

    return dict(
        pid=pid,
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        torch_num_threads=torch.get_num_threads(),
        torch_num_interop_threads=torch.get_num_interop_threads(),
        thread_environment={
            name: os.environ.get(name)
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "SLURM_CPUS_PER_TASK")
        },
        sampled_once_after_broadcast=True,
    )


def pre_broadcast_spans(enabled: bool) -> list[dict[str, Any]] | None:
    return [] if enabled and os.environ.get("PRIMERL_WEIGHT_BROADCAST_PROFILE", "0") == "1" else None


@contextmanager
def pre_broadcast_stage(spans: list[dict[str, Any]] | None, name: str) -> Iterator[None]:
    if spans is None:
        yield
        return
    item = dict(name=name, start_s=time.perf_counter())
    spans.append(item)
    try:
        yield
    finally:
        item["end_s"] = time.perf_counter()
        item["duration_s"] = item["end_s"] - item["start_s"]


class BroadcastProfile:
    def __init__(
        self, *, run_id: str, transport: str, rank: int, version: int, started: float, directory: Path, preparation=None
    ):
        self.identity = dict(run_id=run_id, transport=transport, role="trainer", rank=rank, version=version)
        self.started = started
        self.directory = directory
        self.duration: float | None = None
        self.spans: list[dict[str, Any]] = []
        self.stack: list[int] = []
        self.preparation = preparation or []

    @contextmanager
    def span(self, name: str) -> Iterator[None]:
        span_id = len(self.spans)
        item = dict(
            name=name,
            span_id=span_id,
            parent_span_id=self.stack[-1] if self.stack else None,
            start_s=time.perf_counter(),
        )
        self.spans.append(item)
        self.stack.append(span_id)
        try:
            yield
        finally:
            item["end_s"] = time.perf_counter()
            item["duration_s"] = item["end_s"] - item["start_s"]
            self.stack.pop()

    def finish(self, duration: float) -> None:
        """Use the framework's existing elapsed value, before diagnostic output."""
        self.duration = duration

    def emit(self, status: str) -> None:
        try:
            duration = self.duration if self.duration is not None else time.perf_counter() - self.started
            record = dict(
                schema_version=2,
                component="integration.trainer_broadcast",
                **self.identity,
                hostname=socket.gethostname(),
                pid=os.getpid(),
                clock="time.perf_counter",
                status=status,
                start_s=self.started,
                broadcast_entry_s=self.started,
                end_s=self.started + duration,
                duration_s=duration,
                spans=self.spans,
                pre_broadcast_spans=self.preparation,
                process_metadata=process_metadata(os.getpid()),
                scope="Local trainer broadcast, including existing CUDA drain, cache release and sender handshake",
            )
            payload = json.dumps(record, separators=(",", ":"), allow_nan=False)
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory / f"{record['hostname']}.{record['pid']}.broadcast.log"
            with path.open("a", encoding="utf-8") as handle:
                handle.write(f"{MARKER} {payload}\n")
        except Exception:
            # Diagnostics must not replace the broadcast's result or exception.
            # The collector rejects a run with missing or incomplete records.
            pass


_current: ContextVar[BroadcastProfile | None] = ContextVar("weight_broadcast_profile", default=None)


@contextmanager
def broadcast_profile(
    *, run_id: str, transport: str, rank: int, version: int, started: float, output_dir: Path, preparation=None
) -> Iterator[BroadcastProfile | None]:
    if os.environ.get("PRIMERL_WEIGHT_BROADCAST_PROFILE", "0") != "1":
        yield None
        return
    directory = Path(os.environ.get("PRIMERL_WEIGHT_BROADCAST_PROFILE_DIR", output_dir / "logs/framework-profile"))
    profile = BroadcastProfile(
        run_id=run_id,
        transport=transport,
        rank=rank,
        version=version,
        started=started,
        directory=directory,
        preparation=preparation,
    )
    token = _current.set(profile)
    status = "failed"
    try:
        yield profile
        status = "completed"
    finally:
        _current.reset(token)
        profile.emit(status)


def broadcast_stage(name: str):
    profile = _current.get()
    return profile.span(name) if profile is not None else nullcontext()
