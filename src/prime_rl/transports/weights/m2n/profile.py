"""Opt-in, buffered timings for one M2N policy update."""

import json
import logging
import os
import socket
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any


def profile_enabled() -> bool:
    return os.environ.get("MX_NCCL_REFIT_PROFILE", "0") == "1"


class UpdateProfile:
    def __init__(
        self,
        *,
        session_id: str,
        worker_id: str,
        role: str,
        rank: int,
        version: str,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.clock = clock
        self.started = clock()
        self.identity = dict(
            session_id=session_id,
            model_name=f"prime-rl-m2n:{session_id}",
            worker_id=worker_id,
            role=role,
            rank=rank,
            version=version,
        )
        self.spans: list[dict[str, Any]] = []
        self._stack: list[int] = []
        self._aggregates: dict[tuple[str, int | None, int | None], dict[str, Any]] = {}
        self._cuda_events: list[tuple[str, int, Any, Any]] = []
        self.cuda_spans: list[dict[str, Any]] = []
        self.counters: dict[str, int] = {}

    @contextmanager
    def span(self, name: str, group_id: int | None = None) -> Iterator[None]:
        span_id = len(self.spans)
        item = dict(
            name=name,
            span_id=span_id,
            parent_span_id=self._stack[-1] if self._stack else None,
            group_id=group_id,
            start_s=self.clock(),
        )
        self.spans.append(item)
        self._stack.append(span_id)
        try:
            yield
        finally:
            item["end_s"] = self.clock()
            item["duration_s"] = item["end_s"] - item["start_s"]
            self._stack.pop()

    def aggregate(self, name: str, group_id: int | None, started: float, ended: float, *, nbytes: int = 0) -> None:
        """Sum disjoint calls; their bounding interval is not a continuous span."""
        parent = self._stack[-1] if self._stack else None
        key = (name, group_id, parent)
        item = self._aggregates.setdefault(
            key,
            dict(name=name, group_id=group_id, parent_span_id=parent, count=0, duration_s=0.0, copied_output_bytes=0),
        )
        item["count"] += 1
        item["duration_s"] += ended - started
        item["copied_output_bytes"] += nbytes

    def add_cuda_events(self, name: str, group_id: int, start: Any, end: Any) -> None:
        self._cuda_events.append((name, group_id, start, end))

    def resolve_cuda_events(self) -> None:
        """Call only after the update's existing device synchronization."""
        for name, group_id, start, end in self._cuda_events:
            self.cuda_spans.append(dict(name=name, group_id=group_id, duration_s=start.elapsed_time(end) / 1000))
        self._cuda_events.clear()

    def record(self, status: str) -> dict[str, Any]:
        ended = self.clock()
        return dict(
            schema_version=1,
            component="primerl",
            profile_enabled=True,
            clock="time.monotonic",
            **self.identity,
            status=status,
            completion_scope="all_participants",
            start_s=self.started,
            end_s=ended,
            duration_s=ended - self.started,
            spans=self.spans,
            aggregated_host_spans=list(self._aggregates.values()),
            cuda_spans=self.cuda_spans,
            cuda_clock="cuda_event_elapsed",
            cuda_timing_scope="replay stream interval; includes dependencies and host submission gaps",
            cuda_event_pairs_pending=len(self._cuda_events),
            counters=self.counters,
            scope="M2N session; excludes bootstrap, trainer pre-broadcast drain and filesystem handshake",
        )

    def emit(self, status: str) -> None:
        try:
            _emit_record(self.record(status))
        except Exception:
            # Failed diagnostics must not replace the update's result or exception.
            pass


def _emit_record(record: dict[str, Any]) -> None:
    payload = json.dumps(record, separators=(",", ":"), allow_nan=False)
    directory = os.environ.get("MX_NCCL_REFIT_PROFILE_DIR")
    if directory:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        # Resolve identity after fork; large records cannot share a logging pipe.
        destination = path / f"{socket.gethostname()}.{os.getpid()}.primerl.log"
        handler = logging.FileHandler(destination, encoding="utf-8")
    else:
        handler = logging.StreamHandler()
    logger = logging.Logger(__name__, level=logging.INFO)
    logger.propagate = False
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    try:
        logger.info("M2N_PROFILE_JSON %s", payload)
    finally:
        handler.close()


def stage(profile: UpdateProfile | None, name: str, group_id: int | None = None):
    return profile.span(name, group_id) if profile is not None else nullcontext()
