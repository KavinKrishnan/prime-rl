import json
import logging
import multiprocessing
import os
import socket
from types import SimpleNamespace

import pytest

from prime_rl.transports.weights.m2n.profile import UpdateProfile, profile_enabled, stage


def test_profile_preserves_nested_intervals_and_group_aggregates():
    ticks = iter([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    profile = UpdateProfile(
        session_id="run", worker_id="trainer:0", role="trainer", rank=0, version="4", clock=lambda: next(ticks)
    )
    with profile.span("group_publish", 7):
        with profile.span("source_prepare", 7):
            profile.aggregate("source_stage_cpu", 7, 3.1, 3.2, nbytes=16)
            profile.aggregate("source_stage_cpu", 7, 3.5, 3.7, nbytes=8)
    record = json.loads(json.dumps(profile.record("completed"), allow_nan=False))
    assert record["schema_version"] == 1
    assert record["version"] == "4"
    assert record["model_name"] == "prime-rl-m2n:run"
    assert record["completion_scope"] == "all_participants"
    assert record["profile_enabled"] is True
    assert record["duration_s"] == 5
    assert record["spans"][0] == {
        "name": "group_publish",
        "span_id": 0,
        "parent_span_id": None,
        "group_id": 7,
        "start_s": 2,
        "end_s": 5,
        "duration_s": 3,
    }
    assert record["spans"][1]["parent_span_id"] == 0
    aggregate = record["aggregated_host_spans"][0]
    assert aggregate["parent_span_id"] == 1
    assert aggregate["count"] == 2
    assert aggregate["copied_output_bytes"] == 24
    assert aggregate["duration_s"] == pytest.approx(0.3)


def test_cuda_events_are_resolved_only_when_explicitly_requested():
    reads = []
    end = object()
    start = SimpleNamespace(elapsed_time=lambda other: reads.append(other) or 12.5)
    profile = UpdateProfile(session_id="run", worker_id="generator:2", role="generator", rank=2, version="9")
    profile.add_cuda_events("replay_stream", 3, start, end)
    pending = profile.record("failed")
    assert reads == []
    assert pending["cuda_event_pairs_pending"] == 1
    assert pending["cuda_spans"] == []
    profile.resolve_cuda_events()
    assert reads == [end]
    assert profile.record("completed")["cuda_event_pairs_pending"] == 0
    assert profile.cuda_spans == [{"name": "replay_stream", "group_id": 3, "duration_s": 0.0125}]
    profile.resolve_cuda_events()
    assert reads == [end]


def test_failed_span_closes_without_swallowing_error():
    profile = UpdateProfile(session_id="run", worker_id="generator:0", role="generator", rank=0, version="1")
    with pytest.raises(ValueError, match="failed"):
        with profile.span("replay_cpu", 2):
            raise ValueError("failed")
    with profile.span("cleanup"):
        pass
    record = profile.record("failed")
    assert record["spans"][0]["duration_s"] >= 0
    assert record["spans"][1]["parent_span_id"] is None


def test_profiling_requires_explicit_opt_in(monkeypatch, tmp_path):
    directory = tmp_path / "disabled-profiles"
    monkeypatch.setenv("MX_NCCL_REFIT_PROFILE_DIR", str(directory))
    monkeypatch.delenv("MX_NCCL_REFIT_PROFILE", raising=False)
    assert not profile_enabled()
    monkeypatch.setenv("MX_NCCL_REFIT_PROFILE", "0")
    assert not profile_enabled()
    monkeypatch.setenv("MX_NCCL_REFIT_PROFILE", "1")
    assert profile_enabled()
    with stage(None, "disabled", 0):
        pass
    assert not directory.exists()


def test_profile_emits_once_to_file_without_framework_logging(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("MX_NCCL_REFIT_PROFILE_DIR", str(tmp_path / "profiles"))
    root = logging.getLogger()
    monkeypatch.setattr(root, "level", logging.WARNING)
    original_handlers = list(root.handlers)
    for version in ("0", "1"):
        profile = UpdateProfile(session_id="run", worker_id="trainer:0", role="trainer", rank=0, version=version)
        profile.emit("completed")
    [path] = (tmp_path / "profiles").glob("*.log")
    assert path.name == f"{socket.gethostname()}.{os.getpid()}.primerl.log"
    records = [json.loads(line.split("M2N_PROFILE_JSON ", 1)[1]) for line in path.read_text().splitlines()]
    assert [record["version"] for record in records] == ["0", "1"]
    captured = capsys.readouterr()
    assert not captured.out and not captured.err
    assert root.handlers == original_handlers and root.level == logging.WARNING


def _emit_large_process_record(rank):
    profile = UpdateProfile(session_id="run", worker_id=f"generator:{rank}", role="generator", rank=rank, version="0")
    for group in range(4096):
        with profile.span("replay_cpu", group):
            pass
    profile.emit("completed")


def test_large_profiles_use_post_fork_process_files(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("MX_NCCL_REFIT_PROFILE_DIR", str(tmp_path))
    context = multiprocessing.get_context("fork")
    processes = [context.Process(target=_emit_large_process_record, args=(rank,)) for rank in range(4)]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=15)
            assert process.exitcode == 0
        paths = sorted(tmp_path.glob("*.log"))
        assert {path.name for path in paths} == {
            f"{socket.gethostname()}.{process.pid}.primerl.log" for process in processes
        }
        seen = set()
        for path in paths:
            assert path.stat().st_size > 512 * 1024
            [line] = path.read_text().splitlines()
            record = json.loads(line.split("M2N_PROFILE_JSON ", 1)[1])
            assert len(record["spans"]) == 4096
            seen.add(record["rank"])
        assert seen == set(range(4))
        captured = capsys.readouterr()
        assert not captured.out and not captured.err
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            if process.pid is not None:
                process.join(timeout=5)


def test_stderr_fallback_and_sink_failure_preserve_update(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("MX_NCCL_REFIT_PROFILE_DIR", raising=False)
    profile = UpdateProfile(session_id="run", worker_id="trainer:0", role="trainer", rank=0, version="0")
    profile.emit("completed")
    captured = capsys.readouterr()
    assert not captured.out and captured.err.count("M2N_PROFILE_JSON ") == 1
    blocked = tmp_path / "file"
    blocked.write_text("not a directory")
    monkeypatch.setenv("MX_NCCL_REFIT_PROFILE_DIR", str(blocked))
    profile.emit("failed")
    assert blocked.read_text() == "not a directory"
