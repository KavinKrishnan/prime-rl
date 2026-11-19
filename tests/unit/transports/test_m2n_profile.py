import json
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


def test_profiling_requires_explicit_opt_in(monkeypatch):
    monkeypatch.delenv("MX_NCCL_REFIT_PROFILE", raising=False)
    assert not profile_enabled()
    monkeypatch.setenv("MX_NCCL_REFIT_PROFILE", "0")
    assert not profile_enabled()
    monkeypatch.setenv("MX_NCCL_REFIT_PROFILE", "1")
    assert profile_enabled()
    with stage(None, "disabled", 0):
        pass
