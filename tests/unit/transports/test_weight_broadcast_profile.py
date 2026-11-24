import ast
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from prime_rl.transports.weights import base
from prime_rl.transports.weights import profile as timing

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "src/prime_rl/trainer/rl/train.py"


@pytest.fixture
def collector():
    spec = importlib.util.spec_from_file_location(
        "broadcast_collector", ROOT / "tools/collect_weight_broadcast_profile.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def training_broadcast_block(namespace):
    # Execute the actual isolated call site without importing the training stack.
    tree = ast.parse(SOURCE.read_text())
    test = ast.dump(ast.parse("weight_sender is None", mode="eval").body)
    matches = [node for node in ast.walk(tree) if isinstance(node, ast.If) and ast.dump(node.test) == test]
    assert len(matches) == 1
    parents = [
        node for node in ast.walk(tree) if isinstance(getattr(node, "body", None), list) and matches[0] in node.body
    ]
    assert len(parents) == 1
    statements = parents[0].body
    first = next(
        index
        for index, node in enumerate(statements)
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "preparation" for t in node.targets)
    )
    body = copy.deepcopy(statements[first : statements.index(matches[0])]) + copy.deepcopy(matches[0].orelse)
    body.append(ast.Return(value=ast.Name(id="broadcast_weights_time", ctx=ast.Load())))
    function = ast.FunctionDef(
        name="run_broadcast",
        args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=body,
        decorator_list=[],
    )
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    exec(compile(module, str(SOURCE), "exec"), namespace)
    return namespace["run_broadcast"]


def execute_update(
    monkeypatch,
    directory,
    *,
    rank=0,
    version=1,
    enabled=True,
    failure=None,
    failure_stage="transport",
    transport="nccl_m2n",
):
    events, clock = [], [100.0]
    world = SimpleNamespace(rank=rank, is_master=rank == 0)
    monkeypatch.setattr(base, "get_world", lambda: world)
    monkeypatch.setattr(timing.time, "perf_counter", lambda: clock[0])
    monkeypatch.setenv("PRIMERL_WEIGHT_BROADCAST_PROFILE", "1" if enabled else "0")
    monkeypatch.setenv("PRIMERL_WEIGHT_BROADCAST_PROFILE_DIR", str(directory / "profiles"))

    def action(name):
        events.append(name)
        clock[0] += 0.125
        if failure is not None and name == failure_stage:
            raise failure

    def wait_master(key, timeout):
        assert key == f"weight_broadcast/{version}" and timeout == 10
        action("store_wait")

    monkeypatch.setattr(base, "wait_for_master", wait_master)

    class Sender(base.WeightSender):
        def _broadcast(self, model, step, step_dir):
            assert model is expected_model and step == version
            if rank == 0:
                assert (step_dir / base.STARTED_MARKER).exists()
            action("transport")

        def _wait_for_receiver_ready(self, step_dir):
            assert (step_dir / base.SENDER_READY_MARKER).exists()
            action("receiver_ack")

        def _clean(self, step):
            assert step == version and (self.step_dir(step) / base.FINISHED_MARKER).exists()
            action("cleanup")

    sender = Sender(directory, timeout=10)
    expected_model = object()
    namespace = dict(
        time=timing.time,
        torch=SimpleNamespace(
            cuda=SimpleNamespace(synchronize=lambda: action("cuda_drain"), empty_cache=lambda: action("cache_release"))
        ),
        weight_sender=sender,
        config=SimpleNamespace(output_dir=directory, weight_broadcast=SimpleNamespace(type=transport)),
        world=world,
        progress=SimpleNamespace(step=version),
        model=expected_model,
        broadcast_profile=timing.broadcast_profile,
        broadcast_stage=timing.broadcast_stage,
        pre_broadcast_spans=timing.pre_broadcast_spans,
        pre_broadcast_stage=timing.pre_broadcast_stage,
        optimizer=SimpleNamespace(
            step=lambda: action("optimizer.step"),
            zero_grad=lambda: action("optimizer.zero_grad"),
            param_groups=[{"lr": 0.01}],
        ),
        scheduler=SimpleNamespace(step=lambda: action("scheduler.step")),
        forward_backward_start_time=clock[0],
    )
    return training_broadcast_block(namespace), events


def records(directory):
    return [
        json.loads(line.removeprefix(timing.MARKER + " "))
        for path in (directory / "profiles").glob("*.broadcast.log")
        for line in path.read_text().splitlines()
    ]


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("transport", ["nccl_m2n", "nixl"])
def test_actual_broadcast_call_order_and_elapsed_are_unchanged(monkeypatch, tmp_path, collector, rank, transport):
    expected = ["optimizer.step", "optimizer.zero_grad", "scheduler.step", "cuda_drain", "cache_release"]
    if rank == 0:
        expected.append("receiver_ack")
    expected.extend(["store_wait", "transport"])
    if rank == 0:
        expected.append("cleanup")
    results = []
    for enabled in (False, True):
        directory = tmp_path / str(enabled)
        run, events = execute_update(monkeypatch, directory, rank=rank, enabled=enabled, transport=transport)
        elapsed = run()
        assert events == expected
        results.append(elapsed)
        if enabled:
            [record] = records(directory)
            assert record["duration_s"] == elapsed
            assert record["end_s"] == record["start_s"] + elapsed
            assert record["broadcast_entry_s"] == record["start_s"] == 100.375
            assert [span["name"] for span in record["pre_broadcast_spans"]] == collector.PRE_BROADCAST
            assert sum(span["duration_s"] for span in record["pre_broadcast_spans"]) == 0.375
            collector.validate_record(record, 2, {1}, transport, directory.name)
        else:
            assert not (directory / "profiles").exists()
    assert results[0] == results[1] == (len(expected) - 3) * 0.125


@pytest.mark.parametrize("failure_stage", ["optimizer.step", "optimizer.zero_grad", "scheduler.step"])
def test_pre_broadcast_failure_never_enters_broadcast(monkeypatch, tmp_path, failure_stage):
    failure = RuntimeError("original optimizer failure")
    run, events = execute_update(monkeypatch, tmp_path, failure=failure, failure_stage=failure_stage)
    with pytest.raises(RuntimeError) as raised:
        run()
    assert raised.value is failure and events[-1] == failure_stage
    assert "cuda_drain" not in events and not records(tmp_path)


def test_process_metadata_sampled_once_after_timer(monkeypatch, tmp_path):
    timing.process_metadata.cache_clear()
    calls = []
    monkeypatch.setattr(timing.os, "sched_getaffinity", lambda _: calls.append("affinity") or {3, 1})
    for version in (1, 2):
        run, events = execute_update(monkeypatch, tmp_path, version=version)
        assert not calls if version == 1 else calls == ["affinity"]
        assert run() == 0.75
        assert events[-1] == "cleanup" and calls == ["affinity"]
    assert all(record["process_metadata"]["cpu_affinity"] == [1, 3] for record in records(tmp_path))
    timing.process_metadata.cache_clear()


def test_elapsed_expression_stays_at_original_boundary():
    tree = ast.parse(SOURCE.read_text())
    assignments = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "broadcast_weights_time" for target in node.targets)
    ]
    expressions = [ast.dump(node.value) for node in assignments]
    assert ast.dump(ast.parse("time.perf_counter() - broadcast_weights_start_time", mode="eval").body) in expressions


def test_profile_output_occurs_after_elapsed_capture(monkeypatch, tmp_path):
    run, events = execute_update(monkeypatch, tmp_path)
    original = timing.BroadcastProfile.emit

    def emit(profile, status):
        assert events[-1] == "cleanup"
        assert profile.duration == 0.75
        events.append("emit")
        original(profile, status)

    monkeypatch.setattr(timing.BroadcastProfile, "emit", emit)
    assert run() == 0.75
    assert events[-1] == "emit"


def test_default_is_off_and_does_not_create_output(monkeypatch, tmp_path):
    monkeypatch.delenv("PRIMERL_WEIGHT_BROADCAST_PROFILE", raising=False)
    with timing.broadcast_profile(
        run_id="run", transport="nixl", rank=0, version=1, started=0, output_dir=tmp_path
    ) as p:
        assert p is None
        with timing.broadcast_stage("disabled"):
            pass
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("failure_stage", ["cuda_drain", "cache_release", "receiver_ack", "store_wait", "transport"])
def test_failed_action_closes_spans_and_preserves_original_exception(monkeypatch, tmp_path, failure_stage):
    failure = RuntimeError("original failure")
    run, events = execute_update(monkeypatch, tmp_path, failure=failure, failure_stage=failure_stage)
    with pytest.raises(RuntimeError) as raised:
        run()
    assert raised.value is failure
    assert events[-1] == failure_stage and "cleanup" not in events
    [record] = records(tmp_path)
    assert record["status"] == "failed"
    assert all("end_s" in span for span in record["spans"])
    assert timing._current.get() is None


@pytest.mark.parametrize("failed_update", [False, True])
def test_failed_diagnostic_write_cannot_replace_update_result(monkeypatch, tmp_path, failed_update):
    failure = RuntimeError("original failure") if failed_update else None
    run, _ = execute_update(monkeypatch, tmp_path, failure=failure)
    # A regular file cannot become the diagnostic output directory.
    (tmp_path / "profiles").write_text("blocked")
    if failure:
        with pytest.raises(RuntimeError) as raised:
            run()
        assert raised.value is failure
    else:
        assert run() == 0.75
    assert timing._current.get() is None


def test_nested_recorder_restores_outer_context_after_exception(monkeypatch, tmp_path):
    monkeypatch.setenv("PRIMERL_WEIGHT_BROADCAST_PROFILE", "1")
    monkeypatch.setattr(timing.BroadcastProfile, "emit", lambda *_: None)
    args = dict(run_id="run", transport="nixl", rank=0, started=timing.time.perf_counter(), output_dir=tmp_path)
    with timing.broadcast_profile(version=1, **args) as outer:
        with timing.broadcast_stage("outer"):
            with pytest.raises(ValueError):
                with timing.broadcast_profile(version=2, **args):
                    raise ValueError("inner")
            assert timing._current.get() is outer
            with timing.broadcast_stage("restored"):
                pass
    assert outer.spans[1]["parent_span_id"] == 0
    assert timing._current.get() is None


@pytest.fixture
def complete_cohort(monkeypatch, tmp_path):
    directory = tmp_path / "run"
    for rank in range(2):
        for version in (1, 2):
            run, _ = execute_update(monkeypatch, directory, rank=rank, version=version)
            run()
    return directory, records(directory)


def collect_records(collector, tmp_path, rows):
    logs = tmp_path / "input"
    logs.mkdir()
    path = logs / "fixture.broadcast.log"
    path.write_text("".join(timing.MARKER + " " + json.dumps(row) + "\n" for row in rows))
    return collector.collect(
        logs,
        tmp_path / "output",
        ranks=2,
        expected_versions={1, 2},
        warm_versions={2},
        transport="nccl_m2n",
        run_id="run",
    )


def test_collector_accepts_complete_cohort_and_separates_rank0(collector, complete_cohort, tmp_path):
    _, rows = complete_cohort
    result = collect_records(collector, tmp_path, rows)
    assert result["status"] == "PASS" and result["records"] == 4
    assert result["warm_versions"] == [2]
    summary = (tmp_path / "output/per-update.csv").read_text()
    assert "integration.trainer_rank0_broadcast,1,0.75" in summary
    assert "integration.trainer_broadcast,2,0.5" in summary


def test_collector_handles_full_trainer_cohort(collector, complete_cohort, tmp_path):
    _, prototypes = complete_cohort
    logs = tmp_path / "full-cohort"
    logs.mkdir()
    for rank in range(256):
        prototype = next(row for row in prototypes if row["rank"] == min(rank, 1))
        rows = []
        for version in range(1, 14):
            row = copy.deepcopy(prototype)
            row.update(rank=rank, version=version, hostname=f"host-{rank // 8}", pid=rank + 100)
            row["process_metadata"]["pid"] = row["pid"]
            rows.append(timing.MARKER + " " + json.dumps(row) + "\n")
        (logs / f"{rank}.broadcast.log").write_text("".join(rows))
    result = collector.collect(
        logs,
        tmp_path / "full-summary",
        ranks=256,
        expected_versions=set(range(1, 14)),
        warm_versions=set(range(4, 14)),
        transport="nccl_m2n",
        run_id="run",
    )
    assert result["records"] == 3328 and len(result["inputs"]) == 256
    assert len(result["warm_versions"]) == 10


@pytest.mark.parametrize(
    "case",
    [
        "missing_rank",
        "missing_update",
        "duplicate",
        "worker_change",
        "wrong_run",
        "wrong_transport",
        "failed",
        "nan",
        "negative",
        "duration_mismatch",
        "missing_stage",
        "wrong_parent",
        "overlap",
        "reordered",
        "unexpected_version",
        "unexpected_rank",
        "wrong_clock",
        "missing_pre_stage",
        "pre_overlap",
        "pre_after_entry",
        "bad_cpu_metadata",
        "bad_entry",
    ],
)
def test_collector_rejects_incomplete_or_malformed_evidence(collector, complete_cohort, tmp_path, case):
    _, rows = complete_cohort
    record = rows[0]
    if case == "missing_pre_stage":
        record["pre_broadcast_spans"].pop()
    elif case == "pre_overlap":
        record["pre_broadcast_spans"][1] = copy.deepcopy(record["pre_broadcast_spans"][0])
        record["pre_broadcast_spans"][1]["name"] = "optimizer.zero_grad"
    elif case == "pre_after_entry":
        span = record["pre_broadcast_spans"][-1]
        span["end_s"] = record["start_s"] + 1
        span["duration_s"] = span["end_s"] - span["start_s"]
    elif case == "bad_cpu_metadata":
        record["process_metadata"]["torch_num_threads"] = 0
    elif case == "bad_entry":
        record["broadcast_entry_s"] += 1
    elif case == "missing_rank":
        rows = [row for row in rows if row["rank"] == 0]
    elif case == "missing_update":
        rows = [row for row in rows if row["version"] == 1]
    elif case == "duplicate":
        rows.append(copy.deepcopy(record))
    elif case == "worker_change":
        record["pid"] += 1
    elif case == "wrong_run":
        record["run_id"] = "other"
    elif case == "wrong_transport":
        record["transport"] = "nixl"
    elif case == "failed":
        record["status"] = "failed"
    elif case == "nan":
        record["spans"][0]["duration_s"] = float("nan")
    elif case == "negative":
        record["spans"][0]["duration_s"] = -1
    elif case == "duration_mismatch":
        record["duration_s"] += 1
    elif case == "missing_stage":
        record["spans"].pop()
    elif case == "wrong_parent":
        record["spans"][0]["parent_span_id"] = 0
    elif case == "overlap":
        record["spans"][1]["start_s"] = record["spans"][0]["start_s"]
        record["spans"][1]["duration_s"] = record["spans"][1]["end_s"] - record["spans"][1]["start_s"]
    elif case == "reordered":
        record["spans"][0]["name"], record["spans"][1]["name"] = record["spans"][1]["name"], record["spans"][0]["name"]
    elif case == "unexpected_version":
        record["version"] = 9
    elif case == "unexpected_rank":
        record["rank"] = 2
    elif case == "wrong_clock":
        record["clock"] = "wall"
    with pytest.raises(ValueError):
        collect_records(collector, tmp_path, rows)
    assert not (tmp_path / "output").exists()


def test_collector_rejects_partial_final_line(collector, complete_cohort, tmp_path):
    _, rows = complete_cohort
    logs = tmp_path / "partial"
    logs.mkdir()
    (logs / "fixture.broadcast.log").write_text(timing.MARKER + " " + json.dumps(rows[0]))
    with pytest.raises(ValueError, match="partial final record"):
        collector.collect(
            logs,
            tmp_path / "output",
            ranks=2,
            expected_versions={1, 2},
            warm_versions={2},
            transport="nccl_m2n",
            run_id="run",
        )
