from types import SimpleNamespace

import pytest

from prime_rl.transports.weights import base


class StubSender(base.WeightSender):
    def _broadcast(self, model, step, step_dir):
        self.transferred.append(step)


@pytest.fixture
def sender(monkeypatch, tmp_path):
    monkeypatch.setattr(base, "get_world", lambda: SimpleNamespace(is_master=True))
    sender = StubSender(tmp_path, timeout=2)
    sender.transferred = []
    return sender


@pytest.fixture
def clock(monkeypatch):
    state = SimpleNamespace(now=0.0, sleeps=[], on_sleep=lambda: None)

    def sleep(seconds):
        assert seconds > 0
        state.sleeps.append(seconds)
        state.now += seconds
        state.on_sleep()

    monkeypatch.setattr(
        base,
        "time",
        SimpleNamespace(monotonic=lambda: state.now, perf_counter=lambda: state.now, sleep=sleep),
    )
    return state


def test_ready_receiver_does_not_sleep(sender, clock, tmp_path):
    (tmp_path / base.RECEIVER_READY_MARKER).touch()
    sender._wait_for_receiver_ready(tmp_path)
    assert clock.sleeps == []


@pytest.mark.parametrize("arrival", [0.021, 0.099, 0.999, 1.001, 1.2])
def test_receiver_ack_is_observed_without_releasing_early(sender, clock, tmp_path, arrival):
    def deliver_ack():
        if clock.now >= arrival:
            (tmp_path / base.RECEIVER_READY_MARKER).touch()

    clock.on_sleep = deliver_ack
    sender._wait_for_receiver_ready(tmp_path)
    assert clock.now >= arrival
    assert clock.now - arrival <= (0.005 if arrival < 1 else 0.1) + 1e-9
    assert max(clock.sleeps) <= 0.1
    if arrival > 1.1:
        # A long wait falls back instead of maintaining 200 checks/s.
        assert clock.sleeps[-1] == 0.1


def test_missing_receiver_stops_at_deadline(sender, clock, tmp_path):
    sender.timeout = 0.013
    with pytest.raises(TimeoutError, match="No receiver joined"):
        sender._wait_for_receiver_ready(tmp_path)
    assert clock.now == pytest.approx(sender.timeout)
    assert clock.sleeps[-1] == pytest.approx(0.003)


def test_broadcast_waits_for_ack_before_releasing_other_trainers(sender, clock, monkeypatch):
    step = 7
    directory = sender.step_dir(step)
    events = []

    def deliver_ack():
        assert (directory / base.SENDER_READY_MARKER).is_file()
        assert not (directory / base.STARTED_MARKER).exists()
        assert sender.transferred == []
        if clock.now >= 0.021:
            (directory / base.RECEIVER_READY_MARKER).touch()

    def release(key, timeout):
        assert (directory / base.RECEIVER_READY_MARKER).is_file()
        assert (directory / base.STARTED_MARKER).is_file()
        events.append(key)

    clock.on_sleep = deliver_ack
    monkeypatch.setattr(base, "wait_for_master", release)
    sender.broadcast(None, step)
    assert events == ["weight_broadcast/7"]
    assert sender.transferred == [step]
    assert (directory / base.FINISHED_MARKER).is_file()


def test_broadcast_does_not_start_if_receiver_never_acks(sender, clock, monkeypatch):
    def unexpected_release(*args):
        pytest.fail("The master released the trainers without a receiver acknowledgement")

    monkeypatch.setattr(base, "wait_for_master", unexpected_release)
    sender.timeout = 0.013
    with pytest.raises(TimeoutError):
        sender.broadcast(None, 8)
    assert sender.transferred == []
    assert not (sender.step_dir(8) / base.STARTED_MARKER).exists()
    assert not (sender.step_dir(8) / base.FINISHED_MARKER).exists()
