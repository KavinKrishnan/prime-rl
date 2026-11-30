import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from verifiers.v1.configs.client import EvalClientConfig

from prime_rl.configs.shared import ClientConfig
from prime_rl.orchestrator.clients import (
    AdminPlane,
    _is_retryable_lora_error,
    _pause_engines,
    check_health,
    load_lora_adapter,
    setup_client,
)


def test_is_retryable_lora_error_returns_true_for_404():
    response = MagicMock()
    response.status_code = 404
    error = httpx.HTTPStatusError("Not found", request=MagicMock(), response=response)
    assert _is_retryable_lora_error(error) is True


def test_is_retryable_lora_error_returns_true_for_500():
    response = MagicMock()
    response.status_code = 500
    error = httpx.HTTPStatusError("Server error", request=MagicMock(), response=response)
    assert _is_retryable_lora_error(error) is True


def test_is_retryable_lora_error_returns_false_for_400():
    response = MagicMock()
    response.status_code = 400
    error = httpx.HTTPStatusError("Bad request", request=MagicMock(), response=response)
    assert _is_retryable_lora_error(error) is False


def test_is_retryable_lora_error_returns_false_for_non_http_error():
    assert _is_retryable_lora_error(ValueError("some error")) is False


def test_load_lora_adapter_succeeds_on_first_attempt():
    mock_client = AsyncMock()
    admin_plane = MagicMock(clients=[mock_client])
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_client.post.return_value = mock_response

    asyncio.run(load_lora_adapter(admin_plane, "test-lora", Path("/test/path"), 3))

    mock_client.post.assert_called_once_with(
        "/load_lora_adapter",
        json={"lora_name": "test-lora", "lora_path": "/test/path"},
        params={"weight_version": 3},
        timeout=httpx.Timeout(connect=10.0, read=30.0, write=60.0, pool=10.0),
    )


def test_admin_plane_initializes_nccl():
    admin_plane = AdminPlane(ClientConfig())
    client = AsyncMock()
    response = MagicMock()
    response.raise_for_status.return_value = None
    client.post.return_value = response
    admin_plane.clients = [client]

    asyncio.run(
        admin_plane.initialize_nccl(
            host="trainer",
            port=29501,
            timeout=1200,
            inference_world_size=1,
        )
    )

    client.post.assert_awaited_once_with(
        "/init_broadcaster",
        json={
            "host": "trainer",
            "port": 29501,
            "rank_offset": 0,
            "inference_world_size": 1,
            "timeout": 1200,
        },
    )
    asyncio.run(admin_plane.aclose())


@pytest.mark.parametrize("replicas", [1, 2, 4])
def test_model_express_initialization_assigns_contiguous_replica_ranks(replicas):
    from prime_rl.orchestrator.clients import init_model_express_broadcast

    async def run():
        import json

        requests = {}

        def handle(request):
            requests[request.url.host] = json.loads(request.content)
            return httpx.Response(200, json={})

        admin = AdminPlane(ClientConfig())
        await admin.aclose()
        admin.clients = [
            httpx.AsyncClient(base_url=f"http://replica-{index}", transport=httpx.MockTransport(handle))
            for index in range(replicas)
        ]
        try:
            await init_model_express_broadcast(
                admin, "mx", 8001, 30, replicas * 4, "run", control_dir="/shared/run", inference_replica_count=replicas
            )
            assert requests == {
                f"replica-{index}": {
                    "host": "mx",
                    "port": 8001,
                    "timeout": 30,
                    "session_id": "run",
                    "rank_offset": index * 4,
                    "inference_world_size": replicas * 4,
                    "inference_replica_count": replicas,
                    "control_dir": "/shared/run",
                }
                for index in range(replicas)
            }
            requests.clear()
            with pytest.raises(ValueError, match="one admin server"):
                await init_model_express_broadcast(
                    admin, "mx", 8001, 30, replicas * 4, "run", inference_replica_count=replicas + 1
                )
            assert not requests
        finally:
            await admin.aclose()

    asyncio.run(run())


def test_pause_engines_pauses_prefill_before_decode():
    events = []

    def engine(name):
        async def post(path, **kwargs):
            events.append(f"{name} start")
            await asyncio.sleep(0.01 if name == "prefill" else 0)
            events.append(f"{name} done")
            return MagicMock()

        return MagicMock(post=post)

    asyncio.run(_pause_engines([engine("decode"), engine("prefill")], step=1, roles=["decode", "prefill"]))

    assert events == ["prefill start", "prefill done", "decode start", "decode done"]


def test_setup_client_creates_renderer_client():
    from renderers import Qwen3VLRendererConfig

    client_config = ClientConfig(
        base_url="http://worker-a:8000/v1",
        api_key_var="PRIME_API_KEY",
        headers={"X-Test": "test"},
        headers_from_env={"X-Token": "PROVIDER_TOKEN"},
        timeout={"read": 12},
    )

    renderer_settings = Qwen3VLRendererConfig()
    client = setup_client(
        client_config,
        client_type="renderer",
        renderer_config=renderer_settings,
    )

    assert client.type == "train"
    assert client.renderer == renderer_settings
    assert client.renderer_model_name is None
    assert client.base_url == "http://worker-a:8000/v1"
    assert "X-data-parallel-rank" not in client.headers
    assert client.headers["X-Test"] == "test"
    assert client.headers_from_env == {"X-Token": "PROVIDER_TOKEN"}
    assert client.timeout.read == 12


def test_check_health_retries_non_success_status():
    client = AsyncMock()
    unavailable = httpx.Response(503, request=httpx.Request("GET", "http://worker/health"))
    healthy = httpx.Response(200, request=httpx.Request("GET", "http://worker/health"))
    client.get.side_effect = [unavailable, healthy]
    client.base_url = httpx.URL("http://worker")

    with patch("prime_rl.orchestrator.clients.asyncio.sleep", new=AsyncMock()):
        asyncio.run(check_health([client], interval=1, timeout=2))

    assert client.get.await_count == 2


def test_setup_client_assigns_renderer_model_name():
    from renderers import Qwen3VLRendererConfig

    client_config = ClientConfig(
        base_url="http://worker-a:8000/v1",
        api_key_var="PRIME_API_KEY",
    )

    client = setup_client(
        client_config,
        client_type="renderer",
        renderer_config=Qwen3VLRendererConfig(),
        renderer_model_name="Qwen/Qwen3-VL-4B-Instruct",
    )

    assert client.renderer_model_name == "Qwen/Qwen3-VL-4B-Instruct"


def test_setup_client_preserves_chat_client_defaults():
    client_config = ClientConfig(
        base_url="http://worker-a:8000/v1",
        api_key_var="PRIME_API_KEY",
    )

    client = setup_client(client_config)

    assert client == EvalClientConfig(
        api_key_var="PRIME_API_KEY",
        base_url="http://worker-a:8000/v1",
        headers={},
    )


@pytest.mark.parametrize("transport", ["nixl", "nccl_m2n"])
@pytest.mark.parametrize("failed", [False, True])
def test_refit_only_resumes_after_success(transport, failed):
    import json

    import httpx

    calls = []

    def handle(request):
        calls.append(request.url.path)
        if request.url.path == "/pause":
            assert dict(request.url.params) == {"mode": "keep", "clear_cache": "false"}
        if request.url.path == "/update_weights":
            assert json.loads(request.content)["weight_version"] == 17
            if failed:
                return httpx.Response(400, json={"error": "incomplete transfer"})
        return httpx.Response(200, json={})

    async def run():
        admin = AdminPlane(ClientConfig())
        await admin.aclose()
        admin.clients = [httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handle))]
        try:
            if failed:
                with pytest.raises(httpx.HTTPStatusError):
                    await admin.update_weights(
                        None, transport=transport, step=17, on_paused=lambda: calls.append("ack")
                    )
                first_attempt = list(calls)
                with pytest.raises(RuntimeError, match="restart the inference engines"):
                    await admin.update_weights(None, transport=transport, step=18)
                assert calls == first_attempt
                assert admin.update_times == {}
                assert admin.update_lifecycle_s is None
            else:
                await admin.update_weights(None, transport=transport, step=17, on_paused=lambda: calls.append("ack"))
        finally:
            await admin.aclose()

    asyncio.run(run())
    assert calls == ["/pause", "ack", "/update_weights"] + ([] if failed else ["/resume"])


@pytest.mark.parametrize("version", [0, 17], ids=["startup", "warm"])
@pytest.mark.parametrize("outcome", ["success", "pause-failed", "update-failed", "cancel-pause", "cancel-update"])
def test_m2n_preserves_pause_gate_and_policy_commit(tmp_path, version, outcome):
    import json

    from prime_rl.configs.shared import M2NWeightBroadcastConfig
    from prime_rl.orchestrator.types import Policy
    from prime_rl.orchestrator.watcher import WeightWatcher
    from prime_rl.transports.weights.base import RECEIVER_READY_MARKER, SENDER_READY_MARKER
    from prime_rl.transports.weights.m2n.transport import M2NWeightReceiver

    async def run():
        entered, release = asyncio.Event(), asyncio.Event()
        paused, updated, resumed = set(), set(), set()
        block_path = "/update_weights" if outcome == "cancel-update" else "/pause"
        policy = Policy(version=version - 1)

        async def handle(request):
            engine, path = request.url.host, request.url.path
            assert policy.version == version - 1
            if path == "/pause":
                assert dict(request.url.params) == {"mode": "keep", "clear_cache": "false"}
                assert not ready.exists()
            elif path == "/update_weights":
                assert len(paused) == 2
                assert ready.exists()
                assert json.loads(request.content) == {
                    "weight_dir": None,
                    "weight_version": version,
                    "transport": "nccl_m2n",
                }
            elif path == "/resume":
                assert len(updated) == 2
                resumed.add(engine)
                return httpx.Response(200, json={})
            else:
                pytest.fail(f"Unexpected endpoint {path}")

            if engine == "engine-b" and path == block_path:
                entered.set()
                await release.wait()
            if engine == "engine-b" and (
                (path == "/pause" and outcome == "pause-failed")
                or (path == "/update_weights" and outcome == "update-failed")
            ):
                return httpx.Response(400, json={"error": "cannot complete update"})
            (paused if path == "/pause" else updated).add(engine)
            return httpx.Response(200, json={})

        admin = AdminPlane(ClientConfig())
        await admin.aclose()
        admin.clients = [
            httpx.AsyncClient(base_url=f"http://{name}", transport=httpx.MockTransport(handle))
            for name in ("engine-a", "engine-b")
        ]
        config = M2NWeightBroadcastConfig(session_id="test-session", inference_world_size=2)
        receiver = M2NWeightReceiver(tmp_path, config, admin, "test-model")
        directory = receiver.step_dir(version)
        directory.mkdir(parents=True)
        (directory / SENDER_READY_MARKER).touch()
        ready = directory / RECEIVER_READY_MARKER
        watcher = WeightWatcher(receiver, policy=policy, observers=[], ckpt_step=version - 1)
        operation = watcher.sync_startup(version, timeout=1) if version == 0 else watcher.apply_policy_update(version)
        task = asyncio.create_task(operation)
        try:
            await asyncio.wait_for(entered.wait(), timeout=1)
            assert ready.exists() is (block_path == "/update_weights")
            assert not resumed
            if outcome.startswith("cancel-"):
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                release.set()
                if outcome == "success":
                    await asyncio.wait_for(task, timeout=1)
                else:
                    with pytest.raises(httpx.HTTPStatusError):
                        await asyncio.wait_for(task, timeout=1)

            if outcome == "success":
                assert policy.version == version
                assert len(paused) == len(updated) == len(resumed) == 2
                assert ready.exists()
                if version > 0:
                    await watcher.apply_policy_update(version)
                    assert watcher.update_count == 1
            else:
                assert policy.version == version - 1
                assert watcher.update_count == 0
                assert not resumed
                if "pause" in outcome:
                    assert not ready.exists()
                    assert not updated
                else:
                    assert ready.exists()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await admin.aclose()

    asyncio.run(run())
