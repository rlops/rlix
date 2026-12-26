"""The scheduler goes down with the Orchestrator.

The control plane is fail-fast with no recovery: the Orchestrator owns the
SchedulerActor, so when it dies Ray stops the scheduler too, and pipelines
have to register again.

Skips when Ray cannot be started in the test runner.
"""

from __future__ import annotations

import os
import time

import pytest


def _ray_available() -> bool:
    try:
        import ray  # noqa: F401
    except Exception:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not _ray_available() or os.environ.get("RLIX_SKIP_RAY_TESTS") == "1",
    reason="ray is unavailable or ray tests are explicitly disabled",
)


@pytest.fixture(scope="module")
def ray_cluster():
    """Start a local Ray cluster for the test, tear down after."""
    import ray

    if ray.is_initialized():
        ray.shutdown()
    # connect() finds the head node through the dashboard, and the scheduler
    # needs GPUs to initialize. The GPUs are only logical, none are used.
    ray.init(num_cpus=4, num_gpus=4, include_dashboard=True, log_to_driver=False)
    try:
        yield
    finally:
        if ray.is_initialized():
            ray.shutdown()


def test_scheduler_dies_with_orchestrator(ray_cluster):
    import ray

    from rlix.client.client import connect
    from rlix.protocol.types import ORCHESTRATOR_ACTOR_NAME, RLIX_NAMESPACE, SCHEDULER_ACTOR_NAME

    def alive(name: str) -> bool:
        try:
            ray.get_actor(name, namespace=RLIX_NAMESPACE)
        except ValueError:
            return False
        return True

    orchestrator = connect(create_if_missing=True)
    ray.get(orchestrator.__ray_ready__.remote(), timeout=60)
    assert alive(SCHEDULER_ACTOR_NAME)

    ray.kill(orchestrator, no_restart=True)

    deadline = time.time() + 10.0
    while time.time() < deadline and (alive(ORCHESTRATOR_ACTOR_NAME) or alive(SCHEDULER_ACTOR_NAME)):
        time.sleep(0.1)
    assert not alive(ORCHESTRATOR_ACTOR_NAME)
    assert not alive(SCHEDULER_ACTOR_NAME)


def test_no_runtime_orchestrator_dependency_in_scheduler():
    """The per-rollout scheduler methods must not call the Orchestrator.

    Only the fatal-error path (``_fail_fast_shutdown``) may do that.
    """
    import inspect

    from rlix.scheduler import scheduler as scheduler_module

    runtime_methods = [
        "request_gpus",
        "report_progress",
        "notify_release_gpus",
        "clear_progress",
        "notify_release_then_request_gpus",
    ]
    impl = scheduler_module.SchedulerImpl
    for name in runtime_methods:
        method = getattr(impl, name)
        src = inspect.getsource(method)
        assert "ORCHESTRATOR_ACTOR_NAME" not in src, (
            f"SchedulerImpl.{name} references ORCHESTRATOR_ACTOR_NAME, but "
            "per-rollout calls must not go through the Orchestrator."
        )
        assert "orchestrator.shutdown" not in src, (
            f"SchedulerImpl.{name} calls orchestrator.shutdown — only "
            "_fail_fast_shutdown is allowed to do that."
        )


def test_fatal_scheduler_error_logs_the_reason_before_shutting_down(monkeypatch, caplog):
    import asyncio
    import types

    from rlix.scheduler import scheduler as scheduler_module

    logged_before_shutdown = []

    async def _done():
        return None

    def _shutdown(**kwargs):
        logged_before_shutdown.append(caplog.text)
        return _done()

    orchestrator = types.SimpleNamespace(shutdown=types.SimpleNamespace(remote=_shutdown))
    monkeypatch.setattr(scheduler_module.ray, "get_actor", lambda *args, **kwargs: orchestrator)

    # The method does not use the instance.
    asyncio.run(scheduler_module.SchedulerImpl._fail_fast_shutdown(None, reason="shrink failed: ReadTimeout"))
    assert len(logged_before_shutdown) == 1
    assert "shrink failed: ReadTimeout" in logged_before_shutdown[0]


def test_coordinator_timeout_is_not_reported_as_the_scheduler_timeout(monkeypatch):
    import asyncio

    import ray
    from ray.exceptions import GetTimeoutError, RayTaskError

    from rlix.scheduler import scheduler as scheduler_module

    # Other test files can leave the module loaded with a stub ray.
    monkeypatch.setattr(scheduler_module, "ray", ray)
    # What Ray raises here when ray.get() times out inside the coordinator.
    error = RayTaskError("resize_infer", "stuck in expand_engines", GetTimeoutError("timed out")).as_instanceof_cause()

    async def _resize():
        raise error

    async def _run():
        await scheduler_module.SchedulerImpl._gather_resize_rpcs([_resize()], phase="expand")

    with pytest.raises(GetTimeoutError, match="stuck in expand_engines"):
        asyncio.run(_run())


def test_wedged_coordinator_hits_the_scheduler_timeout(monkeypatch):
    import asyncio

    import ray

    from rlix.scheduler import scheduler as scheduler_module

    monkeypatch.setattr(scheduler_module, "ray", ray)
    monkeypatch.setattr(scheduler_module, "_RESIZE_EXEC_TIMEOUT_S", 0.05)

    async def _run():
        await scheduler_module.SchedulerImpl._gather_resize_rpcs([asyncio.sleep(30)], phase="expand")

    with pytest.raises(RuntimeError, match="expand RPC fan-out timed out after 0.05s"):
        asyncio.run(_run())
