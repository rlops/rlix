"""MilesPipeline tests: ledger contract (R11-F1 family) and EnginePool wiring.

Covers:
  1. ``shutdown_hard`` keeps a cluster's ledger flag when its release RPC
     fails, so a later ``shutdown_hard`` / ``dispose`` call retries instead of
     silently leaking the server-side allocation (behavioral, ray stubbed).
  2. Init-phase release failures fail fast instead of letting the next
     blocking ``request_gpus`` deadlock (AST asserts, mirroring
     ``test_miles_pipeline_after_training_cleanup.py``).
  3. Engine calls go to the EnginePool, not to the RolloutManager, which
     cannot answer while a rollout is running.
"""

from __future__ import annotations

import ast
import importlib
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RLIX_ROOT = REPO_ROOT / "rlix"


# ---------------------------------------------------------------------------
# Import stubs — mirror tests/test_scheduler_apply_plan_invariants.py so
# rlix.pipeline.miles_pipeline imports without a real ray installation.
# ---------------------------------------------------------------------------


def _install_import_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    for module_name in list(sys.modules):
        if module_name == "ray" or module_name.startswith("rlix"):
            monkeypatch.delitem(sys.modules, module_name, raising=False)

    ray_stub = types.ModuleType("ray")

    def _remote(*args, **kwargs):
        def _decorate(obj):
            return obj

        return _decorate

    def _get(ref, timeout=None):
        # Fake remote methods return zero-arg callables so tests can inject
        # per-call success / failure at resolve time.
        return ref() if callable(ref) else ref

    ray_stub.remote = _remote
    ray_stub.get = _get
    ray_stub.get_actor = lambda *args, **kwargs: None
    ray_stub.kill = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "ray", ray_stub)

    package_roots = {
        "rlix": RLIX_ROOT,
        "rlix.protocol": RLIX_ROOT / "protocol",
        "rlix.pipeline": RLIX_ROOT / "pipeline",
        "rlix.utils": RLIX_ROOT / "utils",
    }
    for module_name, module_path in package_roots.items():
        package_module = types.ModuleType(module_name)
        package_module.__path__ = [str(module_path)]  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, module_name, package_module)


def _load_miles_pipeline_module(monkeypatch: pytest.MonkeyPatch):
    _install_import_stubs(monkeypatch)
    return importlib.import_module("rlix.pipeline.miles_pipeline")


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class _FakeReleaseRpc:
    """Stands in for ``scheduler.notify_release_gpus``.

    ``remote`` records the call and returns a resolver the ray stub's ``get``
    invokes; clusters listed in ``fail_cluster_ids`` raise at resolve time.
    """

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.fail_cluster_ids: set[str] = set()

    def remote(self, *, cluster_id: str, global_step=None):
        self.calls.append(cluster_id)

        def _resolve():
            if cluster_id in self.fail_cluster_ids:
                raise RuntimeError(f"injected release failure for {cluster_id}")
            return None

        return _resolve


class _FakeScheduler:
    def __init__(self) -> None:
        self.notify_release_gpus = _FakeReleaseRpc()


# ---------------------------------------------------------------------------
# Behavioral: shutdown_hard keeps flags on failure, clears on success
# ---------------------------------------------------------------------------


def test_shutdown_hard_keeps_ledger_flag_on_release_failure_and_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    miles_pipeline = _load_miles_pipeline_module(monkeypatch)
    pipeline = miles_pipeline.MilesPipeline(
        pipeline_id="miles_test", pipeline_config=types.SimpleNamespace(miles_args=None)
    )
    fake = _FakeScheduler()
    pipeline._scheduler = fake
    pipeline._actor_train_allocated = True
    pipeline._actor_infer_allocated = True
    fake.notify_release_gpus.fail_cluster_ids = {pipeline._actor_train_cluster_id}

    pipeline.shutdown_hard()

    # R11-F1: the failed release keeps its flag for retry; the successful
    # release clears its flag.
    assert pipeline._actor_train_allocated is True
    assert pipeline._actor_infer_allocated is False
    assert fake.notify_release_gpus.calls == [
        pipeline._actor_train_cluster_id,
        pipeline._actor_infer_cluster_id,
    ]

    # Once the scheduler recovers, a second shutdown_hard retries ONLY the
    # leaked cluster and clears the remaining flag.
    fake.notify_release_gpus.fail_cluster_ids = set()
    pipeline.shutdown_hard()

    assert pipeline._actor_train_allocated is False
    assert pipeline._actor_infer_allocated is False
    assert fake.notify_release_gpus.calls[-1] == pipeline._actor_train_cluster_id
    assert fake.notify_release_gpus.calls.count(pipeline._actor_infer_cluster_id) == 1


# ---------------------------------------------------------------------------
# Behavioral: a rollout never starts without GPUs
# ---------------------------------------------------------------------------


def _make_pipeline_requesting_gpus(monkeypatch: pytest.MonkeyPatch, *, unanswered_waits: int, get):
    """Pipeline whose GPU request is granted after ``unanswered_waits`` waits."""
    miles_pipeline = _load_miles_pipeline_module(monkeypatch)
    requests: list[dict] = []
    waited_on: list[dict] = []

    def _wait(refs, timeout=None):
        waited_on.extend(refs)
        done = len(waited_on) > unanswered_waits
        return (refs, []) if done else ([], refs)

    def _request(**kwargs):
        requests.append(kwargs)
        return kwargs

    monkeypatch.setattr(miles_pipeline.ray, "wait", _wait, raising=False)
    monkeypatch.setattr(miles_pipeline.ray, "get", get)
    pipeline = miles_pipeline.MilesPipeline(
        pipeline_id="miles_test", pipeline_config=types.SimpleNamespace(miles_args=None)
    )
    pipeline._initialized = True
    pipeline._scheduler = types.SimpleNamespace(request_gpus=types.SimpleNamespace(remote=_request))
    return pipeline, requests, waited_on


def test_signal_rollout_demand_keeps_waiting_and_warns(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    pipeline, requests, waited_on = _make_pipeline_requesting_gpus(
        monkeypatch, unanswered_waits=2, get=lambda ref, timeout=None: [1]
    )
    pipeline.signal_rollout_demand(rollout_id=3, step_target=1)

    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING" and "waiting for GPUs" in r.getMessage()]
    assert warnings == [
        "still waiting for GPUs after 5 min (pipeline_id=miles_test, rollout_id=3)",
        "still waiting for GPUs after 10 min (pipeline_id=miles_test, rollout_id=3)",
    ]
    # One request, waited on three times: asking again would queue duplicates.
    assert len(requests) == 1
    assert waited_on == requests * 3


def test_signal_rollout_demand_raises_scheduler_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(ref, timeout=None):
        raise RuntimeError("scheduler_loop_failed")

    pipeline, _, _ = _make_pipeline_requesting_gpus(monkeypatch, unanswered_waits=0, get=_fail)
    with pytest.raises(RuntimeError, match="scheduler_loop_failed"):
        pipeline.signal_rollout_demand(rollout_id=1, step_target=1)


# ---------------------------------------------------------------------------
# Behavioral: engine calls go to the EnginePool
# ---------------------------------------------------------------------------


class _Actor:
    """Actor handle around a local object: ``handle.method.remote(...)`` calls it."""

    def __init__(self, target) -> None:
        self._target = target

    def __getattr__(self, name):
        return types.SimpleNamespace(remote=getattr(self._target, name))


class _FakeEnginePool:
    """Has only the EnginePool methods used here, so a wrong name fails."""

    def __init__(self, *, states: tuple[str, ...] = ("offloaded",), shutdown_error: Exception | None = None) -> None:
        self.calls: list[tuple] = []
        self._states = list(states)
        self._shutdown_error = shutdown_error

    def get_engine_count(self):
        return 3

    def finish_init_offload(self, engine_indices):
        self.calls.append(("finish_init_offload", engine_indices))

    def get_engine_states(self, engine_indices):
        self.calls.append(("get_engine_states", engine_indices))
        state = self._states.pop(0) if len(self._states) > 1 else self._states[0]
        return {idx: state for idx in engine_indices}

    def shrink_engines(self, engine_indices, *, post_sleep_vram_threshold_gb):
        self.calls.append(("shrink_engines", engine_indices))
        return engine_indices

    def quiesce_for_sync(self, engine_indices):
        self.calls.append(("quiesce_for_sync", engine_indices))
        return engine_indices

    def register_router_if_active(self, engine_indices):
        self.calls.append(("register_router_if_active", engine_indices))
        return engine_indices

    def shutdown_hard(self):
        self.calls.append(("shutdown_hard",))
        if self._shutdown_error is not None:
            raise self._shutdown_error


def _make_overlap_pipeline(miles_pipeline):
    """Pipeline with three engines on GPUs 1, 2 and 3; it trains on GPU 3."""
    pipeline = miles_pipeline.MilesPipeline(
        pipeline_id="miles_test", pipeline_config=types.SimpleNamespace(miles_args=None)
    )
    # Set after construction to skip the topology validation.
    pipeline._pipeline_config = types.SimpleNamespace(
        miles_args=types.SimpleNamespace(rollout_num_gpus=3, rollout_num_gpus_per_engine=1, rollout_batch_size=1),
        cluster_device_mappings={"actor_train": [3], "actor_infer": [1, 2, 3]},
    )
    return pipeline


def test_init_gives_the_coordinator_the_engine_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    miles_pipeline = _load_miles_pipeline_module(monkeypatch)
    coordinator_module = importlib.import_module("rlix.pipeline.miles_coordinator")
    monkeypatch.setenv("MILES_INIT_DEFER_ADD_WORKER", "1")
    pool = _FakeEnginePool()
    # No resize methods: a resize sent to the RolloutManager fails the test.
    manager = types.SimpleNamespace(
        get_engine_pool=lambda: _Actor(pool),
        set_rlix_hooks=lambda hooks: None,
        get_router_enabled_workers=lambda: [],
    )
    rollout_module = types.ModuleType("miles.ray.rollout")
    rollout_module.RolloutManager = types.SimpleNamespace(
        options=lambda **kwargs: types.SimpleNamespace(remote=lambda *args: _Actor(manager))
    )
    for name in ("miles", "miles.ray"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "miles.ray.rollout", rollout_module)

    async def _set_rollout_manager(handle):
        return None

    coordinator = coordinator_module.MilesCoordinator(
        pipeline_id="miles_test", pipeline_config=types.SimpleNamespace()
    )
    placements = [types.SimpleNamespace(placement_group=None, bundle_index=0, gpu_ids=[gpu]) for gpu in (1, 2, 3)]
    pipeline = _make_overlap_pipeline(miles_pipeline)
    pipeline._coordinator_handle = _Actor(coordinator)
    pipeline._cache_owner_actor = object()
    pipeline._train_group = types.SimpleNamespace(set_rollout_manager=_set_rollout_manager)
    pipeline._placement_provider = types.SimpleNamespace(
        get_all_rollout_engine_placements=lambda: placements, assert_structural=lambda workers: None
    )
    monkeypatch.setattr(pipeline, "_request_cluster_gpus", lambda **kwargs: [1, 2, 3])
    monkeypatch.setattr(pipeline, "_notify_release_cluster_gpus", lambda **kwargs: True)

    pipeline._init_phase_b_infer()
    assert pipeline._declared_engine_count == 3
    assert pool.calls == [
        ("finish_init_offload", [0, 1, 2]),
        # Startup check that this miles has the weight-sync routing calls.
        ("quiesce_for_sync", []),
        ("register_router_if_active", []),
    ]

    coordinator.resize_infer(dp_ranks_to_remove=[1], dp_ranks_to_add=[])
    assert pool.calls[-1] == ("shrink_engines", [1])


def test_training_waits_until_the_engine_pool_reports_offloaded(monkeypatch: pytest.MonkeyPatch) -> None:
    miles_pipeline = _load_miles_pipeline_module(monkeypatch)
    pipeline = _make_overlap_pipeline(miles_pipeline)
    monkeypatch.setattr(pipeline, "_probe_max_used_gpu_mem_gb", lambda gpu_ids: None)
    monkeypatch.setattr(miles_pipeline.time, "sleep", lambda seconds: None)
    pool = _FakeEnginePool(states=("active", "disabling", "offloaded"))
    pipeline._engine_pool = _Actor(pool)

    pipeline._wait_for_overlap_engines_offloaded([3])

    # GPU 3 is engine 2; asked until it was offloaded.
    assert pool.calls == [("get_engine_states", [2])] * 3


@pytest.mark.parametrize("shutdown_error", [None, RuntimeError("injected")])
def test_shutdown_kills_the_engines_before_the_rollout_manager(
    monkeypatch: pytest.MonkeyPatch, shutdown_error: Exception | None
) -> None:
    """Killing the manager also kills the pool, which would orphan the SGLang servers."""
    miles_pipeline = _load_miles_pipeline_module(monkeypatch)
    pipeline = _make_overlap_pipeline(miles_pipeline)
    pool, manager = _FakeEnginePool(shutdown_error=shutdown_error), object()
    pipeline._engine_pool, pipeline._rollout_manager = _Actor(pool), manager
    monkeypatch.setattr(miles_pipeline.ray, "kill", lambda handle, no_restart: pool.calls.append(("kill", handle)))

    pipeline.shutdown_hard()

    assert pool.calls == [("shutdown_hard",), ("kill", manager)]
    assert pipeline._engine_pool is None and pipeline._rollout_manager is None


def test_finish_lets_the_scheduler_take_the_engines_before_killing_them(monkeypatch: pytest.MonkeyPatch) -> None:
    miles_pipeline = _load_miles_pipeline_module(monkeypatch)
    pipeline = _make_overlap_pipeline(miles_pipeline)
    pool = _FakeEnginePool()

    class _Scheduler:
        def clear_progress(self, *, pipeline_id):
            pool.calls.append(("clear_progress", pipeline_id))

        def await_release_gpus(self, *, cluster_id, timeout_s):
            assert timeout_s == 300.0
            pool.calls.append(("await_release", cluster_id))

        def notify_release_gpus(self, *, cluster_id, global_step):
            pool.calls.append(("notify_release", cluster_id))

    pipeline._scheduler = _Actor(_Scheduler())
    pipeline._engine_pool = _Actor(pool)
    pipeline._actor_infer_allocated = True

    pipeline.finish()
    # The driver shuts every pipeline down at the end, finished or not.
    pipeline.shutdown_hard()

    infer = pipeline._actor_infer_cluster_id
    assert pool.calls == [
        ("clear_progress", pipeline._pipeline_id),
        ("await_release", infer),
        ("shutdown_hard",),
        ("notify_release", infer),
    ]


# ---------------------------------------------------------------------------
# AST: init-phase release failures must fail fast (raise), not fall through
# ---------------------------------------------------------------------------


def _function_def(tree: ast.AST, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing function {name}")


def _raise_messages(fn: ast.FunctionDef) -> list[str]:
    messages: list[str] = []
    for node in ast.walk(fn):
        if not isinstance(node, ast.Raise):
            continue
        parts = [
            child.value
            for child in ast.walk(node)
            if isinstance(child, ast.Constant) and isinstance(child.value, str)
        ]
        messages.append("".join(parts))
    return messages


def test_init_phase_a_raises_when_train_release_fails() -> None:
    source = (REPO_ROOT / "rlix" / "pipeline" / "miles_pipeline.py").read_text(encoding="utf-8")
    fn = _function_def(ast.parse(source), "_init_phase_a_train")
    assert any(
        "failed to release actor_train" in message for message in _raise_messages(fn)
    ), "_init_phase_a_train must raise when the actor_train release fails (fail-fast, not fall through to phase B)"


def test_init_phase_b_raises_when_infer_release_fails() -> None:
    source = (REPO_ROOT / "rlix" / "pipeline" / "miles_pipeline.py").read_text(encoding="utf-8")
    fn = _function_def(ast.parse(source), "_init_phase_b_infer")
    assert any(
        "failed to release actor_infer" in message for message in _raise_messages(fn)
    ), "_init_phase_b_infer must raise when the INIT release fails (fail-fast before the GENERATION re-request)"
