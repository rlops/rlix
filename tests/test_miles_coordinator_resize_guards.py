"""PR resize-guard tests for MilesCoordinator.

Covers the resize hardening:
  1. ``resize_infer`` validates its params via ``validate_resize_params``
     (exactly one of remove/add non-empty — same contract as
     ``PipelineCoordinator.resize_infer``).
  2. ``_resize_locked`` bounds ``_resize_sync_lock`` acquisition and raises
     instead of blocking forever when the lock is wedged.
  3. ``MILES_RESIZE_RPC_TIMEOUT_S`` is a shared per-op budget: lock waits
     and every resize-chain ``ray.get`` draw down from one monotonic
     deadline, so the whole shrink/expand chain — not each hop — is bounded
     and stays below the scheduler-side ``RLIX_RESIZE_RPC_TIMEOUT_S``
     backstop (300s).
  4. A shrink and an active-set weight sync never overlap: a sync that
     targets an engine whose memory is being released writes into freed
     GPU memory and segfaults SGLang.
"""

from __future__ import annotations

import importlib
import sys
import threading
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RLIX_ROOT = REPO_ROOT / "rlix"


def _install_import_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    for module_name in list(sys.modules):
        if module_name == "ray" or module_name.startswith("rlix"):
            monkeypatch.delitem(sys.modules, module_name, raising=False)

    ray_stub = types.ModuleType("ray")

    def _remote(*args, **kwargs):
        def _decorate(obj):
            return obj

        return _decorate

    ray_stub.remote = _remote
    ray_stub.get = lambda ref, timeout=None: ref
    # MilesCoordinator.__init__ resolves the central scheduler via
    # get_actor_or_raise; returning None keeps _rlix_scheduler unset without
    # raising, which the constructor tolerates (fail-open by design).
    ray_stub.get_actor = lambda *args, **kwargs: None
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


def _make_coordinator(monkeypatch: pytest.MonkeyPatch):
    _install_import_stubs(monkeypatch)
    module = importlib.import_module("rlix.pipeline.miles_coordinator")
    coordinator = module.MilesCoordinator(
        pipeline_id="miles_test", pipeline_config=types.SimpleNamespace()
    )
    return module, coordinator


def test_resize_infer_rejects_mixed_shrink_and_expand(monkeypatch: pytest.MonkeyPatch) -> None:
    _, coordinator = _make_coordinator(monkeypatch)
    with pytest.raises(ValueError, match="Exactly one"):
        coordinator.resize_infer(dp_ranks_to_remove=[0], dp_ranks_to_add=[1])


def test_resize_infer_rejects_empty_call(monkeypatch: pytest.MonkeyPatch) -> None:
    _, coordinator = _make_coordinator(monkeypatch)
    with pytest.raises(ValueError, match="Exactly one"):
        coordinator.resize_infer(dp_ranks_to_remove=[], dp_ranks_to_add=[])


def test_resize_lock_acquisition_times_out_instead_of_blocking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module, coordinator = _make_coordinator(monkeypatch)
    monkeypatch.setattr(module, "_RESIZE_LOCK_TIMEOUT_S", 0.05)

    # Simulate a wedged holder: the lock is held by "someone else" while a
    # read-side caller comes in. Without the bounded acquire this would
    # block forever.
    assert coordinator._resize_sync_lock.acquire()
    try:
        with pytest.raises(RuntimeError, match="_resize_sync_lock"):
            coordinator.get_active_engines()
    finally:
        coordinator._resize_sync_lock.release()

    # After the holder releases, the same call succeeds.
    assert coordinator.get_active_engines() == frozenset()


def test_resize_op_budget_caps_lock_wait_below_lock_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The shared op budget must bind even when the lock timeout is large —
    otherwise the coordinator-side worst case exceeds the scheduler backstop
    again (the #35 inversion)."""
    module, coordinator = _make_coordinator(monkeypatch)
    monkeypatch.setattr(module, "_RESIZE_OP_TIMEOUT_S", 0.05)
    monkeypatch.setattr(module, "_RESIZE_LOCK_TIMEOUT_S", 300.0)
    coordinator._model_update_resources["engine_pool"] = object()

    assert coordinator._resize_sync_lock.acquire()
    try:
        with pytest.raises(RuntimeError, match="_resize_sync_lock"):
            coordinator._shrink_workers({0})
    finally:
        coordinator._resize_sync_lock.release()


def test_resize_rpc_timeout_draws_down_from_shared_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module, coordinator = _make_coordinator(monkeypatch)
    monkeypatch.setattr(module, "_RESIZE_OP_TIMEOUT_S", 10.0)

    recorded_timeouts: list = []

    def _recording_get(ref, timeout=None):
        recorded_timeouts.append(timeout)
        return ref

    monkeypatch.setattr(module.ray, "get", _recording_get)
    coordinator._model_update_resources["engine_pool"] = types.SimpleNamespace(
        shrink_engines=types.SimpleNamespace(remote=lambda *args, **kwargs: [0])
    )

    coordinator._shrink_workers({0})

    assert len(recorded_timeouts) == 1
    # The RPC gets the budget REMAINING after the snapshot lock, not the
    # full per-hop constant: 0 < remaining <= budget.
    assert recorded_timeouts[0] is not None
    assert 0 < recorded_timeouts[0] <= 10.0


def test_resize_rpc_timeout_disabled_when_budget_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module, coordinator = _make_coordinator(monkeypatch)
    monkeypatch.setattr(module, "_RESIZE_OP_TIMEOUT_S", None)

    recorded_timeouts: list = []

    def _recording_get(ref, timeout=None):
        recorded_timeouts.append(timeout)
        return ref

    monkeypatch.setattr(module.ray, "get", _recording_get)
    coordinator._model_update_resources["engine_pool"] = types.SimpleNamespace(
        shrink_engines=types.SimpleNamespace(remote=lambda *args, **kwargs: [0])
    )

    coordinator._shrink_workers({0})

    assert recorded_timeouts == [None]


class _BlockingRpc:
    """Remote-method stand-in whose ``ray.get`` blocks until the test releases it."""

    def __init__(self, result) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.kwargs: dict = {}
        self._result = result

    def remote(self, *args, **kwargs):
        self.kwargs = kwargs
        self.started.set()
        return self

    def wait(self):
        assert self.release.wait(timeout=5.0)
        return self._result


class _LoggedRpc:
    """Remote-method stand-in that returns at once and records the call order."""

    def __init__(self, name: str, log: list) -> None:
        self._name, self._log = name, log

    def remote(self, engine_indices):
        self._log.append((self._name, list(engine_indices)))
        self._result = list(engine_indices)
        return self

    def wait(self):
        return self._result


def _make_coordinator_with_blocking_rpcs(monkeypatch: pytest.MonkeyPatch):
    module, coordinator = _make_coordinator(monkeypatch)
    shrink, sync = _BlockingRpc([0]), _BlockingRpc(7)
    monkeypatch.setattr(module.ray, "get", lambda ref, timeout=None: ref.wait())
    coordinator.routing_calls = []
    coordinator._model_update_resources["engine_pool"] = types.SimpleNamespace(
        shrink_engines=shrink,
        quiesce_for_sync=_LoggedRpc("quiesce_for_sync", coordinator.routing_calls),
        register_router_if_active=_LoggedRpc("register_router_if_active", coordinator.routing_calls),
    )
    coordinator._model_update_service = types.SimpleNamespace(sync_selected_workers=sync)
    monkeypatch.setattr(coordinator, "_ensure_model_update_service", lambda: coordinator._model_update_service)
    coordinator._active_engine_indices = {0, 1}
    return coordinator, shrink, sync


def _start(target, *args) -> threading.Thread:
    thread = threading.Thread(target=target, args=args, daemon=True)
    thread.start()
    return thread


def test_sync_waits_for_shrink_and_skips_the_released_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    coordinator, shrink, sync = _make_coordinator_with_blocking_rpcs(monkeypatch)
    sync.release.set()

    shrink_thread = _start(coordinator._shrink_workers, {0})
    assert shrink.started.wait(timeout=5.0)
    sync_thread = _start(coordinator.sync_base_weights_to_active, 7)
    assert not sync.started.wait(timeout=0.2), "sync started while engine memory was being released"

    shrink.release.set()
    shrink_thread.join(timeout=5.0)
    sync_thread.join(timeout=5.0)
    assert not sync_thread.is_alive()
    assert sync.kwargs["target_engine_indices"] == frozenset({1})
    # The released engine is neither taken out of routing nor put back.
    assert coordinator.routing_calls == [("quiesce_for_sync", [1]), ("register_router_if_active", [1])]


def test_shrink_waits_for_inflight_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    coordinator, shrink, sync = _make_coordinator_with_blocking_rpcs(monkeypatch)
    shrink.release.set()

    sync_thread = _start(coordinator.sync_base_weights_to_active, 7)
    assert sync.started.wait(timeout=5.0)
    shrink_thread = _start(coordinator._shrink_workers, {0})
    assert not shrink.started.wait(timeout=0.2), "engine memory released while weights were being written"
    # Routing is closed before the transport and is still closed while it runs.
    assert coordinator.routing_calls == [("quiesce_for_sync", [0, 1])]
    # Readers of the active set must not queue behind the weight transport.
    assert coordinator.get_active_engines() == frozenset({0, 1})

    sync.release.set()
    sync_thread.join(timeout=5.0)
    shrink_thread.join(timeout=5.0)
    assert not shrink_thread.is_alive()
    assert coordinator.get_active_engines() == frozenset({1})
    # Routing came back before the shrink was let in, so the shrink saw a routed engine.
    assert coordinator.routing_calls == [("quiesce_for_sync", [0, 1]), ("register_router_if_active", [0, 1])]


def test_sync_waits_for_expand_and_includes_the_new_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    """Otherwise the new engine keeps serving the weights from before the sync."""
    coordinator, _, sync = _make_coordinator_with_blocking_rpcs(monkeypatch)
    sync.release.set()
    pool = coordinator._model_update_resources["engine_pool"]
    pool.get_engine_states = types.SimpleNamespace(
        remote=lambda indices: types.SimpleNamespace(wait=lambda: {i: "offloaded" for i in indices})
    )
    pool.expand_engines = _LoggedRpc("expand_engines", [])
    pool.activate_routing = activate = _BlockingRpc([2])
    coordinator._cache_ready_step = 6

    expand_thread = _start(coordinator._expand_workers, {2})
    assert activate.started.wait(timeout=5.0)
    assert sync.kwargs["version"] == 6
    sync.started.clear()
    sync_thread = _start(coordinator.sync_base_weights_to_active, 7)
    assert not sync.started.wait(timeout=0.2), "sync started before the new engine was in the active set"

    activate.release.set()
    expand_thread.join(timeout=5.0)
    sync_thread.join(timeout=5.0)
    assert not sync_thread.is_alive()
    assert sync.kwargs["version"] == 7
    assert sync.kwargs["target_engine_indices"] == frozenset({0, 1, 2})
