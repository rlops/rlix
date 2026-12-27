"""Behavior of the sync-under-load bracket in
``MilesCoordinator.sync_base_weights_to_active`` (rlix#42).

Routing to the target engines is closed and their requests drained before
the sync, and routing is restored afterwards unless the sync failed.

The coordinator is built via ``object.__new__`` (bypassing the Ray-heavy
ctor) with only the fields the method touches. Remote handles are local
fakes whose ``.remote()`` returns the plain value, and the module's
``ray.get`` is patched to return it unchanged. The interaction with a
concurrent shrink is covered in ``test_miles_coordinator_resize_guards.py``.
"""

from __future__ import annotations

import threading
import types
from unittest import mock

import pytest

import rlix.pipeline.miles_coordinator as coord_mod


def _coordinator_cls():
    cls = coord_mod.MilesCoordinator
    meta = getattr(cls, "__ray_metadata__", None)
    return meta.modified_class if meta is not None else cls


class _RM:
    def __init__(self, fn):
        self._fn = fn

    def remote(self, *a, **k):
        return self._fn(*a, **k)


class _FakePool:
    """Stands in for the miles EnginePool actor and records its calls."""

    def __init__(self, log, *, states=None, quiesce_error=None, register_error=None):
        self._log, self._states = log, states or {}
        self._quiesce_error, self._register_error = quiesce_error, register_error
        self.quiesce_for_sync = _RM(self._quiesce)
        self.register_router_if_active = _RM(self._register)

    def _quiesce(self, indices):
        self._log.append(("quiesce", tuple(indices)))
        if self._quiesce_error is not None:
            raise self._quiesce_error
        return list(indices)

    def _register(self, indices):
        if self._register_error is not None:
            raise self._register_error
        registered = [i for i in indices if self._states.get(i, "active") == "active"]
        self._log.append(("register", tuple(registered)))
        return registered


def _run_sync(pool, sync_fn, *, active=(0, 1), step=7):
    cls = _coordinator_cls()
    coord = object.__new__(cls)
    coord._pipeline_id = "pipe-test"
    coord._resize_sync_lock = threading.Lock()
    coord._engine_memory_lock = threading.Lock()
    coord._active_engine_indices = set(active)
    coord._cache_ready_step = None
    coord._model_update_resources = {
        "cache_owner_actor": object(),
        "engine_pool": pool,
        "train_gpu_ids": None,
        "infer_gpu_ids": None,
        "rollout_num_gpus_per_engine": 1,
        "transport_mode": "cpu_serialize",
    }
    service = types.SimpleNamespace(sync_selected_workers=_RM(lambda **kwargs: sync_fn(coord, **kwargs)))
    with (
        mock.patch.object(coord_mod, "ray", types.SimpleNamespace(get=lambda refs: refs)),
        mock.patch.object(cls, "_ensure_model_update_service", lambda self: service),
    ):
        try:
            return coord.sync_base_weights_to_active(step)
        finally:
            # Both locks are free again however the sync ended.
            assert not coord._engine_memory_lock.locked()
            assert not coord._resize_sync_lock.locked()


def test_routing_is_closed_before_the_sync_and_restored_after():
    log: list = []

    def _sync(coord, **kwargs):
        # The engine memory lock is what keeps a shrink out of the bracket.
        assert coord._engine_memory_lock.locked()
        # The resize lock is free, so progress reports are not held up.
        assert not coord._resize_sync_lock.locked()
        log.append(("sync", tuple(sorted(kwargs["target_engine_indices"]))))
        return 7

    assert _run_sync(_FakePool(log), _sync) == 7
    assert log == [("quiesce", (0, 1)), ("sync", (0, 1)), ("register", (0, 1))]


def test_engine_that_is_no_longer_active_is_not_routed_again():
    """The pool decides: an engine it does not hold as ``active`` stays unrouted."""
    log: list = []
    pool = _FakePool(log, states={0: "offloaded"})
    assert _run_sync(pool, lambda coord, **kwargs: 7) == 7
    assert log[-1] == ("register", (1,))


def test_engine_dropped_from_the_active_set_is_not_routed_again():
    log: list = []

    def _sync(coord, **kwargs):
        coord._active_engine_indices = {1}
        return 7

    assert _run_sync(_FakePool(log), _sync) == 7
    assert log[-1] == ("register", (1,))


def test_routing_is_restored_when_the_drain_fails():
    log: list = []
    pool = _FakePool(log, quiesce_error=RuntimeError("quiesce_for_sync drain timeout"))
    with pytest.raises(RuntimeError, match="drain timeout"):
        _run_sync(pool, lambda coord, **kwargs: pytest.fail("sync must not run"))
    assert log == [("quiesce", (0, 1)), ("register", (0, 1))]


def test_routing_stays_closed_when_the_sync_fails():
    """The engines may hold a mix of old and new weights."""
    log: list = []

    def _sync_fail(coord, **kwargs):
        raise TimeoutError("flush timeout")

    with pytest.raises(TimeoutError, match="flush timeout"):
        _run_sync(_FakePool(log), _sync_fail)
    assert log == [("quiesce", (0, 1))]


def test_register_failure_after_a_successful_sync_is_an_error():
    """Otherwise the engines would stay active on paper but get no requests."""
    pool = _FakePool([], register_error=RuntimeError("router add_worker 503"))
    with pytest.raises(RuntimeError, match="re-registration failed"):
        _run_sync(pool, lambda coord, **kwargs: 5)


def test_drain_failure_is_reported_over_a_register_failure():
    pool = _FakePool([], quiesce_error=TimeoutError("drain timeout"), register_error=RuntimeError("router down"))
    with pytest.raises(TimeoutError, match="drain timeout"):
        _run_sync(pool, lambda coord, **kwargs: pytest.fail("sync must not run"))


def test_no_active_engines_touches_nothing():
    log: list = []
    assert _run_sync(_FakePool(log), lambda coord, **kwargs: pytest.fail("no sync expected"), active=()) == 7
    assert log == []
