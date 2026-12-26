"""AST-level ordering assertions for the rlix#42 sync-under-load bracket
in ``MilesCoordinator.sync_base_weights_to_active``.

finalize's /flush_cache cannot succeed while the router keeps sending
requests, so the bracket closes routing and drains the engines
(``EnginePool.quiesce_for_sync``) BEFORE the sync RPC and restores routing
(``EnginePool.register_router_if_active``) in a ``finally``. The whole
bracket runs under ``_engine_memory_lock`` (rlix#46) so a shrink cannot
release an engine in the middle of it.

Follows the repo's AST-test pattern (cf.
test_miles_model_update_service_cleanup.py) so it runs without ray.
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_sync_base_fn() -> ast.FunctionDef:
    source = (REPO_ROOT / "rlix" / "pipeline" / "miles_coordinator.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "sync_base_weights_to_active":
            return node
    raise AssertionError("sync_base_weights_to_active not found")


def _calls_attr(node: ast.AST, attr: str) -> bool:
    return any(
        isinstance(child, ast.Attribute) and child.attr == attr
        for child in ast.walk(node)
    )


def _first_line_calling(fn: ast.FunctionDef, attr: str) -> int:
    lines = [
        child.lineno
        for child in ast.walk(fn)
        if isinstance(child, ast.Attribute) and child.attr == attr
    ]
    assert lines, f"{attr} not called inside sync_base_weights_to_active"
    return min(lines)


def _sync_try(fn: ast.FunctionDef) -> ast.Try:
    try_nodes = [
        node
        for node in ast.walk(fn)
        if isinstance(node, ast.Try)
        and any(_calls_attr(stmt, "sync_selected_workers") for stmt in node.body)
    ]
    assert try_nodes, "sync RPC must be wrapped in try/finally"
    return try_nodes[0]


def test_quiesce_happens_before_the_sync_rpc() -> None:
    fn = _load_sync_base_fn()
    quiesce_line = _first_line_calling(fn, "quiesce_for_sync")
    sync_line = _first_line_calling(fn, "sync_selected_workers")
    assert quiesce_line < sync_line, (
        "bracket order must be quiesce_for_sync -> sync_selected_workers "
        f"(got lines {quiesce_line}, {sync_line})"
    )


def test_quiesce_is_inside_the_guarded_region() -> None:
    # A failure while closing routing or draining must still reach the
    # re-register finally, so the quiesce lives in the try body.
    outer = _sync_try(_load_sync_base_fn())
    assert any(
        _calls_attr(stmt, "quiesce_for_sync") for stmt in outer.body
    ), "quiesce_for_sync must be inside the try body"


def test_reregister_lives_in_finally_and_is_not_activate_routing() -> None:
    outer = _sync_try(_load_sync_base_fn())
    # The re-register must be EnginePool.register_router_if_active (state
    # check and /add_worker in one pool call), never activate_routing
    # (loading-only transition) nor a raw per-engine register after a
    # separate state read.
    assert any(
        _calls_attr(stmt, "register_router_if_active") for stmt in outer.finalbody
    ), "register_router_if_active must run from the finally block"
    assert not any(
        _calls_attr(stmt, "activate_routing") for stmt in outer.finalbody
    ), "activate_routing must NOT be used for still-active engines"
    assert not any(
        _calls_attr(stmt, "register_with_router") for stmt in outer.finalbody
    ), "raw per-engine register_with_router in the finally is a TOCTOU"


def test_the_whole_bracket_runs_under_the_engine_memory_lock() -> None:
    # rlix#46: without this lock a shrink can release an engine while
    # weights are written to it, or between the sync and the re-register.
    fn = _load_sync_base_fn()
    outer = _sync_try(fn)
    lock_withs = [
        node
        for node in ast.walk(fn)
        if isinstance(node, ast.With)
        and any(
            isinstance(arg, ast.Constant) and arg.value == "_engine_memory_lock"
            for item in node.items
            for arg in ast.walk(item.context_expr)
        )
    ]
    assert lock_withs, "sync_base_weights_to_active must take _engine_memory_lock"
    assert any(
        outer in list(ast.walk(node)) for node in lock_withs
    ), "the quiesce / sync / re-register try must be inside the _engine_memory_lock block"
