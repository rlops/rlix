"""MILES-specific selective weight sync service.

Mirrors :class:`rlix.pipeline.model_update_service.ModelUpdateService` but
drives the MILES F4 / F5+6 atomic-unit contract: a single
``cache_owner_actor.run_sync_session(plan)`` Ray RPC carries every
per-bucket transport (cpu_serialize tmpfs + dynamic NCCL broadcast),
followed by a finalize fan-out and a single ``engine_pool.set_weight_version``
publish, all under one ``asyncio.wait_for`` timeout.

Iter 18 lands the constructor + :class:`SyncSessionPlan` frozen dataclass +
:meth:`sync_selected_workers` signature stub. Iter 19 wires the cpu_serialize
+ NCCL broadcast transport phase. Iter 20 wires the finalize fan-out +
version publish + atomic timeout.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
import uuid
from typing import Any

import ray

from rlix.utils.env import parse_env_timeout_s

logger = logging.getLogger(__name__)


@ray.remote(num_cpus=0)
class _PortClaimStore:
    """Minimal KV store implementing the SharedStorage port-claim protocol
    (``try_put`` / ``delete``) for MILES mode, where ROLL's SharedStorage
    singleton does not exist.

    rlix#42: the port claim is NOT optional once pipelines sync
    concurrently (dedicated-train topology): every cache_owner scans free
    ports from the same base (miles ``RayActor.get_free_port`` starts at
    20000), so two simultaneous sessions deterministically pick the SAME
    rendezvous port, cross-wire their NCCL TCP stores, and crash mid
    ``ncclUniqueId`` exchange. Detached + named so every service instance
    on the cluster shares one claim space; claims die with the Ray
    cluster (consistent with the leak-and-log rule for wedged senders).
    """

    def __init__(self):
        self._claims: dict = {}

    def try_put(self, key, value) -> bool:
        if key in self._claims:
            return False
        self._claims[key] = value
        return True

    def delete(self, key) -> bool:
        self._claims.pop(key, None)
        return True


def _fallback_port_claim_store() -> Any:
    from rlix.protocol.types import RLIX_NAMESPACE

    return _PortClaimStore.options(  # type: ignore[attr-defined]
        name="rlix:miles_port_claims",
        namespace=RLIX_NAMESPACE,
        get_if_exists=True,
        lifetime="detached",
    ).remote()


def _get_shared_storage_actor() -> Any:
    """Resolve the port-claim store: ROLL's SharedStorage when it exists,
    else the rlix-owned fallback (see :class:`_PortClaimStore`).

    Fallback triggers ONLY on the two expected miles-mode signals — ROLL
    unimportable (ImportError) or the SharedStorage actor absent
    (``ray.get_actor`` ValueError). Any OTHER failure propagates: a
    transient/unexpected lookup error must fail the sync fast rather
    than silently split the claim namespace between the real store and
    the fallback (codex impl-r7 medium).
    """
    try:
        try:
            from roll.utils.constants import (  # type: ignore[import-not-found]
                GLOBAL_STORAGE_NAMESPACE,
                STORAGE_NAME,
            )
        except ImportError:
            from roll.distributed.scheduler.storage import (  # type: ignore[import-not-found]
                STORAGE_NAME,
            )
            from roll.utils.constants import GLOBAL_STORAGE_NAMESPACE  # type: ignore[import-not-found]
    except ImportError:
        return _fallback_port_claim_store()
    try:
        return ray.get_actor(STORAGE_NAME, namespace=GLOBAL_STORAGE_NAMESPACE)
    except ValueError:
        # Ray raises ValueError for a named actor that does not exist —
        # the normal miles-mode case (no ROLL control plane).
        return _fallback_port_claim_store()


@dataclasses.dataclass(frozen=True)
class SyncSessionPlan:
    """Frozen RLix-side construction shape; serializes to a plain dict before
    crossing the Ray boundary into MILES.

    Per the cozy-plan §Shared protocol contract, MILES
    ``run_sync_session`` reads this as a mapping (no MILES → RLix
    import dependency). RLix builds the dataclass for validation
    + clarity, then ``dataclasses.asdict`` before
    ``cache_owner_actor.run_sync_session.remote(plan_dict)``.

    Required fields mirror MILES's
    :meth:`MegatronTrainRayActor.run_sync_session` plan-key validator
    so any drift fails fast on either side.
    """

    sync_id: str
    version: int
    group_name: str
    master_addr: str
    master_port: int
    timeout_s: float
    target_handles: dict[int, Any]  # engine_index → SGLangEngineActor handle
    cpu_serialize_local_ranks: frozenset[int]
    broadcast_local_ranks: frozenset[int]
    comm_ranks: dict[int, int]  # engine_index → NCCL rank within the group
    world_size: int

    def as_wire_dict(self) -> dict[str, Any]:
        """Convert to plain dict for the Ray boundary.

        Preserves ``target_handles`` as a dict (Ray pickles actor
        handles fine across actors); ``frozenset`` -> ``list`` so
        the receiving side does not depend on a frozenset import.
        """
        return {
            "sync_id": self.sync_id,
            "version": int(self.version),
            "group_name": self.group_name,
            "master_addr": self.master_addr,
            "master_port": int(self.master_port),
            "timeout_s": float(self.timeout_s),
            "target_handles": dict(self.target_handles),
            "cpu_serialize_local_ranks": list(self.cpu_serialize_local_ranks),
            "broadcast_local_ranks": list(self.broadcast_local_ranks),
            "comm_ranks": dict(self.comm_ranks),
            "world_size": int(self.world_size),
        }


@ray.remote
class MilesModelUpdateService:
    """Per-pipeline MILES selective sync service.

    Constructor (per scope F107 / X2 ctor handle injection):

    - ``pipeline_id``: unique str per pipeline.
    - ``cache_owner_actor``: handle to the MILES ``MegatronTrainRayActor``
      that has been classified as the F18 cache_owner. Service drives
      the single composite ``run_sync_session`` RPC against this handle.
    - ``engine_pool``: handle to the MILES ``EnginePool`` Ray actor.
      Service calls only its read-only entry
      :meth:`get_engine_handles` at sync entry, and the single write
      entry :meth:`set_weight_version` at sync exit.

    The service NEVER calls ``ray.get_actor`` at runtime to look up
    these handles; the driver / coordinator passes them in (Layer 1
    forbidden in the unified plan).
    """

    def __init__(
        self,
        *,
        pipeline_id: str,
        cache_owner_actor,
        engine_pool,
        rollout_num_gpus_per_engine: int = 1,
    ):
        if not isinstance(pipeline_id, str) or not pipeline_id:
            raise ValueError("pipeline_id must be a non-empty str")
        if cache_owner_actor is None:
            raise ValueError("cache_owner_actor handle is required (F107 / X2 injection)")
        if engine_pool is None:
            raise ValueError("engine_pool handle is required")
        # C8 rank accounting input: NCCL group ranks are per-GPU, so each
        # broadcast engine occupies `rollout_num_gpus_per_engine`
        # consecutive ranks (its TP workers). Uniform per pipeline in
        # RLix mode — enforced upstream by the MilesPipeline uniformity
        # startup guard (plan v7); heterogeneous engines are out of
        # scope (plan O6).
        per_engine = int(rollout_num_gpus_per_engine)
        if per_engine < 1:
            raise ValueError(
                f"rollout_num_gpus_per_engine must be >= 1; got {rollout_num_gpus_per_engine}"
            )
        self._rollout_num_gpus_per_engine = per_engine
        self._pipeline_id = pipeline_id
        self._cache_owner_actor = cache_owner_actor
        self._engine_pool = engine_pool
        # ROLL_SELECTIVE_MODEL_UPDATE_TIMEOUT_S env override (default
        # 150s mirrors the existing rlix.pipeline.model_update_service
        # default). Iter 20 enforces this as a single
        # asyncio.wait_for around the whole atomic unit.
        self._timeout_s: float | None = parse_env_timeout_s(
            "ROLL_SELECTIVE_MODEL_UPDATE_TIMEOUT_S", 150.0
        )

    def get_pipeline_id(self) -> str:
        return self._pipeline_id

    async def sync_selected_workers(
        self,
        sync_id: str | None,
        target_engine_indices: set[int] | frozenset[int],
        version: int,
        *,
        broadcast_local_ranks: set[int] | frozenset[int] | None = None,
    ) -> int:
        """F15 / F20 atomic sync unit — sender + finalize + publish.

        Single ``asyncio.wait_for(self._timeout_s)`` covers:
          (a) ``cache_owner_actor.run_sync_session(plan)`` — single composite RPC
              that drives every per-bucket transport (cpu_serialize tmpfs +
              NCCL broadcast, classified via the ``broadcast_local_ranks``
              kwarg below).
          (b) ``finalize_weight_update`` fan-out across receivers.
          (c) ``engine_pool.set_weight_version(version, engine_indices=target)``
              single publish per sync (F21).

        ``version == -1`` is the F40 base path: the cache_owner has already
        built buckets at init Step 4; the transport flow is identical (no
        special-case branch).

        ``broadcast_local_ranks`` is the subset of ``target_engine_indices``
        whose engines need the NCCL broadcast path (non-colocate engines
        whose GPU is outside the train pool). M11.1 RLix mode default is
        all-cpu_serialize, so the kwarg defaults to ``None`` (empty set).

        Returns the published version (echoed for caller logging).
        """
        sync_id = sync_id or f"miles-sync-{uuid.uuid4().hex}"
        target = frozenset(int(i) for i in target_engine_indices)
        if not target:
            logger.info(
                "[MilesModelUpdateService] sync_selected_workers no-op "
                "pipeline_id=%s sync_id=%s (empty target set)",
                self._pipeline_id,
                sync_id,
            )
            return int(version)

        broadcast_set = frozenset(int(i) for i in (broadcast_local_ranks or ()))
        if not broadcast_set.issubset(target):
            raise ValueError(
                f"broadcast_local_ranks={sorted(broadcast_set)} must be a subset "
                f"of target_engine_indices={sorted(target)}"
            )
        cpu_serialize_set = target - broadcast_set

        # R06-F1: track every Ray ObjectRef issued by this atomic unit so
        # an asyncio.wait_for timeout (or any other cancellation) can fan
        # out ray.cancel on them. Scope of what cancel can actually do
        # (Ray actor-task semantics): QUEUED tasks are cancelled and never
        # start; a task already EXECUTING on the sync cache_owner /
        # engine_pool actors cannot be interrupted (Ray only sets a
        # cooperative is_canceled() flag that miles does not poll), so a
        # running run_sync_session keeps holding cache_owner._cache_lock
        # until it finishes and the next sync queues behind it. Preventing
        # the queued follow-up RPCs (finalize / set_weight_version /
        # try_put) from firing after a timeout is the effective win here.
        inflight_refs: list = []
        # Carries the (addr, port) claim out of the atomic unit so the
        # cancellation handlers below can still release it.
        port_claim_holder: list = []
        # Set (appended) the moment the run_sync_session ref RESOLVES —
        # success or error alike, the sender's finally has run by then
        # (teardown ack). Distinguishes a truly wedged sender from a
        # cancellation that landed during the post-resolution claim
        # release await (codex impl-r1 medium).
        sender_resolved_holder: list = []

        async def _run() -> int:
            return await self._run_atomic_unit(
                sync_id=sync_id,
                target=target,
                version=int(version),
                cpu_serialize_set=cpu_serialize_set,
                broadcast_set=broadcast_set,
                inflight_refs=inflight_refs,
                port_claim_holder=port_claim_holder,
                sender_resolved_holder=sender_resolved_holder,
            )

        try:
            if self._timeout_s is None or self._timeout_s <= 0:
                return await _run()
            return await asyncio.wait_for(_run(), timeout=float(self._timeout_s))
        except asyncio.TimeoutError:
            self._cancel_inflight(inflight_refs, reason="wait_for timeout")
            self._finalize_port_claim_on_abort(
                port_claim_holder,
                has_broadcast=bool(broadcast_set),
                sender_resolved=bool(sender_resolved_holder),
                reason="wait_for timeout",
            )
            raise
        except asyncio.CancelledError:
            # Outer cancellation (caller cancelled sync_selected_workers
            # task) — propagate after firing ray.cancel so we don't leak
            # inflight Ray work either.
            self._cancel_inflight(inflight_refs, reason="task cancelled")
            self._finalize_port_claim_on_abort(
                port_claim_holder,
                has_broadcast=bool(broadcast_set),
                sender_resolved=bool(sender_resolved_holder),
                reason="task cancelled",
            )
            raise

    def _cancel_inflight(self, inflight_refs: list, *, reason: str) -> None:
        if not inflight_refs:
            return
        logger.warning(
            "[MilesModelUpdateService] cancelling %d inflight ObjectRefs "
            "pipeline_id=%s reason=%s",
            len(inflight_refs),
            self._pipeline_id,
            reason,
        )
        for ref in inflight_refs:
            try:
                # force=False is the ONLY mode Ray allows for actor tasks —
                # force=True raises ValueError before cancelling anything
                # (docs: "Only force=False is allowed for an Actor Task"),
                # which made this whole fan-out a silent no-op. force=False
                # cancels queued tasks; executing tasks on sync actors run
                # to completion (see the R06-F1 note in
                # sync_selected_workers).
                ray.cancel(ref, force=False)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "ray.cancel failed pipeline_id=%s reason=%s exc=%r",
                    self._pipeline_id,
                    reason,
                    exc,
                )
        inflight_refs.clear()

    async def _run_atomic_unit(
        self,
        *,
        sync_id: str,
        target: frozenset[int],
        version: int,
        cpu_serialize_set: frozenset[int],
        broadcast_set: frozenset[int],
        inflight_refs: list,
        port_claim_holder: list,
        sender_resolved_holder: list,
    ) -> int:
        # Each .remote() is captured into inflight_refs BEFORE we await
        # so the outer cancellation handler can fire ray.cancel(force=True)
        # on every dispatched ref (R06-F1).
        # (1) Read-only entry: fetch per-engine handles from the engine pool.
        handles_ref = self._engine_pool.get_engine_handles.remote(sorted(target))
        inflight_refs.append(handles_ref)
        handles: dict[int, Any] = await _ray_get(handles_ref)
        if set(handles.keys()) != set(target):
            raise RuntimeError(
                f"engine pool returned handles {sorted(handles.keys())}; "
                f"requested {sorted(target)} (lossy snapshot)"
            )

        # (2) Build the wire-format plan dict.
        plan, port_claim = await self._build_plan(
            sync_id=sync_id,
            version=version,
            target_handles=handles,
            cpu_serialize_set=cpu_serialize_set,
            broadcast_set=broadcast_set,
            inflight_refs=inflight_refs,
        )
        if port_claim is not None:
            port_claim_holder.append(port_claim)

        # (3) Single composite RPC into the cache_owner. F04 invariant
        #     means run_sync_session is the ONLY top-level Ray method
        #     used for transport.
        sync_ref = self._cache_owner_actor.run_sync_session.remote(plan)
        inflight_refs.append(sync_ref)
        try:
            actual_version = await _ray_get(sync_ref)
        except asyncio.CancelledError:
            # Service session deadline fired while the sender ref was
            # UNRESOLVED (wedged sender). Do NOT dispatch a claim delete
            # here — the NCCL TCP store behind master_port may still be
            # bound; leak-vs-release is decided by the outer handler
            # (_finalize_port_claim_on_abort, C6 ownership rule).
            raise
        except Exception:
            # Sender ref RESOLVED with an error: the sender's own finally
            # has already run its teardown (teardown ack) — releasing the
            # claim is safe.
            sender_resolved_holder.append(True)
            if port_claim is not None:
                await self._release_port_claim(
                    master_addr=port_claim[0],
                    master_port=port_claim[1],
                    storage=port_claim[2],
                    inflight_refs=inflight_refs,
                )
                port_claim_holder.clear()
            raise
        else:
            # Success: teardown ack via normal return.
            sender_resolved_holder.append(True)
            if port_claim is not None:
                await self._release_port_claim(
                    master_addr=port_claim[0],
                    master_port=port_claim[1],
                    storage=port_claim[2],
                    inflight_refs=inflight_refs,
                )
                port_claim_holder.clear()
        if actual_version is not None and int(actual_version) != int(version):
            # The cache owner served a newer step than requested (single-
            # ready-slot supersession, see run_sync_session). Publish the
            # version that was ACTUALLY synced, not the stale request.
            logger.warning(
                "[MilesModelUpdateService] sync_id=%s requested version=%s but "
                "cache served version=%s — publishing the served version",
                sync_id, version, actual_version,
            )
            version = int(actual_version)

        # (4) Finalize fan-out. F21: per-bucket payload had no version;
        #     finalize_weight_update on every receiver flushes pending
        #     work so update_weight_version below is observed at the
        #     next prefill.
        # (4.pre, rlix-mode safety) quiesce each engine before
        # finalize_weight_update. ``finalize_weight_update`` invokes
        # SGLang's ``/flush_cache``, which refuses (400) while ANY request
        # is queued or running. ``pause_generation(mode="retract")`` alone
        # is NOT enough: retract parks the fully-async rollout's in-flight
        # straggler back INTO the queue, and a paused scheduler never
        # drains it — flush_cache then 400s until its 60-attempt timeout
        # and raises, killing the sync (observed 2026-07-09 on the
        # fork-baseline image, single-pipeline smoke, rollout_id=0).
        #
        # Sequence (mirrors the shrink path, rollout.py:977-1023):
        #   abort_all_requests  -> queue+running cleared; aborted samples
        #                          come back Status.ABORTED and the rollout
        #                          layer recycles them through the data
        #                          buffer for a fresh dispatch (they are
        #                          NOT counted toward the batch target, so
        #                          no sample-accounting hang)
        #   is_idle poll        -> abort is processed asynchronously by the
        #                          scheduler; wait for it to actually drain
        #   pause_generation    -> stop new batch dispatch so flush_cache
        #                          meets an idle, quiescent engine
        try:
            abort_refs = [h.abort_all_requests.remote() for h in handles.values()]
            inflight_refs.extend(abort_refs)
            await _ray_get(abort_refs)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[MilesModelUpdateService] abort_all_requests pre-finalize failed: %r", exc
            )
        idle_deadline = time.time() + 10.0
        while time.time() < idle_deadline:
            try:
                verdicts = await _ray_get([h.is_idle.remote() for h in handles.values()])
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "[MilesModelUpdateService] is_idle poll pre-finalize failed: %r", exc
                )
                break
            if all(verdicts):
                break
            await asyncio.sleep(0.2)
        else:
            logger.warning(
                "[MilesModelUpdateService] engines not idle 10s after abort; "
                "finalize may hit flush_cache timeouts"
            )
        try:
            pause_refs = [h.pause_generation.remote(mode="retract") for h in handles.values()]
            inflight_refs.extend(pause_refs)
            await _ray_get(pause_refs)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[MilesModelUpdateService] pause_generation pre-finalize failed: %r", exc
            )
        finalize_refs = [h.finalize_weight_update.remote() for h in handles.values()]
        inflight_refs.extend(finalize_refs)
        try:
            await _ray_get(finalize_refs)
        finally:
            # (4.post) resume the engines so subsequent generate calls work.
            try:
                cont_refs = [h.continue_generation.remote() for h in handles.values()]
                inflight_refs.extend(cont_refs)
                await _ray_get(cont_refs)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "[MilesModelUpdateService] continue_generation post-finalize failed: %r", exc
                )

        # (5) Single version publish (F21). Pipeline / coordinator MUST
        #     NOT call this directly — only the service does.
        publish_ref = self._engine_pool.set_weight_version.remote(
            int(version), engine_indices=sorted(target)
        )
        inflight_refs.append(publish_ref)
        await _ray_get(publish_ref)
        logger.info(
            "[MilesModelUpdateService] sync_selected_workers_done pipeline_id=%s "
            "sync_id=%s version=%s targets=%s cpu_serialize=%s broadcast=%s",
            self._pipeline_id,
            sync_id,
            version,
            sorted(target),
            sorted(cpu_serialize_set),
            sorted(broadcast_set),
        )
        return int(version)

    async def _build_plan(
        self,
        *,
        sync_id: str,
        version: int,
        target_handles: dict[int, Any],
        cpu_serialize_set: frozenset[int],
        broadcast_set: frozenset[int],
        inflight_refs: list,
    ) -> tuple[dict[str, Any], tuple[str, int] | None]:
        # F26 / C16: master_port != 0. Claim a free port from the
        # cache_owner actor (not 0; not picked by the receiver) and
        # publish it via the SharedStorage singleton so concurrent
        # service instances can avoid collisions.
        master_addr_ref = self._cache_owner_actor.get_node_ip.remote()
        master_port_ref = self._cache_owner_actor.get_free_port.remote()
        inflight_refs.append(master_addr_ref)
        inflight_refs.append(master_port_ref)
        master_addr_raw, master_port_raw = await _ray_get(
            [master_addr_ref, master_port_ref]
        )
        master_addr = str(master_addr_raw)
        master_port = int(master_port_raw)
        if master_port <= 0:
            raise RuntimeError(
                f"cache_owner.get_free_port returned non-positive {master_port}"
            )
        # SharedStorage atomic port claim — mirrors the pattern in
        # rlix.pipeline.model_update_service. ``try_put`` returns
        # False if the key already exists, which we treat as a
        # collision and re-pick. Bound the retry budget so a stuck
        # claim can't hang the sync.
        # Claim store resolution is NOT optional and NOT skippable
        # (codex impl-r7): an unexpected lookup failure propagates and
        # fails this sync fast instead of running unprotected (the old
        # skip path let concurrent sessions collide on the deterministic
        # get_free_port scan — the disjoint-topology crash).
        shared_storage = _get_shared_storage_actor()

        # The claim tuple carries the ACCEPTING store handle so release
        # always deletes from the same store that granted the claim —
        # never a re-lookup that might resolve differently (codex
        # impl-r7).
        port_claim: tuple[str, int, Any] | None = None
        if shared_storage is not None:
            for attempt in range(8):
                claim_key = f"MASTER_ADDR_PORT:{master_addr}:{master_port}"
                try_put_ref = shared_storage.try_put.remote(claim_key, self._pipeline_id)
                inflight_refs.append(try_put_ref)
                claimed = bool(await _ray_get(try_put_ref))
                if claimed:
                    port_claim = (master_addr, master_port, shared_storage)
                    break
                # Collision — pick another free port and re-try. The
                # claimed port is only RESERVED (not yet OS-bound) by the
                # winning session, so miles' deterministic free-port scan
                # would return the very same value forever; force the
                # scan to start PAST the contested port (rlix#42 fix for
                # the concurrent-sync rendezvous collision).
                next_port_ref = self._cache_owner_actor.get_free_port.remote(
                    start_port=master_port + 1
                )
                inflight_refs.append(next_port_ref)
                next_port = int(await _ray_get(next_port_ref))
                # Always advance master_port to the new pick to avoid
                # burning a budget slot on the same key (R06-F4).
                if next_port == master_port:
                    # get_free_port returned the same value; tiny
                    # back-off + retry on a fresh try_put round.
                    await asyncio.sleep(0.05)
                master_port = next_port
            else:
                raise RuntimeError(
                    "SharedStorage port-claim retry budget exhausted "
                    f"(pipeline_id={self._pipeline_id} addr={master_addr} "
                    f"last_port={master_port} attempts=8); release stale "
                    "claims before retrying."
                )

        # Per-engine NCCL rank_offset within the dynamic broadcast group
        # (C8): ranks are per-GPU, not per-engine. cache_owner is rank 0;
        # each broadcast engine occupies `per_engine` consecutive ranks
        # (its TP workers — SGLang's init_weights_update_group registers
        # tp_size ranks starting at rank_offset), so engine offsets form
        # a cursor with uniform stride. per_engine == 1 degenerates to
        # the dense 1..N assignment.
        per_engine = self._rollout_num_gpus_per_engine
        comm_ranks: dict[int, int] = {}
        cursor = 1
        for idx in sorted(broadcast_set):
            comm_ranks[idx] = cursor
            cursor += per_engine
        # cpu_serialize engines are not in the broadcast group; they
        # never enter setup_collective_group. Comm-rank assignment is
        # ignored for them but kept in the dict for plan-shape
        # uniformity (run_sync_session reads it conditionally).
        for idx in cpu_serialize_set:
            comm_ranks.setdefault(idx, 0)

        # world_size = 1 (sender) + per-GPU ranks of every broadcast
        # engine == the final cursor value.
        world_size = cursor if broadcast_set else 1

        plan = SyncSessionPlan(
            sync_id=sync_id,
            version=int(version),
            group_name=f"miles_{self._pipeline_id}_{sync_id}",
            master_addr=master_addr,
            master_port=master_port,
            timeout_s=float(self._timeout_s or 0.0),
            target_handles=dict(target_handles),
            cpu_serialize_local_ranks=cpu_serialize_set,
            broadcast_local_ranks=broadcast_set,
            comm_ranks=comm_ranks,
            world_size=int(world_size),
        )
        return plan.as_wire_dict(), port_claim

    def _finalize_port_claim_on_abort(
        self,
        port_claim_holder: list,
        *,
        has_broadcast: bool,
        sender_resolved: bool,
        reason: str,
    ) -> None:
        """C6 port-claim ownership on the abort path (plan v4/v7).

        cpu_serialize-only sessions keep the historical release-on-abort:
        no NCCL TCP store ever bound the port, so deleting the claim is
        harmless. A broadcast session whose sender ref already RESOLVED
        (teardown ack) but got cancelled during the claim-release await
        also releases — fire-and-forget — since the TCP store is already
        retired (codex impl-r1 medium). Only the truly wedged sender
        (broadcast leg + unresolved ref) intentionally LEAKS the claim:
        it may still hold a live TCP store on ``master_port``, and
        handing the port to a concurrent session would collide
        (ROLL-backend precedent: leak is safer than collision). Fresh
        per-session ``get_free_port`` picks keep later sessions safe; the
        stale key dies with the SharedStorage actor.
        """
        if not port_claim_holder:
            return
        if not has_broadcast or sender_resolved:
            self._release_port_claim_nowait(port_claim_holder)
            return
        master_addr, master_port, _storage = port_claim_holder.pop()
        logger.error(
            "[MilesModelUpdateService] WEDGED-SENDER PORT-CLAIM LEAK "
            "pipeline_id=%s addr=%s port=%s reason=%s: claim intentionally NOT "
            "released (possibly-live NCCL TCP store); stale "
            "MASTER_ADDR_PORT key persists until SharedStorage restart.",
            self._pipeline_id,
            master_addr,
            master_port,
            reason,
        )

    def _release_port_claim_nowait(self, port_claim_holder: list) -> None:
        """Fire-and-forget release used on the cancellation path.

        An awaited release would itself be cancelled by ``wait_for`` (and
        ``CancelledError`` is a ``BaseException``, so the ``except Exception``
        in :meth:`_release_port_claim` would not catch it). A bare
        ``.remote()`` still dispatches the delete on the actor.
        """
        if not port_claim_holder:
            return
        master_addr, master_port, storage = port_claim_holder.pop()
        try:
            storage.delete.remote(f"MASTER_ADDR_PORT:{master_addr}:{int(master_port)}")
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "MilesModelUpdateService: failed to release port claim "
                "master_addr=%s master_port=%s: %r",
                master_addr,
                master_port,
                exc,
            )

    async def _release_port_claim(
        self,
        *,
        master_addr: str,
        master_port: int,
        storage: Any,
        inflight_refs: list,
    ) -> None:
        try:
            # Delete from the SAME store that accepted the claim (codex
            # impl-r7) — never re-resolve, which could pick a different
            # backend under degraded lookup conditions.
            claim_key = f"MASTER_ADDR_PORT:{master_addr}:{int(master_port)}"
            delete_ref = storage.delete.remote(claim_key)
            inflight_refs.append(delete_ref)
            await _ray_get(delete_ref)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "MilesModelUpdateService: failed to release port claim "
                "master_addr=%s master_port=%s: %r",
                master_addr,
                master_port,
                exc,
            )


async def _ray_get(refs):
    """``await``able wrapper around ``ray.get`` so the timeout-bounded
    ``asyncio.wait_for`` in :meth:`sync_selected_workers` can cancel
    the surrounding task.

    Ray's ObjectRefs are already awaitable in newer versions, so we
    just delegate.
    """
    if isinstance(refs, list):
        return await asyncio.gather(*refs)
    return await refs


__all__ = ["SyncSessionPlan", "MilesModelUpdateService"]
