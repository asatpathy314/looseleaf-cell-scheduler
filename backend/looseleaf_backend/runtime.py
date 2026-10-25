# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
from __future__ import annotations

import builtins
import importlib
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Iterable, Optional

import logging

LOGGER = logging.getLogger("looseleaf.runtime")


@dataclass(frozen=True)
class VarState:
    object_id: str
    version: int
    updated_at: float


class StateStore:
    def get_var(self, session_key: str, name: str) -> Optional[VarState]:
        raise NotImplementedError

    def set_var(self, session_key: str, name: str, object_id: str) -> VarState:
        raise NotImplementedError

    def delete_var(self, session_key: str, name: str) -> Optional[VarState]:
        """Delete a single variable entry. Returns the deleted VarState or None."""
        raise NotImplementedError

    def cleanup_session(self, session_key: str) -> list[tuple[str, str]]:
        """
        Clean up all variables for a session.
        Returns list of (var_name, object_id) tuples that were deleted.
        """
        raise NotImplementedError


class ObjectStore:
    def put(self, obj: Any, pin_keys: Optional[list[str]] = None) -> str:
        raise NotImplementedError

    def get(self, object_id: str, pin_key: Optional[str] = None) -> Optional[Any]:
        raise NotImplementedError

    def unpin(self, key: str) -> None:
        """Unpin an object by its key (var_key or object_id)."""
        pass  # Default no-op for stores that don't need pinning

    def unpin_prefix(self, prefix: str) -> int:
        """Unpin every key starting with ``prefix``; return the count.
        Session close uses this to drop all of a session's pins (unit
        blob pins ``{session_key}:su:unit:{uid}:g{gen}`` included) in
        one sweep. Default no-op for stores without pinning.
        """
        return 0


class ObjectRefWrapper:
    """Wrapper to prevent Ray from auto-resolving ObjectRefs.

    When you pass an ObjectRef directly to a Ray actor method, Ray
    automatically calls ray.get() on it before passing it to the method.
    By wrapping the ObjectRef in a regular object, we prevent this
    auto-resolution behavior.
    """

    def __init__(self, ref: Any) -> None:
        self.ref = ref


class RayObjectRefStore:
    """Actor that holds ObjectRefs to prevent garbage collection.

    This actor stores ObjectRefs (wrapped to prevent auto-resolution)
    so that objects remain accessible across different workers.

    IMPORTANT: This actor is single-threaded by default.  Any method
    that blocks (e.g. ray.get without timeout) will deadlock ALL
    subsequent method calls (pin, get_wrapped_ref, unpin).
    """

    def __init__(self) -> None:
        self._refs: dict[str, Any] = {}

    def pin(self, key: str, wrapped_ref: ObjectRefWrapper) -> bool:
        """Store an ObjectRef with the given key.

        The wrapped_ref must be an ObjectRefWrapper to prevent
        Ray from auto-resolving it.
        """
        if isinstance(wrapped_ref, ObjectRefWrapper):
            self._refs[key] = wrapped_ref.ref
        else:
            # Fallback: if somehow we got a raw value, store it directly
            self._refs[key] = wrapped_ref
        return True

    def unpin(self, key: str) -> None:
        self._refs.pop(key, None)

    def unpin_prefix(self, prefix: str) -> int:
        """Drop every pin whose key starts with ``prefix``.

        One actor message for a whole session's pins — the caller must
        not iterate keys over the wire. Returns the number dropped.
        """
        matched = [k for k in self._refs if k.startswith(prefix)]
        for k in matched:
            self._refs.pop(k, None)
        return len(matched)

    def get_ref(self, key: str) -> Any:
        """Return the stored ObjectRef for the given key."""
        return self._refs.get(key)

    def get_value(self, key: str, timeout: float = 10.0) -> Any:
        """Two-hop: actor deserializes and re-serializes the value back.

        NOTE: This deserializes inside the actor process, which may lack
        packages (e.g. trl, peft, transformers).  Prefer get_wrapped_ref
        (Level 1) which deserializes in the caller's process.

        A timeout is REQUIRED to prevent deadlocking the actor — a blocked
        ray.get() would freeze all subsequent pin/unpin/get calls.
        """
        ref = self._refs.get(key)
        if ref is None:
            return None
        import ray

        return ray.get(ref, timeout=timeout)

    def get_wrapped_ref(self, key: str) -> Any:
        """One-hop: return wrapped ObjectRef, caller does ray.get() locally."""
        ref = self._refs.get(key)
        if ref is None:
            return None
        return ObjectRefWrapper(ref)


def _is_actor_exists_error(exc: Exception) -> bool:
    try:
        from ray.exceptions import ActorAlreadyExistsError

        if isinstance(exc, ActorAlreadyExistsError):
            return True
    except Exception:
        pass
    return "ActorAlreadyExistsError" in str(exc)


class InMemoryStateStore(StateStore):
    def __init__(self) -> None:
        self._data: dict[str, dict[str, VarState]] = {}

    def get_var(self, session_key: str, name: str) -> Optional[VarState]:
        return self._data.get(session_key, {}).get(name)

    def set_var(self, session_key: str, name: str, object_id: str) -> VarState:
        session = self._data.setdefault(session_key, {})
        previous = session.get(name)
        version = 1 if previous is None else previous.version + 1
        state = VarState(
            object_id=object_id,
            version=version,
            updated_at=time.time(),
        )
        session[name] = state
        return state

    def delete_var(self, session_key: str, name: str) -> Optional[VarState]:
        session = self._data.get(session_key)
        if session is None:
            return None
        return session.pop(name, None)

    def cleanup_session(self, session_key: str) -> list[tuple[str, str]]:
        """Clean up all variables for a session. Returns (var_name, object_id) tuples."""
        session = self._data.pop(session_key, {})
        return [(name, state.object_id) for name, state in session.items()]


class InMemoryObjectStore(ObjectStore):
    def __init__(self) -> None:
        self._objects: dict[str, Any] = {}

    def put(self, obj: Any) -> str:
        object_id = uuid.uuid4().hex
        self._objects[object_id] = obj
        return object_id

    def get(self, object_id: str) -> Optional[Any]:
        return self._objects.get(object_id)


class RedisStateStore(StateStore):
    def __init__(
        self,
        *,
        redis_client: Any,
        prefix: str = "looseleaf",
        ttl_seconds: Optional[int] = None,
    ) -> None:
        self._redis = redis_client
        self._prefix = prefix
        self._ttl_seconds = ttl_seconds

    @classmethod
    def from_env(cls) -> RedisStateStore:
        import redis

        from looseleaf_backend._redis import client_from_env

        client = client_from_env()
        # Key namespace is a code constant (09-config-contract 1.3);
        # no TTL — state is cleaned up explicitly at session end.
        return cls(redis_client=client, prefix="looseleaf", ttl_seconds=None)

    def _key(self, session_key: str, name: str) -> str:
        return f"{self._prefix}:{session_key}:{name}"

    def _decode(self, payload: Any) -> Optional[VarState]:
        if payload is None:
            return None
        if isinstance(payload, bytes):
            payload = payload.decode("utf-8")
        try:
            data = json.loads(payload)
        except Exception:
            return None
        try:
            return VarState(
                object_id=str(data["object_id"]),
                version=int(data["version"]),
                updated_at=float(data["updated_at"]),
            )
        except Exception:
            return None

    def get_var(self, session_key: str, name: str) -> Optional[VarState]:
        key = self._key(session_key, name)
        return self._decode(self._redis.get(key))

    def set_var(self, session_key: str, name: str, object_id: str) -> VarState:
        key = self._key(session_key, name)
        previous = self._decode(self._redis.get(key))
        version = 1 if previous is None else previous.version + 1
        state = VarState(
            object_id=object_id,
            version=version,
            updated_at=time.time(),
        )
        payload = json.dumps(
            {
                "object_id": state.object_id,
                "version": state.version,
                "updated_at": state.updated_at,
            }
        )
        self._redis.set(key, payload)
        if self._ttl_seconds is not None:
            self._redis.expire(key, self._ttl_seconds)
        return state

    def delete_var(self, session_key: str, name: str) -> Optional[VarState]:
        key = self._key(session_key, name)
        state = self._decode(self._redis.get(key))
        if state is not None:
            self._redis.delete(key)
        return state

    def cleanup_session(self, session_key: str) -> list[tuple[str, str]]:
        """Clean up all variables for a session using Redis SCAN.

        Returns list of (var_name, object_id) tuples.
        """
        pattern = f"{self._prefix}:{session_key}:*"
        # Prefix to strip: "looseleaf:session:xxx:" → extract var_name
        key_prefix = f"{self._prefix}:{session_key}:"
        prefix_len = len(key_prefix)

        results: list[tuple[str, str]] = []
        cursor = 0

        while True:
            cursor, keys = self._redis.scan(cursor, match=pattern, count=100)
            if keys:
                values = self._redis.mget(keys)
                for key, value in zip(keys, values):
                    key_str = key.decode("utf-8") if isinstance(key, bytes) else key
                    var_name = key_str[prefix_len:]
                    state = self._decode(value)
                    if state:
                        results.append((var_name, state.object_id))
                self._redis.delete(*keys)
            if cursor == 0:
                break

        LOGGER.info(
            "State cleanup: session_key=%s deleted=%d pattern=%s",
            session_key,
            len(results),
            pattern,
        )
        return results


class RayObjectStore(ObjectStore):
    """Ray-based object store for sharing objects across workers.

    Supports two connection modes:
    - Cluster mode (recommended): address like "172.17.0.1:6380" or "auto"
      Objects can be shared directly across all workers in the cluster.
    - Client mode: address like "ray://172.17.0.1:10001"
      Objects are bound to the client session that created them.
      Cross-client sharing requires the actor-based fallback.
    """

    def __init__(
        self,
        *,
        address: Optional[str] = None,
        namespace: Optional[str] = None,
    ) -> None:
        # Store params for lazy init.  We do NOT call ray.init() or
        # ray.get_actor() here because this constructor runs at module-import
        # time.  In a Zygote-forked child the parent's Ray C++ state is
        # invalid; any Ray API call would segfault.  All Ray work is deferred
        # to _ensure_initialized(), which is called on the first real put/get.
        self._address = address
        self._namespace = namespace
        self._ref_store_name = os.getenv(
            "LOOSELEAF_RAY_REF_STORE_NAME",
            "looseleaf_ref_store",
        )
        self._local_refs: dict[str, Any] = {}
        self._ray: Any = None
        self._ref_store: Any = None
        self._client_mode = False
        self._initialized = False
        self._init_lock = threading.Lock()

    def _ensure_initialized(self) -> None:
        """Lazily initialize the Ray connection and ref-store actor."""
        if self._initialized:
            return
        with self._init_lock:
            if self._initialized:
                return
            self._do_init()

    def _do_init(self) -> None:

        import time as _time
        _t0 = _time.perf_counter()

        import ray

        if not ray.is_initialized():
            try:
                ray.init(
                    address=self._address,
                    namespace=self._namespace,
                    ignore_reinit_error=True,
                    logging_level="ERROR",
                )
            except Exception as init_err:
                LOGGER.warning(
                    "Ray init with address=%s failed: %s. "
                    "If running in Docker, ensure the address is reachable "
                    "from inside the container (use 172.17.0.1 instead of 127.0.0.1).",
                    self._address,
                    init_err,
                )
                raise

        # Detect connection mode: client mode uses ray:// prefix
        try:
            import ray._private.client_mode_hook as client_mode_hook

            enabled = client_mode_hook.is_client_mode_enabled
            if callable(enabled):
                enabled = enabled()
            self._client_mode = bool(enabled)
        except Exception:
            pass

        mode_str = "client" if self._client_mode else "cluster"
        LOGGER.info(
            "Ray connection: mode=%s address=%s namespace=%s version=%s",
            mode_str,
            self._address or os.getenv("LOOSELEAF_RAY_ADDRESS"),
            self._namespace,
            getattr(ray, "__version__", "unknown"),
        )

        if self._client_mode:
            LOGGER.warning(
                "Ray client mode detected. Cross-worker object sharing may "
                "have performance overhead. For best performance, use cluster "
                "mode with address like '172.17.0.1:6380' instead of 'ray://...'"
            )

        _t_init = _time.perf_counter()
        self._ray = ray
        self._ref_store = self._init_ref_store()
        _t_ref = _time.perf_counter()

        LOGGER.debug(f"[RAY-LAZY-INIT] ray_init={(_t_init-_t0)*1000:.0f}ms "
            f"ref_store={(_t_ref-_t_init)*1000:.0f}ms "
            f"total={(_t_ref-_t0)*1000:.0f}ms",
            flush=True,
        )
        self._initialized = True

    @classmethod
    def from_env(cls) -> RayObjectStore:
        address = os.getenv("LOOSELEAF_RAY_ADDRESS")
        # Use a consistent default namespace to ensure server and workers share the same actor
        namespace = os.getenv("LOOSELEAF_RAY_NAMESPACE", "looseleaf")
        return cls(address=address, namespace=namespace)

    def _get_actor(self, name: str) -> Any:
        if self._namespace:
            return self._ray.get_actor(name, namespace=self._namespace)
        return self._ray.get_actor(name)

    def _init_ref_store(self) -> Optional[Any]:
        name = self._ref_store_name
        try:
            return self._get_actor(name)
        except Exception:
            pass
        try:
            RefStore = self._ray.remote(num_cpus=0, max_concurrency=8)(RayObjectRefStore)
            if self._namespace:
                try:
                    return RefStore.options(
                        name=name,
                        namespace=self._namespace,
                        lifetime="detached",
                    ).remote()
                except Exception as exc:
                    if _is_actor_exists_error(exc):
                        return self._get_actor(name)
                    return RefStore.options(
                        name=name,
                        namespace=self._namespace,
                    ).remote()
            try:
                return RefStore.options(name=name, lifetime="detached").remote()
            except Exception as exc:
                if _is_actor_exists_error(exc):
                    return self._get_actor(name)
                return RefStore.options(name=name).remote()
        except Exception as exc:
            if _is_actor_exists_error(exc):
                try:
                    return self._get_actor(name)
                except Exception:
                    pass
            try:
                return self._get_actor(name)
            except Exception:
                LOGGER.exception("Ray ref store unavailable")
                return None

    def _pin(self, pin_keys: list[str], obj_ref: Any) -> None:
        """Pin an ObjectRef in the actor under the given keys.

        Args:
            pin_keys: Keys to pin under (var_keys like "session:x:var_name").
                      Using var_key instead of object_id means re-committing
                      the same variable overwrites the old ref automatically.
            obj_ref: The Ray ObjectRef to pin.
        """
        # Keep a local reference to prevent immediate GC in the owner process.
        # Key by the first pin_key (var_key) — overwrite on re-commit.
        for key in pin_keys:
            self._local_refs[key] = obj_ref
        self._ensure_initialized()
        if self._ref_store is None:
            LOGGER.warning("Ray object pin skipped (no ref_store): keys=%s", pin_keys[:3])
            return
        wrapped = ObjectRefWrapper(obj_ref)
        for key in pin_keys:
            try:
                self._ray.get(self._ref_store.pin.remote(key, wrapped))
                LOGGER.debug("Ray object pin ok: key=%s", key)
            except (Exception, SystemExit) as exc:
                if isinstance(exc, Exception) and _is_actor_exists_error(exc):
                    try:
                        self._ref_store = self._get_actor(self._ref_store_name)
                        self._ray.get(self._ref_store.pin.remote(key, wrapped))
                        LOGGER.debug("Ray object pin ok (after reconnect): key=%s", key)
                        continue
                    except (Exception, SystemExit) as inner_exc:
                        LOGGER.exception("Ray object pin failed after reconnect: key=%s error=%s", key, inner_exc)
                LOGGER.debug(f"[RAY-PIN] FAILED: key={key[:50]} error={type(exc).__name__}: {exc}")
                LOGGER.exception("Ray object pin failed: key=%s error=%s", key, exc)

    def unpin(self, key: str) -> None:
        """Unpin by key (var_key like 'session:x:var_name')."""
        self._local_refs.pop(key, None)
        self._ensure_initialized()
        if self._ref_store is None:
            return
        try:
            self._ref_store.unpin.remote(key)
        except Exception as exc:
            if _is_actor_exists_error(exc):
                try:
                    self._ref_store = self._get_actor(self._ref_store_name)
                    self._ref_store.unpin.remote(key)
                    return
                except Exception:
                    pass
            LOGGER.exception("Ray object unpin failed: key=%s", key)

    def unpin_prefix(self, prefix: str) -> int:
        """Unpin every key starting with ``prefix`` (one actor call).

        Best-effort: returns the actor-reported count, or 0 when the
        store is unreachable. Requires the ref-store actor to have been
        created from a build that has ``unpin_prefix`` (flag-day: the
        stack restart that deploys this code recreates the actor).
        """
        for k in [
            k for k in self._local_refs if k.startswith(prefix)
        ]:
            self._local_refs.pop(k, None)
        self._ensure_initialized()
        if self._ref_store is None:
            return 0
        try:
            return int(
                self._ray.get(
                    self._ref_store.unpin_prefix.remote(prefix),
                    timeout=30,
                )
            )
        except Exception as exc:
            if _is_actor_exists_error(exc):
                try:
                    self._ref_store = self._get_actor(self._ref_store_name)
                    return int(
                        self._ray.get(
                            self._ref_store.unpin_prefix.remote(prefix),
                            timeout=30,
                        )
                    )
                except Exception:
                    pass
            LOGGER.exception(
                "Ray object unpin_prefix failed: prefix=%s", prefix,
            )
            return 0

    def _ref_from_hex(self, object_id: str) -> Any:
        """Reconstruct an ObjectRef from its hex/base64 representation.

        In cluster mode, we use the standard ObjectRef.from_hex().
        In client mode, we handle the b64: prefix for ClientObjectRef.
        """
        self._ensure_initialized()
        # Handle base64-encoded client refs (legacy client mode format)
        if object_id.startswith("b64:"):
            try:
                import base64
                from ray.util.client.common import ClientObjectRef

                return ClientObjectRef.from_binary(
                    base64.b64decode(object_id[4:])
                )
            except Exception:
                LOGGER.debug(
                    "Failed to decode b64 ClientObjectRef: %s", object_id[:50]
                )

        # In cluster mode, use standard ObjectRef
        if not self._client_mode:
            object_ref_type = getattr(self._ray, "ObjectRef", None)
            if object_ref_type is None:
                object_ref_type = getattr(self._ray._raylet, "ObjectRef", None)
            if object_ref_type is None:
                raise RuntimeError("Ray ObjectRef type is unavailable")
            if hasattr(object_ref_type, "from_hex"):
                try:
                    return object_ref_type.from_hex(object_id)
                except NotImplementedError:
                    # Fall through to bytes.fromhex() fallback
                    pass
            return object_ref_type(bytes.fromhex(object_id))

        # Client mode: try ClientObjectRef
        try:
            from ray.util.client.common import ClientObjectRef

            return ClientObjectRef.from_hex(object_id)
        except Exception:
            pass

        # Fallback to standard ObjectRef
        object_ref_type = getattr(self._ray, "ObjectRef", None)
        if object_ref_type is None:
            object_ref_type = getattr(self._ray._raylet, "ObjectRef", None)
        if object_ref_type is None:
            raise RuntimeError("Ray ObjectRef type is unavailable")
        if hasattr(object_ref_type, "from_hex"):
            try:
                return object_ref_type.from_hex(object_id)
            except NotImplementedError:
                pass
        return object_ref_type(bytes.fromhex(object_id))

    def put(self, obj: Any, pin_keys: Optional[list[str]] = None) -> str:
        """Store an object in Ray and return its object_id.

        Args:
            obj: The object to store.
            pin_keys: Keys to pin under in the actor (var_keys like
                      ["session:x:var_name"]).  If None, falls back to
                      pinning by object_id (legacy behavior).

        In cluster mode, returns a hex string that can be used directly
        with ObjectRef.from_hex() on any worker in the cluster.

        In client mode, returns a b64: prefixed string for ClientObjectRef.
        """
        self._ensure_initialized()
        start = time.perf_counter()
        # Use the ref_store actor as owner so object survives worker exit
        # This is critical for cross-worker object sharing
        if self._ref_store is not None:
            try:
                obj_ref = self._ray.put(obj, _owner=self._ref_store)
            except Exception:
                # Fallback: _owner raises TypeError (unsupported), RuntimeError
                # (empty worker_id), or RpcError (dead actor)
                obj_ref = self._ray.put(obj)
        else:
            obj_ref = self._ray.put(obj)
        object_id = obj_ref.hex()

        # In client mode, use base64 encoding for ClientObjectRef
        if self._client_mode:
            try:
                import base64
                from ray.util.client.common import ClientObjectRef

                if isinstance(obj_ref, ClientObjectRef):
                    object_id = "b64:" + base64.b64encode(
                        obj_ref.binary()
                    ).decode("ascii")
            except Exception:
                LOGGER.debug("Failed to encode ClientObjectRef as b64")

        # Pin by var_keys if provided, otherwise fall back to object_id
        keys = pin_keys if pin_keys else [object_id]
        self._pin(keys, obj_ref)
        elapsed = time.perf_counter() - start
        LOGGER.info(
            "Ray object put: mode=%s object_id=%s pin_keys=%s elapsed=%.3fs",
            "client" if self._client_mode else "cluster",
            object_id[:50] + "..." if len(object_id) > 50 else object_id,
            keys[:3],
            elapsed,
        )
        return object_id

    def get(self, object_id: str, pin_key: Optional[str] = None) -> Optional[Any]:
        """Retrieve an object from Ray.

        Two-level fallback:
          Level 1 (preferred): get_wrapped_ref from actor by pin_key (var_key)
                  → ray.get() locally.  Using var_key instead of object_id
                  means we always get the LATEST version, even if Redis
                  hasn't been updated yet.
          Level 2: direct ObjectRef.from_hex(object_id) → ray.get() locally.
                  Works without the actor but requires the object to still exist.

        Args:
            object_id: The Ray object_id (hex string) — used for L2 fallback.
            pin_key: The var_key used to pin in the actor (e.g.
                     "session:x:var_name").  If None, falls back to using
                     object_id as the lookup key (legacy behavior).
        """
        self._ensure_initialized()
        # Default timeout - should be less than HTTP timeout (30s)
        timeout_raw = os.getenv("LOOSELEAF_RAY_GET_TIMEOUT_SECONDS", "25")
        timeout_s = float(timeout_raw) if timeout_raw else 25.0
        start = time.time()
        object_id_short = (
            object_id[:50] + "..." if len(object_id) > 50 else object_id
        )
        # L1 lookup key: prefer var_key (pin_key), fall back to object_id
        lookup_key = pin_key or object_id
        mode_str = "client" if self._client_mode else "cluster"

        # Level 1: get wrapped ObjectRef from actor by var_key, then ray.get() locally
        if self._ref_store is not None:
            try:
                wrapped = self._ray.get(
                    self._ref_store.get_wrapped_ref.remote(lookup_key),
                    timeout=timeout_s,
                )
                if wrapped is not None:
                    remaining = max(
                        timeout_s - (time.time() - start), 5.0
                    )
                    value = self._ray.get(wrapped.ref, timeout=remaining)
                    elapsed = time.time() - start
                    LOGGER.debug(
                        "Ray object get ok (%s wrapped-ref): key=%s elapsed=%.3fs",
                        mode_str,
                        lookup_key[:50],
                        elapsed,
                    )
                    return value
                else:
                    LOGGER.debug(f"[RAY-GET] L1 wrapped=None (not pinned): "
                        f"key={lookup_key[:50]} object_id={object_id_short} elapsed={time.time()-start:.3f}s",
                        flush=True,
                    )
            except (Exception, SystemExit) as wrapped_err:
                elapsed = time.time() - start
                LOGGER.debug(f"[RAY-GET] L1 FAILED: key={lookup_key[:50]} "
                    f"elapsed={elapsed:.3f}s error={type(wrapped_err).__name__}: {wrapped_err}",
                    flush=True,
                )

        # Level 2: direct ObjectRef reconstruction (no actor needed)
        remaining = max(timeout_s - (time.time() - start), 5.0)
        try:
            obj_ref = self._ref_from_hex(object_id)
            value = self._ray.get(obj_ref, timeout=remaining)
            elapsed = time.time() - start
            LOGGER.debug(f"[RAY-GET] L2 OK (direct): object_id={object_id_short} "
                f"elapsed={elapsed:.3f}s",
                flush=True,
            )
            return value
        except (Exception, SystemExit) as direct_err:
            elapsed = time.time() - start
            LOGGER.debug(f"[RAY-GET] L2 FAILED (direct): object_id={object_id_short} "
                f"elapsed={elapsed:.3f}s error={type(direct_err).__name__}: {direct_err}",
                flush=True,
            )

        LOGGER.debug(f"[RAY-GET] ALL LEVELS FAILED: key={lookup_key[:50]} object_id={object_id_short} "
            f"total_elapsed={time.time()-start:.3f}s timeout={timeout_s}s mode={mode_str}",
            flush=True,
        )
        return None


class ServerlessRuntime:
    def __init__(
        self,
        *,
        state_store: StateStore,
        object_store: ObjectStore,
        enabled: bool = False,
    ) -> None:
        self._state_store = state_store
        self._object_store = object_store
        self._enabled = enabled

    def enabled(self) -> bool:
        return self._enabled

    def enable(self) -> None:
        self._enabled = True

    def disable(self) -> None:
        self._enabled = False

    def session_key_for_id(self, session_id: str) -> str:
        """Build a session key from a plain session_id string.

        Used by GPU workers that don't have a RuntimeContext.
        """
        return f"session:{session_id}"

    def session_key(
        self,
        ctx: Optional[Any],
        *,
        fallback: str = "default",
    ) -> str:
        """Build a session key from a RuntimeContext.

        Kept for CPU worker backward compatibility.  The RuntimeContext
        type is imported lazily so that GPU workers (which never call
        this method) don't pay the marimo import cost.
        """
        if ctx is None:
            return fallback
        if ctx.session_id:
            return f"session:{ctx.session_id}"
        if ctx.filename:
            return ctx.filename
        return fallback

    def load_imports(
        self,
        *,
        session_key: str,
        min_imports: Iterable[Any],
        globals_dict: dict[str, Any],
        force: bool = False,
    ) -> None:
        if not self._enabled and not force:
            LOGGER.debug(
                "Serverless load imports skipped (disabled): session_key=%s",
                session_key,
            )
            return
        import time as _time
        _import_total_start = _time.perf_counter()
        _per_pkg_times: list[tuple[str, float]] = []
        for entry in min_imports:
            module = getattr(entry, "module", None)
            definition = getattr(entry, "definition", None)
            if not module or not definition:
                continue
            import_level = getattr(entry, "import_level", None)
            try:
                level = int(import_level) if import_level is not None else 0
            except Exception:
                level = 0
            if level > 0:
                LOGGER.debug(
                    "Serverless import skipped (relative): session_key=%s module=%s definition=%s level=%s",
                    session_key,
                    module,
                    definition,
                    level,
                )
                continue
            imported_symbol = getattr(entry, "imported_symbol", None)
            _pkg_start = _time.perf_counter()
            try:
                # Fix __main__.__file__ before importing torch/transformers
                # These libraries use inspect.getframeinfo which fails when
                # __main__.__file__ is None (common in uvicorn worker mode)
                import sys
                _main = sys.modules.get("__main__")
                if _main is not None and getattr(_main, "__file__", None) is None:
                    _main.__file__ = "<serverless_worker>"

                normalized_symbol = imported_symbol
                if normalized_symbol:
                    module_prefix = f"{module}."
                    if normalized_symbol == module:
                        normalized_symbol = None
                    elif normalized_symbol.startswith(module_prefix):
                        normalized_symbol = normalized_symbol[len(module_prefix) :]
                module_obj = importlib.import_module(module)
                if normalized_symbol:
                    # Try attribute access first (works for most cases).
                    # Fall back to importlib for submodules like PIL.Image
                    # where getattr(PIL, "Image") fails until the submodule
                    # is explicitly imported.
                    try:
                        value: Any = module_obj
                        for part in str(normalized_symbol).split("."):
                            value = getattr(value, part)
                    except AttributeError:
                        full_module = f"{module}.{normalized_symbol}"
                        value = importlib.import_module(full_module)
                    globals_dict[definition] = value
                else:
                    globals_dict[definition] = module_obj
            except Exception as _import_exc:
                LOGGER.exception(
                    "Serverless import failed: session_key=%s module=%s definition=%s symbol=%s",
                    session_key,
                    module,
                    definition,
                    imported_symbol,
                )
            _pkg_elapsed = (_time.perf_counter() - _pkg_start) * 1000
            _per_pkg_times.append((module, _pkg_elapsed))
        _import_total_elapsed = (_time.perf_counter() - _import_total_start) * 1000
        # Log per-package timing breakdown
        _timing_parts = " | ".join(f"{m}={t:.0f}ms" for m, t in _per_pkg_times)
        LOGGER.info(
            "Serverless import timing: session_key=%s total=%.0fms breakdown=[%s]",
            session_key,
            _import_total_elapsed,
            _timing_parts,
        )
        LOGGER.debug(f"[IMPORT_TIMING] session_key={session_key} total={_import_total_elapsed:.0f}ms breakdown=[{_timing_parts}]",
            flush=True,
        )

    def cleanup_session(self, session_id: str) -> int:
        """
        Clean up all state and objects for a session.

        Should be called when a session ends (e.g., GPU container released).
        This will:
        1. Get all object_ids for the session
        2. Unpin them from the object store (allows Ray GC)
        3. Delete the state entries from Redis

        Returns number of objects cleaned up.
        """
        session_key = f"session:{session_id}"
        try:
            # cleanup_session returns list of (var_name, object_id)
            entries = self._state_store.cleanup_session(session_key)

            # Unpin by var_key (session_key:var_name).
            # This matches the pin_key used during commit.
            unpinned = 0
            for var_name, _object_id in entries:
                var_key = f"{session_key}:{var_name}"
                try:
                    self._object_store.unpin(var_key)
                    unpinned += 1
                except Exception as unpin_exc:
                    LOGGER.warning(
                        "Failed to unpin: session_id=%s var_key=%s error=%s",
                        session_id,
                        var_key,
                        unpin_exc,
                    )

            # Sweep every remaining pin under this session's prefix in
            # one actor call — above all the unit blob pins
            # ``{session_key}:su:unit:{uid}:g{gen}`` (Wave 1), which the
            # per-var loop above cannot see. Invariant after this call:
            # no pin for the session survives, so Ray can GC its blobs.
            # (Trailing colon keeps "session:s1" from matching
            # "session:s10:...".)
            prefix_unpinned = 0
            try:
                prefix_unpinned = self._object_store.unpin_prefix(
                    f"{session_key}:"
                )
            except Exception as sweep_exc:
                LOGGER.warning(
                    "Session pin sweep failed: session_id=%s error=%s",
                    session_id, sweep_exc,
                )

            # Drop the session-cumulative import set used by zygote
            # selection (dispatcher SMEMBERS, /report_packages SADD).
            # Lives the full session lifetime — DEL here is the only
            # cleanup path; no TTL on the key itself.
            try:
                _redis = getattr(self._state_store, "_redis", None)
                if _redis is not None:
                    _redis.delete(
                        f"looseleaf:session:{session_id}:cumul_imports"
                    )
            except Exception as cumul_exc:
                LOGGER.warning(
                    "cumul_imports cleanup failed: session_id=%s error=%s",
                    session_id, cumul_exc,
                )

            LOGGER.info(
                "Serverless session cleanup: session_id=%s session_key=%s "
                "state_deleted=%d unpinned=%d prefix_unpinned=%d",
                session_id,
                session_key,
                len(entries),
                unpinned,
                prefix_unpinned,
            )
            return len(entries)
        except Exception as exc:
            LOGGER.warning(
                "Serverless session cleanup failed: session_id=%s error=%s",
                session_id,
                exc,
            )
            return 0


def cleanup_session_state(session_id: str) -> int:
    """
    Clean up serverless state for a session.

    This function is meant to be called from gpu_pool.release() or similar.
    Returns number of state entries deleted.
    """
    return _RUNTIME.cleanup_session(session_id)


def _state_store_from_env() -> StateStore:
    kind = os.getenv("LOOSELEAF_STATE_STORE", "memory").lower()
    if kind == "redis":
        return RedisStateStore.from_env()
    return InMemoryStateStore()


def _object_store_from_env() -> ObjectStore:
    kind = os.getenv("LOOSELEAF_OBJECT_STORE", "memory").lower()
    if kind == "ray":
        return RayObjectStore.from_env()
    return InMemoryObjectStore()


_RUNTIME = ServerlessRuntime(
    state_store=_state_store_from_env(),
    object_store=_object_store_from_env(),
    # Always enabled: the LOOSELEAF_ENABLE gate (default-off here,
    # default-on in server.py — an opposite-default trap) is deleted
    # per 09-config-contract 1.3.
    enabled=True,
)


def get_runtime() -> ServerlessRuntime:
    return _RUNTIME
