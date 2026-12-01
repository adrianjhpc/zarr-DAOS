from __future__ import annotations

import os
import asyncio
import atexit
import ctypes
import json
import math
import struct
import threading
import time

_SHARED_EQ_TLS = threading.local()
_SHARED_IO_LOCK = threading.Lock()
_SHARED_IO_EXECUTOR: ThreadPoolExecutor | None = None
_SHARED_EQS_WARMED = False
_LARGE_IO_SEM = threading.Semaphore(int(os.environ.get('ZARR_DAOS_LARGE_WORKERS', '8')))
_READ_PROFILE_LOCK = threading.Lock()
_READ_PROFILE = {'batches': 0, 'chunks': 0, 'kv_ms': 0.0, 'arr_ms': 0.0, 'hint': None, 'eff_w': 0}
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import AsyncGenerator, Iterable

import numpy as np
from zarr.abc.store import (
    ByteRequest,
    OffsetByteRequest,
    RangeByteRequest,
    Store,
    SuffixByteRequest,
)
from zarr.core.buffer import Buffer, BufferPrototype, default_buffer_prototype

from . import libdaos_ffi as ffi

_STRIPE_THRESHOLD = 256 * 1024  # Use OC_S1 for <= 256 KiB chunks; OC_SX for >=
_DER_EXIST = -1004
_DER_NONEXIST = -1005
_EMPTY_KV_SENTINEL = b"\x00ZARR_EMPTY\x00"
_ARRAY_MAGIC = b"ZD01"
_ARRAY_HDR_FMT = "<4sQ"
_ARRAY_HDR_SIZE = 12


def _buf_to_mv(buf: Buffer) -> memoryview:
    try:
        arr = buf.as_array_like()
        mv = memoryview(arr)
        return mv if mv.format == "B" else mv.cast("B")
    except Exception:
        return memoryview(buf.to_bytes())


def _is_chunk_key(key: str) -> bool:
    leaf = key.rsplit("/", 1)[-1]
    if leaf in {"zarr.json", ".zarray", ".zgroup", ".zattrs", ".zmetadata"}:
        return False
    return "/c/" in f"/{key}" or leaf.replace(".", "").replace("_", "").isdigit()


def _infer_chunk_bytes_from_zarr_json(raw: bytes | memoryview) -> int | None:
    try:
        meta = json.loads(bytes(raw))
        if "chunk_grid" not in meta and "consolidated_metadata" in meta:
            best = 0
            for child in meta["consolidated_metadata"].get("metadata", {}).values():
                if isinstance(child, dict) and "chunk_grid" in child:
                    c = _infer_chunk_bytes_from_zarr_json(json.dumps(child).encode())
                    if c and c > best:
                        best = c
            return best or None
        chunk_shape = meta["chunk_grid"]["configuration"]["chunk_shape"]
        dtype_str = str(meta["data_type"])
        itemsize = (
            8
            if any(x in dtype_str for x in ("64", "complex64"))
            else (2 if "16" in dtype_str else (1 if "8" in dtype_str and "128" not in dtype_str else 4))
        )
        if "complex128" in dtype_str:
            itemsize = 16
        return math.prod(int(d) for d in chunk_shape) * itemsize
    except Exception:
        return None


def _mv_to_void_ptr(mv: memoryview) -> tuple[ctypes.c_void_p, object]:
    """Return a zero-copy void* pointer and keepalive object for any readable memoryview."""
    arr = np.frombuffer(mv, dtype=np.uint8)
    return arr.ctypes.data_as(ctypes.c_void_p), arr


class _GlobalDAOSContext:
    """Process-wide DAOS pool/container lifecycle context."""

    def __init__(self) -> None:
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="libdaos_ofi")
        self.initialized = False
        self.pool_name: str | None = None
        self.cont_name: str | None = None
        self.poh = ffi.daos_handle_t(ffi.DAOS_HDL_INVAL)
        self.coh = ffi.daos_handle_t(ffi.DAOS_HDL_INVAL)
        self.oc_s1: int = 0
        self.oc_sx: int = 0
        atexit.register(self._shutdown)

    def ensure_open(self, pool: str, cont: str) -> None:
        def _open() -> None:
            if not self.initialized:
                ffi.check_rc(ffi.libdaos.daos_init(), "daos_init")
                self.oc_s1 = ffi.resolve_oclass("S1")
                self.oc_kv = ffi.resolve_oclass(os.environ.get("ZARR_DAOS_KV_OCLASS", "S8"))
                self.oc_arr = ffi.resolve_oclass(os.environ.get("ZARR_DAOS_ARRAY_OCLASS", "S1"))
                self.oc_sx = ffi.resolve_oclass("SX")
                self.initialized = True

            if self.pool_name == pool and self.cont_name == cont and self.coh.value != ffi.DAOS_HDL_INVAL:
                return

            if self.coh.value != ffi.DAOS_HDL_INVAL:
                ffi.libdaos.daos_cont_close(self.coh, None)
                self.coh = ffi.daos_handle_t(ffi.DAOS_HDL_INVAL)
            if self.poh.value != ffi.DAOS_HDL_INVAL and self.pool_name != pool:
                ffi.libdaos.daos_pool_disconnect(self.poh, None)
                self.poh = ffi.daos_handle_t(ffi.DAOS_HDL_INVAL)

            if self.poh.value == ffi.DAOS_HDL_INVAL:
                ffi.check_rc(
                    ffi.libdaos.daos_pool_connect(
                        pool.encode("utf-8"), None, ffi.DAOS_PC_RW, ctypes.byref(self.poh), None, None
                    ),
                    "daos_pool_connect",
                )
                self.pool_name = pool

            ffi.check_rc(
                ffi.libdaos.daos_cont_open(
                    self.poh, cont.encode("utf-8"), ffi.DAOS_COO_RW, ctypes.byref(self.coh), None, None
                ),
                "daos_cont_open",
            )
            self.cont_name = cont

        self.executor.submit(_open).result()

    def _shutdown(self) -> None:
        if not self.initialized:
            return

        def _fini() -> None:
            if self.coh.value != ffi.DAOS_HDL_INVAL:
                ffi.libdaos.daos_cont_close(self.coh, None)
            if self.poh.value != ffi.DAOS_HDL_INVAL:
                ffi.libdaos.daos_pool_disconnect(self.poh, None)
            ffi.libdaos.daos_fini()

        try:
            self.executor.submit(_fini).result(timeout=5)
        except Exception:
            pass
        self.executor.shutdown(wait=False)


_CTX = _GlobalDAOSContext()


def _wrap_buffer(prototype: BufferPrototype, raw: np.ndarray | bytearray | bytes) -> Buffer:
    if isinstance(raw, np.ndarray):
        return prototype.buffer.from_array_like(raw)
    return prototype.buffer.from_bytes(raw)


class DAOSArrayStore(Store):
    """Zero-copy Zarr v3 Store backed by libdaos (daos_kv + multi-EQ pipelined daos_array)."""

    _INLINE_THRESHOLD = 1024 * 1024 + 65536  # 1 MiB + 64 KiB
    _MAX_BATCH_SIZE = 256         # Drain up to 256 chunks per flush
    _NUM_WORKERS = int(os.environ.get("ZARR_DAOS_WORKERS", "16"))
    _LARGE_CHUNK_WORKERS = int(os.environ.get("ZARR_DAOS_LARGE_WORKERS", "8"))              # 4 threads = 4 independent DAOS EQs
    _HANDLE_CACHE_MAX = 512       # Max open daos_array handles
    supports_writes: bool = True
    supports_deletes: bool = True
    supports_partial_writes: bool = False
    supports_listing: bool = True

    def __init__(
        self,
        pool: str,
        cont: str,
        prefix: str = "",
        read_only: bool = False,
        stripe_size: int = 1048576,
    ) -> None:
        super().__init__(read_only=read_only)
        import zarr

        self.pool = pool
        self.cont = cont
        self.prefix = prefix.strip("/")
        self.stripe_size = stripe_size
        self._init_runtime()
        _CTX.ensure_open(pool, cont)
        _CTX.executor.submit(self._open_kv_sync).result()

    def _init_runtime(self) -> None:
        """Initialize non-picklable runtime state (executors, EQs, caches, queues)."""
        self._kv_oh = ffi.daos_handle_t(ffi.DAOS_HDL_INVAL)
        self._chunk_bytes_hint: int | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._tls = threading.local()
        self._eq_lock = threading.Lock()
        self._all_eqs: list[ffi.daos_handle_t] = []
        self._handle_lock = threading.Lock()
        self._handle_cache: OrderedDict[tuple[int, int, int], ffi.daos_handle_t] = OrderedDict()
        self._written_sizes: dict[tuple[int, int], int] = {}
        self._pending_writes: list = []
        self._pending_reads: list = []
        self._set_timer: asyncio.Handle | None = None
        self._get_scheduled = False
        self._get_timer: asyncio.TimerHandle | None = None
        self._closed = False

    def _ensure_executor(self) -> ThreadPoolExecutor:
        global _SHARED_IO_EXECUTOR
        if _SHARED_IO_EXECUTOR is None:
            with _SHARED_IO_LOCK:
                if _SHARED_IO_EXECUTOR is None:
                    _SHARED_IO_EXECUTOR = ThreadPoolExecutor(
                        max_workers=self._NUM_WORKERS,
                        thread_name_prefix="daos-io",
                    )
        self._closed = False
        return _SHARED_IO_EXECUTOR

    def _effective_workers(self) -> int:
        hint = self._chunk_bytes_hint
        if hint is not None and hint > self._INLINE_THRESHOLD:
            return min(self._NUM_WORKERS, self._LARGE_CHUNK_WORKERS)
        return self._NUM_WORKERS

    def _prewarm_shared_eqs(self) -> None:
        global _SHARED_EQS_WARMED
        if _SHARED_EQS_WARMED:
            return
        executor = self._ensure_executor()
        with _SHARED_IO_LOCK:
            if _SHARED_EQS_WARMED:
                return
            n = self._NUM_WORKERS
            barrier = threading.Barrier(n)
            def _warm_one() -> None:
                try:
                    self._get_thread_eq()
                except Exception:
                    barrier.abort()
                    raise
                barrier.wait(timeout=30)
            futs = [executor.submit(_warm_one) for _ in range(n)]
            for f in futs:
                f.result()
            _SHARED_EQS_WARMED = True

    def _get_thread_eq(self) -> ffi.daos_handle_t:
        """Return this worker thread's dedicated process-wide DAOS event queue handle."""
        eqh = getattr(_SHARED_EQ_TLS, "eqh", None)
        if eqh is None:
            eqh = ffi.daos_handle_t(ffi.DAOS_HDL_INVAL)
            ffi.check_rc(ffi.libdaos.daos_eq_create(ctypes.byref(eqh)), "daos_eq_create")
            _SHARED_EQ_TLS.eqh = eqh
        return eqh

    def _get_or_open_array_handle(
        self, oid: ffi.daos_obj_id_t, mode: int
    ) -> ffi.daos_handle_t:
        """Return a cached daos_array handle or open locally via daos_array_open_with_attr (0 RPCs)."""
        cache_key = (oid.lo, oid.hi, mode)
        with self._handle_lock:
            existing = self._handle_cache.get(cache_key)
            if existing is not None:
                self._handle_cache.move_to_end(cache_key)
                return existing

        aoh = ffi.daos_handle_t(ffi.DAOS_HDL_INVAL)
        rc = ffi.libdaos.daos_array_open_with_attr(
            _CTX.coh,
            oid,
            ffi.DAOS_TX_NONE,
            mode,
            1,
            self.stripe_size,
            ctypes.byref(aoh),
            None,
        )
        ffi.check_rc(rc, "daos_array_open_with_attr")
        return self._cache_array_handle(oid, mode, aoh)

    def _cache_array_handle(
        self, oid: ffi.daos_obj_id_t, mode: int, aoh: ffi.daos_handle_t
    ) -> ffi.daos_handle_t:
        """Insert an open daos_array handle into the LRU cache and return the live handle."""
        cache_key = (oid.lo, oid.hi, mode)
        evicted = None
        live = aoh
        with self._handle_lock:
            existing = self._handle_cache.get(cache_key)
            if existing is not None:
                evicted = aoh
                live = existing
                self._handle_cache.move_to_end(cache_key)
            else:
                self._handle_cache[cache_key] = aoh
                if len(self._handle_cache) > self._HANDLE_CACHE_MAX:
                    _, evicted = self._handle_cache.popitem(last=False)
        if evicted is not None:
            ffi.libdaos.daos_array_close(evicted, None)
        return live

    def _evict_array_handle(self, oid: ffi.daos_obj_id_t) -> None:
        evicted: list[ffi.daos_handle_t] = []
        with self._handle_lock:
            self._written_sizes.pop((oid.lo, oid.hi), None)
            for mode in (ffi.DAOS_OO_RO, ffi.DAOS_OO_RW):
                aoh = self._handle_cache.pop((oid.lo, oid.hi, mode), None)
                if aoh is not None:
                    evicted.append(aoh)
        for aoh in evicted:
            ffi.libdaos.daos_array_close(aoh, None)

    def _close_resources_sync(self) -> None:
        # 1. Drain and stop worker threads first so no thread is mid-RPC
        if getattr(self, "_executor", None) is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

        # 2. Close cached array handles
        with self._handle_lock:
            handles = list(self._handle_cache.values())
            self._handle_cache.clear()
            self._written_sizes.clear()
        for aoh in handles:
            ffi.libdaos.daos_array_close(aoh, None)

        # 3. Destroy worker event queues
        with self._eq_lock:
            eqs = list(self._all_eqs)
            self._all_eqs.clear()
        for eqh in eqs:
            ffi.libdaos.daos_eq_destroy(eqh, 1)

        # 4. Close KV object handle
        if getattr(self, "_kv_oh", None) is not None and self._kv_oh.value != ffi.DAOS_HDL_INVAL:
            ffi.libdaos.daos_kv_close(self._kv_oh, None)
            self._kv_oh = ffi.daos_handle_t(ffi.DAOS_HDL_INVAL)

        self._tls = threading.local()

    def close(self) -> None:
        """Zarr v3 Store.close() hook. Leave process-wide _CTX open for atexit."""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        self._close_resources_sync()
        super().close()

    def _open_kv_sync(self) -> None:
        if self._kv_oh.value != ffi.DAOS_HDL_INVAL:
            return
        o_flags = ffi.DAOS_OO_RO if self.read_only else ffi.DAOS_OO_RW
        kv_oid = ffi.make_oid(_CTX.coh, f"zarr_root_kv:{self.prefix}", ffi.DAOS_OT_KV_HASHED, _CTX.oc_kv)
        ffi.check_rc(
            ffi.libdaos.daos_kv_open(_CTX.coh, kv_oid, o_flags, ctypes.byref(self._kv_oh), None),
            "daos_kv_open",
        )
        self._prewarm_shared_eqs()

    async def _open(self) -> None:
        await super()._open()
        self._ensure_executor()
        _CTX.ensure_open(self.pool, self.cont)
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(_CTX.executor, self._open_kv_sync)

    def _ensure_open_sync(self) -> None:
        if not self._is_open:
            self._ensure_executor()
            _CTX.ensure_open(self.pool, self.cont)
            _CTX.executor.submit(self._open_kv_sync).result()
            self._is_open = True

    def _check_open(self) -> None:
        if not self._is_open:
            raise ValueError("store is closed")

    def __getstate__(self) -> dict[str, object]:
        return {
            "pool": self.pool,
            "cont": self.cont,
            "prefix": self.prefix,
            "read_only": self.read_only,
            "stripe_size": self.stripe_size,
            "_is_open": self._is_open,
        }

    def __setstate__(self, state: dict[str, object]) -> None:
        self.pool = str(state["pool"])
        self.cont = str(state["cont"])
        self.prefix = str(state["prefix"])
        self._read_only = bool(state["read_only"])
        self.stripe_size = int(state["stripe_size"])  # type: ignore[arg-type]
        self._init_runtime()
        self._is_open = bool(state["_is_open"])
        if self._is_open:
            _CTX.ensure_open(self.pool, self.cont)
            _CTX.executor.submit(self._open_kv_sync).result()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DAOSArrayStore):
            return NotImplemented
        return (
            self.pool == other.pool
            and self.cont == other.cont
            and self.prefix == other.prefix
            and self.read_only == other.read_only
        )

    def _array_oid(self, fkey: str, nbytes: int | None = None) -> ffi.daos_obj_id_t:
        # All <= _INLINE_THRESHOLD chunks are inlined in KV; stripe all daos_array
        # chunks across targets with OC_SX so write and cold-read OIDs always match.
        return ffi.make_oid(_CTX.coh, f"zarr_chunk:{fkey}", ffi.DAOS_OT_ARRAY_BYTE, _CTX.oc_arr)

    @staticmethod
    def _validate_byte_range(br: ByteRequest | None) -> None:
        if br is not None and not isinstance(
            br, (RangeByteRequest, OffsetByteRequest, SuffixByteRequest)
        ):
            raise ValueError(f"Unexpected byte_range, got {br!r}")

    @staticmethod
    def _slice_bytes(data: bytearray | np.ndarray, br: ByteRequest | None) -> bytearray | np.ndarray:
        if br is None:
            return data
        if isinstance(br, RangeByteRequest):
            return data[br.start : br.end]
        if isinstance(br, OffsetByteRequest):
            return data[br.offset :]
        if isinstance(br, SuffixByteRequest):
            return data[-br.suffix :] if br.suffix > 0 else data[:0]
        raise ValueError(f"Unexpected byte_range, got {br!r}")

    def _full_key(self, key: str) -> str:
        clean = key.lstrip("/")
        return f"{self.prefix}/{clean}" if self.prefix else clean

    # --- Sync API ---

    def get_sync(
        self,
        key: str,
        prototype: BufferPrototype | None = None,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        self._ensure_open_sync()
        if prototype is None:
            prototype = default_buffer_prototype()
        self._validate_byte_range(byte_range)
        fkey = self._full_key(key)

        def _op() -> bytearray | None:
            if _is_chunk_key(key):
                return self._read_arrays_batch_sync([(fkey, byte_range)])[0]
            raw = self._kv_get_sync(fkey)
            if raw is not None and key.endswith("zarr.json"):
                inferred = _infer_chunk_bytes_from_zarr_json(raw)
                if inferred is not None:
                    self._chunk_bytes_hint = inferred
            if raw is not None and byte_range is not None:
                return self._slice_bytes(raw, byte_range)
            return raw

        raw = _CTX.executor.submit(_op).result()
        return _wrap_buffer(prototype, raw) if raw is not None else None

    def set_sync(self, key: str, value: Buffer) -> None:
        self._ensure_open_sync()
        self._check_writable()
        fkey = self._full_key(key)
        mv = _buf_to_mv(value)

        def _op() -> None:
            if _is_chunk_key(key):
                if self._chunk_bytes_hint and self._chunk_bytes_hint > self._INLINE_THRESHOLD:
                    with _LARGE_IO_SEM:
                        self._write_arrays_batch_sync([(fkey, mv)])
                else:
                    self._write_arrays_batch_sync([(fkey, mv)])
            else:
                self._kv_put_sync(fkey, mv)

        _CTX.executor.submit(_op).result()

    def delete_sync(self, key: str) -> None:
        self._ensure_open_sync()
        self._check_writable()
        fkey = self._full_key(key)

        def _op() -> None:
            if _is_chunk_key(key):
                oid = self._array_oid(fkey)
                self._evict_array_handle(oid)
                aoh = ffi.daos_handle_t()
                rc = ffi.libdaos.daos_array_open_with_attr(
                    _CTX.coh, oid, ffi.DAOS_TX_NONE, ffi.DAOS_OO_RW,
                    1, self.stripe_size, ctypes.byref(aoh), None,
                )
                if rc == 0:
                    ffi.libdaos.daos_array_destroy(aoh, ffi.DAOS_TX_NONE, None)
                    ffi.libdaos.daos_array_close(aoh, None)
            ffi.libdaos.daos_kv_remove(self._kv_oh, ffi.DAOS_TX_NONE, 0, fkey.encode("utf-8"), None)

        _CTX.executor.submit(_op).result()

    # --- KV metadata helpers ---

    def _kv_get_sync(self, fkey: str) -> bytearray | None:
        b_key = fkey.encode("utf-8")
        hint = self._chunk_bytes_hint
        buf_len = (hint + 64) if (hint and hint <= self._INLINE_THRESHOLD) else (self._INLINE_THRESHOLD + 16)
        out = bytearray(buf_len)
        c_buf = (ctypes.c_char * buf_len).from_buffer(out)
        sz = ffi.daos_size_t(buf_len)
        rc = ffi.libdaos.daos_kv_get(self._kv_oh, ffi.DAOS_TX_NONE, 0, b_key, ctypes.byref(sz), c_buf, None)
        if rc == 0:
            if sz.value == 0:
                return None
            del c_buf
            del out[sz.value :]
            return bytearray(0) if out == _EMPTY_KV_SENTINEL else out
        if rc == _DER_NONEXIST:
            return None

        # Fallback for values larger than buf_len: 2-step size query + fetch
        sz = ffi.daos_size_t(ffi.DAOS_REC_ANY)
        rc = ffi.libdaos.daos_kv_get(self._kv_oh, ffi.DAOS_TX_NONE, 0, b_key, ctypes.byref(sz), None, None)
        if rc == _DER_NONEXIST:
            return None
        ffi.check_rc(rc, f"kv_get_size({fkey})")
        if sz.value == 0:
            return None
        out = bytearray(sz.value)
        c_buf = (ctypes.c_char * sz.value).from_buffer(out)
        ffi.check_rc(
            ffi.libdaos.daos_kv_get(self._kv_oh, ffi.DAOS_TX_NONE, 0, b_key, ctypes.byref(sz), c_buf, None),
            f"kv_get({fkey})",
        )
        return out

    def _kv_put_sync(self, fkey: str, mv: memoryview) -> None:
        if fkey.endswith("zarr.json"):
            inferred = _infer_chunk_bytes_from_zarr_json(mv)
            if inferred is not None:
                self._chunk_bytes_hint = inferred

        b_key = fkey.encode("utf-8")
        nbytes = len(mv)
        if nbytes == 0:
            s_buf = ctypes.create_string_buffer(_EMPTY_KV_SENTINEL, len(_EMPTY_KV_SENTINEL))
            ffi.check_rc(
                ffi.libdaos.daos_kv_put(
                    self._kv_oh, ffi.DAOS_TX_NONE, 0, b_key, len(_EMPTY_KV_SENTINEL), ctypes.cast(s_buf, ctypes.c_void_p), None
                ),
                f"kv_put({fkey})",
            )
            return
        ptr, keep = _mv_to_void_ptr(mv)
        ffi.check_rc(
            ffi.libdaos.daos_kv_put(self._kv_oh, ffi.DAOS_TX_NONE, 0, b_key, nbytes, ptr, None),
            f"kv_put({fkey})",
        )
        del keep

    def _kv_put_batch_sync(
        self,
        items: list[tuple[str, bytes | bytearray | memoryview]],
        eqh: ffi.daos_handle_t | None = None,
    ) -> None:
        m = len(items)
        if m == 0:
            return
        if m == 1:
            fkey, data = items[0]
            self._kv_put_sync(fkey, data if isinstance(data, memoryview) else memoryview(data))
            return
        if eqh is None:
            eqh = self._get_thread_eq()

        events = (ffi.daos_event_t * m)()
        inited = [False] * m
        keep: list[object] = []
        import time as _t
        _t0 = _t.perf_counter()
        _iters = 0
        try:
            for i, (fkey, data) in enumerate(items):
                ffi.check_rc(
                    ffi.libdaos.daos_event_init(ctypes.byref(events[i]), eqh, None),
                    "kv_put_ev_init",
                )
                inited[i] = True
                b_key = fkey.encode("utf-8")
                mv = data if isinstance(data, memoryview) else memoryview(data)
                nbytes = len(mv)
                ptr, arr_keep = _mv_to_void_ptr(mv) if nbytes else (None, None)
                keep.extend((b_key, mv, arr_keep))
                ffi.check_rc(
                    ffi.libdaos.daos_kv_put(
                        self._kv_oh,
                        ffi.DAOS_TX_NONE,
                        0,
                        b_key,
                        nbytes,
                        ptr,
                        ctypes.byref(events[i]),
                    ),
                    f"kv_put_async({fkey})",
                )

            _t1 = _t.perf_counter()
            ev_ptrs = (ctypes.POINTER(ffi.daos_event_t) * m)()
            completed = 0
            while completed < m:
                _iters += 1
                rc = ffi.libdaos.daos_eq_poll(eqh, 1, ffi.DAOS_EQ_WAIT, m - completed, ev_ptrs)
                if rc < 0:
                    ffi.check_rc(rc, "daos_eq_poll(kv_put)")
                for j in range(rc):
                    ffi.check_rc(ev_ptrs[j].contents.ev_error, "kv_put_completion")
                completed += rc
            _t2 = _t.perf_counter()
        finally:
            for i in range(m):
                if inited[i]:
                    ffi.libdaos.daos_event_fini(ctypes.byref(events[i]))
            _t3 = _t.perf_counter()
            if m >= 5:
                print(
                    f"    [kv_put_batch] m={m} | submit={(_t1-_t0)*1e3:.1f}ms | "
                    f"poll={(_t2-_t1)*1e3:.1f}ms (iters={_iters}) | fini={(_t3-_t2)*1e3:.1f}ms"
                )

    def _kv_get_batch_sync(
        self,
        fkeys: list[str],
        eqh: ffi.daos_handle_t | None = None,
    ) -> list[np.ndarray | bytearray | None]:
        m = len(fkeys)
        if m == 0:
            return []
        if eqh is None:
            eqh = self._get_thread_eq()

        hint = self._chunk_bytes_hint
        if hint and hint > self._INLINE_THRESHOLD:
            # Large chunks only store a 9-byte array marker in KV; retry if compressed inline
            buf_len = 64
        elif hint:
            buf_len = hint + 64
        else:
            buf_len = self._INLINE_THRESHOLD + 16

        events = (ffi.daos_event_t * m)()
        sizes = [ffi.daos_size_t(buf_len) for _ in range(m)]
        inited = [False] * m
        outs = [np.empty(buf_len, dtype=np.uint8) for _ in range(m)]
        b_keys = [k.encode("utf-8") for k in fkeys]
        ev_to_idx: dict[int, int] = {}
        sync_retry: list[int] = []
        submitted = 0
        try:
            for i in range(m):
                ffi.check_rc(
                    ffi.libdaos.daos_event_init(ctypes.byref(events[i]), eqh, None),
                    "kv_get_ev_init",
                )
                inited[i] = True
                ev_to_idx[ctypes.addressof(events[i])] = i
                rc = ffi.libdaos.daos_kv_get(
                    self._kv_oh,
                    ffi.DAOS_TX_NONE,
                    0,
                    b_keys[i],
                    ctypes.byref(sizes[i]),
                    ctypes.c_void_p(outs[i].ctypes.data),
                    ctypes.byref(events[i]),
                )
                if rc == _DER_NONEXIST:
                    sizes[i].value = 0
                    ffi.libdaos.daos_event_fini(ctypes.byref(events[i]))
                    inited[i] = False
                elif rc != 0:
                    ffi.libdaos.daos_event_fini(ctypes.byref(events[i]))
                    inited[i] = False
                    sync_retry.append(i)
                else:
                    submitted += 1

            results: list[np.ndarray | bytearray | None] = [None] * m
            ev_ptrs = (ctypes.POINTER(ffi.daos_event_t) * max(1, submitted))()
            completed = 0
            while completed < submitted:
                rc = ffi.libdaos.daos_eq_poll(eqh, 1, ffi.DAOS_EQ_WAIT, submitted - completed, ev_ptrs)
                if rc < 0:
                    ffi.check_rc(rc, "daos_eq_poll(kv_get)")
                for j in range(rc):
                    ev_ptr = ev_ptrs[j]
                    idx = ev_to_idx[ctypes.addressof(ev_ptr.contents)]
                    err = ev_ptr.contents.ev_error
                    if err == 0:
                        if sizes[idx].value > 0:
                            results[idx] = outs[idx][: sizes[idx].value]
                    elif err != _DER_NONEXIST:
                        sync_retry.append(idx)
                completed += rc
            for idx in sync_retry:
                results[idx] = self._kv_get_sync(fkeys[idx])
            return results
        finally:
            for i in range(m):
                if inited[i]:
                    ffi.libdaos.daos_event_fini(ctypes.byref(events[i]))

    # --- Pipelined Batch Array Write / Read ---

    def _write_arrays_batch_sync(
        self,
        chunk_items: list[tuple[str, memoryview]],
        eqh: ffi.daos_handle_t | None = None,
    ) -> None:
        if not chunk_items:
            return
        if eqh is None:
            eqh = self._get_thread_eq()

        # Route small chunks (<= _INLINE_THRESHOLD) directly into KV with 0x02 prefix
        inline_items: list[tuple[str, bytes]] = []
        array_items: list[tuple[str, memoryview]] = []
        for fkey, mv in chunk_items:
            if len(mv) <= self._INLINE_THRESHOLD:
                _arr = np.empty(1 + len(mv), dtype=np.uint8)
                _arr[0] = 2
                if len(mv):
                    _arr[1:] = np.frombuffer(mv, dtype=np.uint8)
                buf = memoryview(_arr)
                inline_items.append((fkey, buf))
            else:
                array_items.append((fkey, mv))

        if inline_items:
            self._kv_put_batch_sync(inline_items, eqh=eqh)

        n = len(array_items)
        if n == 0:
            return

        # --- Phase 1: Zero-RPC local handle open (DAOS_OT_ARRAY_BYTE needs no daos_array_create) ---
        aohs: list[ffi.daos_handle_t] = []
        truncate_targets: list[tuple[str, ffi.daos_handle_t, int]] = []
        for fkey, mv in array_items:
            nbytes = len(mv)
            total_bytes = _ARRAY_HDR_SIZE + nbytes
            oid = self._array_oid(fkey, nbytes)
            aoh = self._get_or_open_array_handle(oid, ffi.DAOS_OO_RW)
            aohs.append(aoh)
            oid_key = (oid.lo, oid.hi)
            with self._handle_lock:
                prev_sz = self._written_sizes.get(oid_key)
                self._written_sizes[oid_key] = total_bytes
            if prev_sz is not None and prev_sz > total_bytes:
                truncate_targets.append((fkey, aoh, total_bytes))

        # Only truncate if overwriting a previously-larger cached array
        for fkey, aoh, nbytes in truncate_targets:
            ffi.check_rc(
                ffi.libdaos.daos_array_set_size(aoh, ffi.DAOS_TX_NONE, nbytes, None),
                f"array_set_size({fkey})",
            )

        # --- Phase 2: Overlap daos_array_write AND KV marker updates in a single EQ poll ---
        total_events = 2 * n
        events = (ffi.daos_event_t * total_events)()
        inited = [False] * total_events
        keepalive: list[object] = []

        try:
            for i, (fkey, mv) in enumerate(array_items):
                nbytes = len(mv)
                aoh = aohs[i]

                # 1. Submit async daos_array_write
                w_idx = 2 * i
                ffi.check_rc(
                    ffi.libdaos.daos_event_init(ctypes.byref(events[w_idx]), eqh, None),
                    "event_init(write)",
                )
                inited[w_idx] = True
                ptr, arr_keep = _mv_to_void_ptr(mv)
                hdr_bytes = struct.pack(_ARRAY_HDR_FMT, _ARRAY_MAGIC, nbytes)
                hdr_buf = ctypes.create_string_buffer(hdr_bytes, _ARRAY_HDR_SIZE)
                iovs = (ffi.d_iov_t * 2)(
                    ffi.d_iov_t(
                        iov_buf=ctypes.cast(hdr_buf, ctypes.c_void_p),
                        iov_buf_len=_ARRAY_HDR_SIZE,
                        iov_len=_ARRAY_HDR_SIZE,
                    ),
                    ffi.d_iov_t(iov_buf=ptr, iov_buf_len=nbytes, iov_len=nbytes),
                )
                sgl = ffi.d_sg_list_t(sg_nr=2, sg_nr_out=0, sg_iovs=iovs)
                rg = ffi.daos_range_t(rg_idx=0, rg_len=_ARRAY_HDR_SIZE + nbytes)
                iod = ffi.daos_array_iod_t(
                    arr_nr=1,
                    arr_rgs=ctypes.pointer(rg),
                    arr_nr_short_read=0,
                    arr_nr_read=0,
                )
                keepalive.extend((arr_keep, hdr_buf, iovs, sgl, rg, iod))
                ffi.check_rc(
                    ffi.libdaos.daos_array_write(
                        aoh,
                        ffi.DAOS_TX_NONE,
                        ctypes.byref(iod),
                        ctypes.byref(sgl),
                        ctypes.byref(events[w_idx]),
                    ),
                    f"array_write_async({fkey})",
                )

                # 2. Concurrently submit async KV index marker (0x01 + 8-byte exact size)
                k_idx = 2 * i + 1
                ffi.check_rc(
                    ffi.libdaos.daos_event_init(ctypes.byref(events[k_idx]), eqh, None),
                    "event_init(kv)",
                )
                inited[k_idx] = True
                b_key = fkey.encode("utf-8")
                marker_bytes = b"\x01" + struct.pack("<Q", nbytes)
                m_buf = ctypes.create_string_buffer(marker_bytes, 9)
                keepalive.extend((b_key, m_buf))
                ffi.check_rc(
                    ffi.libdaos.daos_kv_put(
                        self._kv_oh,
                        ffi.DAOS_TX_NONE,
                        0,
                        b_key,
                        9,
                        ctypes.cast(m_buf, ctypes.c_void_p),
                        ctypes.byref(events[k_idx]),
                    ),
                    f"kv_put_async({fkey})",
                )

            ev_ptrs = (ctypes.POINTER(ffi.daos_event_t) * total_events)()
            completed = 0
            while completed < total_events:
                rc = ffi.libdaos.daos_eq_poll(
                    eqh, 1, ffi.DAOS_EQ_WAIT, total_events - completed, ev_ptrs
                )
                if rc < 0:
                    ffi.check_rc(rc, "daos_eq_poll(write+kv)")
                for j in range(rc):
                    ffi.check_rc(ev_ptrs[j].contents.ev_error, "write_or_kv_completion")
                completed += rc
        finally:
            for i in range(total_events):
                if inited[i]:
                    ffi.libdaos.daos_event_fini(ctypes.byref(events[i]))

    def _read_arrays_batch_sync(
        self,
        chunk_reqs: list[tuple[str, ByteRequest | None]],
        eqh: ffi.daos_handle_t | None = None,
    ) -> list[bytearray | None]:
        if not chunk_reqs:
            return []
        if eqh is None:
            eqh = self._get_thread_eq()

        results: list[np.ndarray | bytearray | None] = [None] * len(chunk_reqs)
        active: list[tuple[int, ffi.daos_handle_t, np.ndarray | bytearray, int, int]] = []

        # Fast 1-RPC path for large chunks: skip KV lookup and read header + payload directly
        if self._chunk_bytes_hint is not None and self._chunk_bytes_hint > self._INLINE_THRESHOLD:
            _t_arr0 = time.perf_counter()
            m = len(chunk_reqs)
            read_len = self._chunk_bytes_hint + _ARRAY_HDR_SIZE + 64
            outs = [np.empty(read_len, dtype=np.uint8) for _ in range(m)]
            events = (ffi.daos_event_t * m)()
            rgs = (ffi.daos_range_t * m)()
            iovs = (ffi.d_iov_t * m)()
            sgls = (ffi.d_sg_list_t * m)()
            iods = (ffi.daos_array_iod_t * m)()
            inited = [False] * m
            ev_to_pos: dict[int, int] = {}
            errs = [0] * m
            submitted = 0
            try:
                for i, (fkey, br) in enumerate(chunk_reqs):
                    self._validate_byte_range(br)
                    oid = self._array_oid(fkey)
                    aoh = self._get_or_open_array_handle(oid, ffi.DAOS_OO_RO)
                    ffi.check_rc(ffi.libdaos.daos_event_init(ctypes.byref(events[i]), eqh, None), "event_init")
                    inited[i] = True
                    ev_to_pos[ctypes.addressof(events[i])] = i
                    iovs[i].iov_buf = ctypes.c_void_p(outs[i].ctypes.data)
                    iovs[i].iov_buf_len = read_len
                    iovs[i].iov_len = read_len
                    sgls[i].sg_nr = 1
                    sgls[i].sg_nr_out = 0
                    sgls[i].sg_iovs = ctypes.pointer(iovs[i])
                    rgs[i].rg_idx = 0
                    rgs[i].rg_len = read_len
                    iods[i].arr_nr = 1
                    iods[i].arr_rgs = ctypes.pointer(rgs[i])
                    iods[i].arr_nr_short_read = 0
                    iods[i].arr_nr_read = 0
                    rc = ffi.libdaos.daos_array_read(
                        aoh,
                        ffi.DAOS_TX_NONE,
                        ctypes.byref(iods[i]),
                        ctypes.byref(sgls[i]),
                        ctypes.byref(events[i]),
                    )
                    if rc == _DER_NONEXIST:
                        errs[i] = _DER_NONEXIST
                        ffi.libdaos.daos_event_fini(ctypes.byref(events[i]))
                        inited[i] = False
                    else:
                        ffi.check_rc(rc, "array_read_async")
                        submitted += 1

                ev_ptrs = (ctypes.POINTER(ffi.daos_event_t) * max(1, submitted))()
                completed = 0
                while completed < submitted:
                    rc = ffi.libdaos.daos_eq_poll(eqh, 1, ffi.DAOS_EQ_WAIT, submitted - completed, ev_ptrs)
                    if rc < 0:
                        ffi.check_rc(rc, "daos_eq_poll(read)")
                    for j in range(rc):
                        ev_ptr = ev_ptrs[j]
                        pos = ev_to_pos[ctypes.addressof(ev_ptr.contents)]
                        errs[pos] = ev_ptr.contents.ev_error
                    completed += rc
            finally:
                for i in range(m):
                    if inited[i]:
                        ffi.libdaos.daos_event_fini(ctypes.byref(events[i]))

            fallback_kv: list[tuple[int, str, ByteRequest | None]] = []
            for i, (fkey, br) in enumerate(chunk_reqs):
                if errs[i] == 0 and outs[i][:4].tobytes() == _ARRAY_MAGIC:
                    nbytes = struct.unpack_from("<Q", outs[i], 4)[0]
                    if _ARRAY_HDR_SIZE + nbytes <= read_len:
                        payload = outs[i][_ARRAY_HDR_SIZE : _ARRAY_HDR_SIZE + nbytes]
                        results[i] = self._slice_bytes(payload, br)
                        continue
                fallback_kv.append((i, fkey, br))

            _t_kv_ms = 0.0
            if fallback_kv:
                _t_kv0 = time.perf_counter()
                fb_vals = self._kv_get_batch_sync([fk for _, fk, _ in fallback_kv], eqh=eqh)
                _t_kv_ms = (time.perf_counter() - _t_kv0) * 1e3
                for (i, _, br), kv_val in zip(fallback_kv, fb_vals):
                    if kv_val is not None and len(kv_val) >= 1 and kv_val[0] == 2:
                        results[i] = self._slice_bytes(kv_val[1:], br)

            _t_arr_ms = (time.perf_counter() - _t_arr0) * 1e3
            with _READ_PROFILE_LOCK:
                _READ_PROFILE['batches'] += 1
                _READ_PROFILE['chunks'] += m
                _READ_PROFILE['kv_ms'] += _t_kv_ms
                _READ_PROFILE['arr_ms'] += _t_arr_ms
                _READ_PROFILE['hint'] = self._chunk_bytes_hint
                _READ_PROFILE['eff_w'] = self._effective_workers()
            return results

        prefer_kv = True
        _t_kv0 = time.perf_counter()
        kv_vals = self._kv_get_batch_sync([fk for fk, _ in chunk_reqs], eqh=eqh) if prefer_kv else None
        _t_kv_ms = (time.perf_counter() - _t_kv0) * 1e3
        _t_arr0 = time.perf_counter()

        # Collect array candidates: either size is already known from 9-byte KV marker,
        # or we need to query daos_array_get_size asynchronously in one pipelined batch.
        need_size: list[tuple[int, str, ByteRequest | None, ffi.daos_handle_t]] = []
        known_size: list[tuple[int, ByteRequest | None, ffi.daos_handle_t, int]] = []

        for idx, (fkey, br) in enumerate(chunk_reqs):
            self._validate_byte_range(br)

            if kv_vals is not None:
                kv_val = kv_vals[idx]
                if kv_val is None:
                    continue
                if len(kv_val) >= 1 and kv_val[0] == 2:
                    results[idx] = self._slice_bytes(kv_val[1:], br)
                    continue
                if len(kv_val) == 9 and kv_val[0] == 1:
                    oid = self._array_oid(fkey)
                    aoh = self._get_or_open_array_handle(oid, ffi.DAOS_OO_RO)
                    size = struct.unpack("<Q", bytes(kv_val[1:9]))[0]
                    known_size.append((idx, br, aoh, size))
                    continue

            oid = self._array_oid(fkey)
            aoh = self._get_or_open_array_handle(oid, ffi.DAOS_OO_RO)
            need_size.append((idx, fkey, br, aoh))

        # --- Phase 1: Pipeline daos_array_get_size asynchronously on `eqh` ---
        fallback_kv: list[tuple[int, str, ByteRequest | None]] = []
        k = len(need_size)
        if k > 0:
            size_events = (ffi.daos_event_t * k)()
            total_sizes = [ffi.daos_size_t() for _ in range(k)]
            inited = [False] * k
            ev_to_pos: dict[int, int] = {}
            size_errs = [0] * k
            submitted = 0
            try:
                for pos, (_, fkey, _, aoh) in enumerate(need_size):
                    ffi.check_rc(
                        ffi.libdaos.daos_event_init(ctypes.byref(size_events[pos]), eqh, None),
                        "event_init(get_size)",
                    )
                    inited[pos] = True
                    ev_to_pos[ctypes.addressof(size_events[pos])] = pos
                    rc = ffi.libdaos.daos_array_get_size(
                        aoh,
                        ffi.DAOS_TX_NONE,
                        ctypes.byref(total_sizes[pos]),
                        ctypes.byref(size_events[pos]),
                    )
                    if rc == _DER_NONEXIST:
                        size_errs[pos] = _DER_NONEXIST
                        ffi.libdaos.daos_event_fini(ctypes.byref(size_events[pos]))
                        inited[pos] = False
                    else:
                        ffi.check_rc(rc, f"array_get_size_async({fkey})")
                        submitted += 1

                ev_ptrs = (ctypes.POINTER(ffi.daos_event_t) * max(1, submitted))()
                completed = 0
                while completed < submitted:
                    rc = ffi.libdaos.daos_eq_poll(
                        eqh, 1, ffi.DAOS_EQ_WAIT, submitted - completed, ev_ptrs
                    )
                    if rc < 0:
                        ffi.check_rc(rc, "daos_eq_poll(get_size)")
                    for j in range(rc):
                        ev_ptr = ev_ptrs[j]
                        pos = ev_to_pos[ctypes.addressof(ev_ptr.contents)]
                        size_errs[pos] = ev_ptr.contents.ev_error
                    completed += rc
            finally:
                for pos in range(k):
                    if inited[pos]:
                        ffi.libdaos.daos_event_fini(ctypes.byref(size_events[pos]))

            for pos, (idx, fkey, br, aoh) in enumerate(need_size):
                err = size_errs[pos]
                if err == _DER_NONEXIST or (err == 0 and total_sizes[pos].value == 0):
                    if not prefer_kv:
                        fallback_kv.append((idx, fkey, br))
                    continue
                ffi.check_rc(err, f"array_get_size({fkey})")
                known_size.append((idx, br, aoh, max(0, total_sizes[pos].value - _ARRAY_HDR_SIZE)))

        # Batched KV fallback for chunks that compressed below _INLINE_THRESHOLD
        if fallback_kv:
            fb_vals = self._kv_get_batch_sync([fk for _, fk, _ in fallback_kv], eqh=eqh)
            for (idx, _, br), kv_val in zip(fallback_kv, fb_vals):
                if kv_val is not None and len(kv_val) >= 1 and kv_val[0] == 2:
                    results[idx] = self._slice_bytes(kv_val[1:], br)

        # Build active read list from all resolved sizes
        for idx, br, aoh, size in known_size:
            if isinstance(br, RangeByteRequest):
                offset = br.start
                length = max(0, min(br.end, size) - offset)
            elif isinstance(br, OffsetByteRequest):
                offset = br.offset
                length = max(0, size - offset)
            elif isinstance(br, SuffixByteRequest):
                length = min(br.suffix, size)
                offset = size - length
            else:
                offset, length = 0, size

            out = np.empty(length, dtype=np.uint8)
            results[idx] = out
            if length > 0:
                active.append((idx, aoh, out, _ARRAY_HDR_SIZE + offset, length))

        # --- Phase 2: Pipeline daos_array_read asynchronously on `eqh` ---
        m = len(active)
        if m == 0:
            return results

        events = (ffi.daos_event_t * m)()
        rgs = (ffi.daos_range_t * m)()
        iovs = (ffi.d_iov_t * m)()
        sgls = (ffi.d_sg_list_t * m)()
        iods = (ffi.daos_array_iod_t * m)()
        keepalive: list[object] = []

        for i, (_, aoh, out, offset, length) in enumerate(active):
            ffi.check_rc(ffi.libdaos.daos_event_init(ctypes.byref(events[i]), eqh, None), "event_init")
            iovs[i].iov_buf = ctypes.c_void_p(out.ctypes.data)
            iovs[i].iov_buf_len = length
            iovs[i].iov_len = length

            sgls[i].sg_nr = 1
            sgls[i].sg_nr_out = 0
            sgls[i].sg_iovs = ctypes.pointer(iovs[i])

            rgs[i].rg_idx = offset
            rgs[i].rg_len = length

            iods[i].arr_nr = 1
            iods[i].arr_rgs = ctypes.pointer(rgs[i])
            iods[i].arr_nr_short_read = 0
            iods[i].arr_nr_read = 0

            ffi.check_rc(
                ffi.libdaos.daos_array_read(
                    aoh,
                    ffi.DAOS_TX_NONE,
                    ctypes.byref(iods[i]),
                    ctypes.byref(sgls[i]),
                    ctypes.byref(events[i]),
                ),
                "array_read_async",
            )

        ev_ptrs = (ctypes.POINTER(ffi.daos_event_t) * m)()
        completed = 0
        try:
            while completed < m:
                rc = ffi.libdaos.daos_eq_poll(eqh, 1, ffi.DAOS_EQ_WAIT, m - completed, ev_ptrs)
                if rc < 0:
                    ffi.check_rc(rc, "daos_eq_poll(read)")
                for j in range(rc):
                    ffi.check_rc(ev_ptrs[j].contents.ev_error, "array_read_completion")
                completed += rc
        finally:
            for i in range(m):
                ffi.libdaos.daos_event_fini(ctypes.byref(events[i]))

        _t_arr_ms = (time.perf_counter() - _t_arr0) * 1e3
        with _READ_PROFILE_LOCK:
            _READ_PROFILE['batches'] += 1
            _READ_PROFILE['chunks'] += len(chunk_reqs)
            _READ_PROFILE['kv_ms'] += _t_kv_ms
            _READ_PROFILE['arr_ms'] += _t_arr_ms
            _READ_PROFILE['hint'] = self._chunk_bytes_hint
            _READ_PROFILE['eff_w'] = self._effective_workers()
        return results

    # --- Zarr v3 Store Async API ---

    async def get(
        self,
        key: str,
        prototype: BufferPrototype | None = None,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        await self._ensure_open()
        if prototype is None:
            prototype = default_buffer_prototype()
        self._validate_byte_range(byte_range)
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Buffer | None] = loop.create_future()
        self._pending_reads.append((key, prototype, byte_range, fut))

        timer = getattr(self, "_get_timer", None)
        if (not _is_chunk_key(key)) or len(self._pending_reads) >= 32:
            if timer is not None:
                timer.cancel()
                self._get_timer = None
            if not self._get_scheduled:
                self._get_scheduled = True
                loop.call_soon(self._flush_get_batch, loop)
        elif not self._get_scheduled and timer is None:
            _delay = 0.002 if (self._chunk_bytes_hint and self._chunk_bytes_hint > self._INLINE_THRESHOLD) else 0.0005
            self._get_timer = loop.call_later(_delay, self._flush_get_batch, loop)
        return await fut

    def _flush_get_batch(self, loop: asyncio.AbstractEventLoop) -> None:
        self._get_scheduled = False
        timer = getattr(self, "_get_timer", None)
        if timer is not None:
            timer.cancel()
            self._get_timer = None
        if not self._pending_reads:
            return

        batch = self._pending_reads[: self._MAX_BATCH_SIZE]
        del self._pending_reads[: self._MAX_BATCH_SIZE]

        if self._pending_reads:
            self._get_scheduled = True
            loop.call_soon(self._flush_get_batch, loop)

        executor = self._ensure_executor()
        n_shards = min(self._effective_workers(), len(batch))
        for i in range(n_shards):
            shard = batch[i::n_shards]
            if shard:
                loop.run_in_executor(executor, self._run_read_shard, loop, shard)

    def _run_read_shard(self, loop: asyncio.AbstractEventLoop, shard: list) -> None:
        try:
            eqh = self._get_thread_eq()
            results: list[Buffer | None] = [None] * len(shard)
            chunk_indices: list[int] = []
            chunk_reqs: list[tuple[str, ByteRequest | None]] = []

            for idx, (key, prototype, br, _) in enumerate(shard):
                self._validate_byte_range(br)
                fkey = self._full_key(key)
                if _is_chunk_key(key):
                    chunk_indices.append(idx)
                    chunk_reqs.append((fkey, br))
                else:
                    raw = self._kv_get_sync(fkey)
                    if raw is not None:
                        if key.endswith("zarr.json"):
                            inferred = _infer_chunk_bytes_from_zarr_json(raw)
                            if inferred is not None:
                                self._chunk_bytes_hint = inferred
                        results[idx] = _wrap_buffer(prototype, self._slice_bytes(raw, br))

            if chunk_reqs:
                if self._chunk_bytes_hint and self._chunk_bytes_hint > self._INLINE_THRESHOLD:
                    with _LARGE_IO_SEM:
                        chunk_out = self._read_arrays_batch_sync(chunk_reqs, eqh=eqh)
                else:
                    chunk_out = self._read_arrays_batch_sync(chunk_reqs, eqh=eqh)
                for idx, raw in zip(chunk_indices, chunk_out):
                    if raw is not None:
                        prototype = shard[idx][1]
                        results[idx] = _wrap_buffer(prototype, raw)

            for (_, _, _, fut), buf in zip(shard, results):
                if not fut.done():
                    loop.call_soon_threadsafe(fut.set_result, buf)
        except Exception as exc:
            for _, _, _, fut in shard:
                if not fut.done():
                    loop.call_soon_threadsafe(fut.set_exception, exc)

    async def get_partial_values(
        self,
        prototype: BufferPrototype,
        key_ranges: Iterable[tuple[str, ByteRequest | None]],
    ) -> list[Buffer | None]:
        await self._ensure_open()
        loop = asyncio.get_running_loop()
        reqs = list(key_ranges)
        if not reqs:
            return []
        for _, br in reqs:
            self._validate_byte_range(br)

        executor = self._ensure_executor()
        results: list[Buffer | None] = [None] * len(reqs)
        meta_reqs: list[tuple[int, str, str, ByteRequest | None]] = []
        chunk_reqs: list[tuple[int, str, ByteRequest | None]] = []

        for i, (key, br) in enumerate(reqs):
            fkey = self._full_key(key)
            if _is_chunk_key(key):
                chunk_reqs.append((i, fkey, br))
            else:
                meta_reqs.append((i, key, fkey, br))

        if meta_reqs:
            def _run_meta() -> list[tuple[int, Buffer | None]]:
                out: list[tuple[int, Buffer | None]] = []
                for idx, key, fkey, br in meta_reqs:
                    raw = self._kv_get_sync(fkey)
                    if raw is not None:
                        if key.endswith("zarr.json"):
                            inferred = _infer_chunk_bytes_from_zarr_json(raw)
                            if inferred is not None:
                                self._chunk_bytes_hint = inferred
                        out.append((idx, _wrap_buffer(prototype, self._slice_bytes(raw, br))))
                return out

            for idx, buf in await loop.run_in_executor(executor, _run_meta):
                results[idx] = buf

        if chunk_reqs:
            n_shards = min(self._effective_workers(), len(chunk_reqs))

            def _run_chunk_shard(
                shard: list[tuple[int, str, ByteRequest | None]],
            ) -> list[tuple[int, Buffer | None]]:
                eqh = self._get_thread_eq()
                vals = self._read_arrays_batch_sync([(fk, br) for _, fk, br in shard], eqh=eqh)
                return [
                    (idx, _wrap_buffer(prototype, val) if val is not None else None)
                    for (idx, _, _), val in zip(shard, vals)
                ]

            futs = [
                loop.run_in_executor(executor, _run_chunk_shard, chunk_reqs[s::n_shards])
                for s in range(n_shards)
            ]
            for shard_out in await asyncio.gather(*futs):
                for idx, buf in shard_out:
                    results[idx] = buf

        return results

    async def set(self, key: str, value: Buffer) -> None:
        await self._ensure_open()
        self._check_writable()
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()
        self._pending_writes.append((key, value, fut))

        # Flush immediately for metadata keys or full batches; coalesce staggered
        # chunk writes for 0.5 ms so all 4 DAOS workers stay saturated.
        if (not _is_chunk_key(key)) or len(self._pending_writes) >= 32:
            if self._set_timer is not None:
                self._set_timer.cancel()
                self._set_timer = None
            self._set_timer = loop.call_soon(self._flush_set_batch, loop)
        elif self._set_timer is None:
            self._set_timer = loop.call_later(0.002, self._flush_set_batch, loop)
        await fut

    def _flush_set_batch(self, loop: asyncio.AbstractEventLoop) -> None:
        self._set_timer = None
        if not self._pending_writes:
            return

        batch = self._pending_writes[: self._MAX_BATCH_SIZE]
        del self._pending_writes[: self._MAX_BATCH_SIZE]

        if self._pending_writes:
            self._set_timer = loop.call_soon(self._flush_set_batch, loop)

        executor = self._ensure_executor()
        n_shards = min(self._effective_workers(), len(batch))
        for i in range(n_shards):
            shard = batch[i::n_shards]
            if shard:
                loop.run_in_executor(executor, self._run_write_shard, loop, shard)

    def _run_write_shard(self, loop: asyncio.AbstractEventLoop, shard: list) -> None:
        try:
            eqh = self._get_thread_eq()
            chunk_items: list[tuple[str, memoryview]] = []
            for key, value, _ in shard:
                fkey = self._full_key(key)
                mv = _buf_to_mv(value)
                if _is_chunk_key(key):
                    chunk_items.append((fkey, mv))
                else:
                    self._kv_put_sync(fkey, mv)

            if chunk_items:
                if self._chunk_bytes_hint and self._chunk_bytes_hint > self._INLINE_THRESHOLD:
                    with _LARGE_IO_SEM:
                        self._write_arrays_batch_sync(chunk_items, eqh=eqh)
                else:
                    self._write_arrays_batch_sync(chunk_items, eqh=eqh)

            for _, _, fut in shard:
                if not fut.done():
                    loop.call_soon_threadsafe(fut.set_result, None)
        except Exception as exc:
            for _, _, fut in shard:
                if not fut.done():
                    loop.call_soon_threadsafe(fut.set_exception, exc)

    async def set_many(self, values: Iterable[tuple[str, Buffer]]) -> None:
        await self._ensure_open()
        self._check_writable()
        items = [(key, self._full_key(key), _buf_to_mv(buf)) for key, buf in values]
        loop = asyncio.get_running_loop()

        def _op() -> None:
            meta_items: list[tuple[str, bytes | memoryview]] = []
            chunk_items: list[tuple[str, memoryview]] = []
            for key, fkey, mv in items:
                if _is_chunk_key(key):
                    if len(mv) <= self._INLINE_THRESHOLD:
                        _arr = np.empty(1 + len(mv), dtype=np.uint8)
                        _arr[0] = 2
                        if len(mv):
                            _arr[1:] = np.frombuffer(mv, dtype=np.uint8)
                        buf = memoryview(_arr)
                        meta_items.append((fkey, buf))
                    else:
                        chunk_items.append((fkey, mv))
                else:
                    if fkey.endswith("zarr.json"):
                        inferred = _infer_chunk_bytes_from_zarr_json(mv)
                        if inferred is not None:
                            self._chunk_bytes_hint = inferred
                    meta_items.append((fkey, mv if len(mv) > 0 else _EMPTY_KV_SENTINEL))
            if meta_items:
                self._kv_put_batch_sync(meta_items)
            if chunk_items:
                if self._chunk_bytes_hint and self._chunk_bytes_hint > self._INLINE_THRESHOLD:
                    with _LARGE_IO_SEM:
                        self._write_arrays_batch_sync(chunk_items)
                else:
                    self._write_arrays_batch_sync(chunk_items)

        await loop.run_in_executor(self._ensure_executor(), _op)

    async def exists(self, key: str) -> bool:
        await self._ensure_open()
        fkey = self._full_key(key)
        loop = asyncio.get_running_loop()

        def _op() -> bool:
            sz = ffi.daos_size_t(ffi.DAOS_REC_ANY)
            rc = ffi.libdaos.daos_kv_get(
                self._kv_oh, ffi.DAOS_TX_NONE, 0, fkey.encode("utf-8"), ctypes.byref(sz), None, None
            )
            if rc != 0:
                return False
            if sz.value > 0:
                return True
            return False

        return await loop.run_in_executor(_CTX.executor, _op)

    async def delete(self, key: str) -> None:
        await self._ensure_open()
        self._check_writable()
        fkey = self._full_key(key)
        loop = asyncio.get_running_loop()

        def _op() -> None:
            if _is_chunk_key(key):
                oid = self._array_oid(fkey)
                self._evict_array_handle(oid)
                aoh = ffi.daos_handle_t()
                rc = ffi.libdaos.daos_array_open_with_attr(
                    _CTX.coh, oid, ffi.DAOS_TX_NONE, ffi.DAOS_OO_RW,
                    1, self.stripe_size, ctypes.byref(aoh), None,
                )
                if rc == 0:
                    ffi.libdaos.daos_array_destroy(aoh, ffi.DAOS_TX_NONE, None)
                    ffi.libdaos.daos_array_close(aoh, None)
            ffi.libdaos.daos_kv_remove(self._kv_oh, ffi.DAOS_TX_NONE, 0, fkey.encode("utf-8"), None)

        await loop.run_in_executor(_CTX.executor, _op)

    def _list_keys_sync(self) -> list[str]:
        keys: list[str] = []
        anchor = ffi.daos_anchor_t()
        buf = ctypes.create_string_buffer(65536)
        kds = (ffi.daos_key_desc_t * 256)()

        while not ffi.anchor_is_eof(anchor):
            nr = ctypes.c_uint32(256)
            iov = ffi.d_iov_t(iov_buf=ctypes.cast(buf, ctypes.c_void_p), iov_buf_len=65536, iov_len=0)
            sgl = ffi.d_sg_list_t(sg_nr=1, sg_nr_out=0, sg_iovs=ctypes.pointer(iov))
            ffi.check_rc(
                ffi.libdaos.daos_kv_list(
                    self._kv_oh,
                    ffi.DAOS_TX_NONE,
                    ctypes.byref(nr),
                    kds,
                    ctypes.byref(sgl),
                    ctypes.byref(anchor),
                    None,
                ),
                "daos_kv_list",
            )
            if nr.value == 0:
                continue
            offset = 0
            raw_bytes = buf.raw
            for i in range(nr.value):
                klen = kds[i].kd_key_len
                k_str = raw_bytes[offset : offset + klen].decode("utf-8")
                offset += klen
                if self.prefix:
                    if k_str.startswith(f"{self.prefix}/"):
                        keys.append(k_str[len(self.prefix) + 1 :])
                else:
                    keys.append(k_str)
        return keys

    def with_read_only(self, read_only: bool = False) -> "DAOSArrayStore":
        return type(self)(
            pool=self.pool,
            cont=self.cont,
            prefix=self.prefix,
            read_only=read_only,
            stripe_size=self.stripe_size,
        )

    async def list(self) -> AsyncGenerator[str, None]:
        await self._ensure_open()
        loop = asyncio.get_running_loop()
        keys = await loop.run_in_executor(_CTX.executor, self._list_keys_sync)
        for k in keys:
            yield k

    async def list_prefix(self, prefix: str) -> AsyncGenerator[str, None]:
        clean = prefix.lstrip("/")
        async for k in self.list():
            if k.startswith(clean):
                yield k

    async def list_dir(self, prefix: str) -> AsyncGenerator[str, None]:
        clean = prefix.strip("/")
        pfx = f"{clean}/" if clean else ""
        seen: set[str] = set()
        async for k in self.list():
            if k.startswith(pfx):
                rest = k[len(pfx) :]
                entry = rest.split("/", 1)[0]
                if entry and entry not in seen:
                    seen.add(entry)
                    yield entry
