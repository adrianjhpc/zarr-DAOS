from __future__ import annotations

import asyncio
import atexit
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import math
from typing import AsyncGenerator, Iterable

import numpy as np
from zarr.abc.store import ByteRequest, OffsetByteRequest, RangeByteRequest, Store, SuffixByteRequest
from zarr.core.buffer import Buffer, BufferPrototype, default_buffer_prototype

from . import libdaos_ffi as ffi

_STRIPE_THRESHOLD = 256 * 1024  # Use OC_SX multi-target striping at >= 256 KiB
_DER_EXIST = -1004
_DER_NONEXIST = -1005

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
    """Return a zero-copy void* pointer and keepalive object for any readable memoryview (even readonly)."""
    arr = np.frombuffer(mv, dtype=np.uint8)
    return arr.ctypes.data_as(ctypes.c_void_p), arr


class _GlobalDAOSContext:
    """Process-wide single-thread DAOS fabric context (prevents multi-thread OFI hangs)."""

    def __init__(self) -> None:
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="libdaos_ofi")
        self.initialized = False
        self.pool_name: str | None = None
        self.cont_name: str | None = None
        self.poh = ffi.daos_handle_t(ffi.DAOS_HDL_INVAL)
        self.coh = ffi.daos_handle_t(ffi.DAOS_HDL_INVAL)
        self.eqh = ffi.daos_handle_t(ffi.DAOS_HDL_INVAL)
        self.oc_s1: int = 0
        self.oc_sx: int = 0
        atexit.register(self._shutdown)

    def ensure_open(self, pool: str, cont: str) -> None:
        def _open() -> None:
            if not self.initialized:
                ffi.check_rc(ffi.libdaos.daos_init(), "daos_init")
                self.oc_s1 = ffi.resolve_oclass("S1")
                self.oc_sx = ffi.resolve_oclass("SX")
                ffi.check_rc(ffi.libdaos.daos_eq_create(ctypes.byref(self.eqh)), "daos_eq_create")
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
            if self.eqh.value != ffi.DAOS_HDL_INVAL:
                ffi.libdaos.daos_eq_destroy(self.eqh, 0)
            ffi.libdaos.daos_fini()

        try:
            self.executor.submit(_fini).result(timeout=5)
        except Exception:
            pass
        self.executor.shutdown(wait=False)


_CTX = _GlobalDAOSContext()


class DAOSArrayStore(Store):
    """Zero-copy Zarr v3 Store backed by libdaos (daos_kv + pipelined daos_array)."""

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
        self.pool = pool
        self.cont = cont
        self.prefix = prefix.strip("/")
        self.stripe_size = stripe_size
        self._kv_oh = ffi.daos_handle_t(ffi.DAOS_HDL_INVAL)
        self._chunk_bytes_hint: int | None = None
        self._pending_writes: list[tuple[str, Buffer]] = []
        self._flush_future: asyncio.Future[None] | None = None
        _CTX.ensure_open(pool, cont)
        _CTX.executor.submit(self._open_kv_sync).result()

    async def _open(self) -> None:
        if self._is_open:
            raise ValueError("store is already open")
        await super()._open()
        if self._kv_oh.value == ffi.DAOS_HDL_INVAL:
            _CTX.ensure_open(self.pool, self.cont)
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(_CTX.executor, self._open_kv_sync)

    def _full_key(self, key: str) -> str:
        clean = key.lstrip("/")
        return f"{self.prefix}/{clean}" if self.prefix else clean

    def _open_kv_sync(self) -> None:
        o_flags = ffi.DAOS_OO_RO if self.read_only else ffi.DAOS_OO_RW
        kv_oid = ffi.make_oid(_CTX.coh, f"zarr_root_kv:{self.prefix}", ffi.DAOS_OT_KV_HASHED, _CTX.oc_sx)
        ffi.check_rc(
            ffi.libdaos.daos_kv_open(_CTX.coh, kv_oid, o_flags, ctypes.byref(self._kv_oh), None),
            "daos_kv_open",
        )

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

    def _ensure_open_sync(self) -> None:
        if not self._is_open:
            _CTX.ensure_open(self.pool, self.cont)
            _CTX.executor.submit(self._open_kv_sync).result()
            self._is_open = True

    def get_sync(
        self,
        key: str,
        prototype: BufferPrototype | None = None,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        self._ensure_open_sync()
        if prototype is None:
            prototype = default_buffer_prototype()
        if byte_range is not None and not isinstance(
            byte_range, (RangeByteRequest, OffsetByteRequest, SuffixByteRequest)
        ):
            raise ValueError(f"Unexpected byte_range, got {byte_range!r}")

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
        return prototype.buffer.from_bytes(raw) if raw is not None else None

    def set_sync(self, key: str, value: Buffer) -> None:
        self._ensure_open_sync()
        self._check_writable()
        fkey = self._full_key(key)
        mv = _buf_to_mv(value)

        def _op() -> None:
            if _is_chunk_key(key):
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
                aoh = ffi.daos_handle_t()
                cell_sz, chunk_sz = ffi.daos_size_t(), ffi.daos_size_t()
                rc = ffi.libdaos.daos_array_open(
                    _CTX.coh, oid, ffi.DAOS_TX_NONE, ffi.DAOS_OO_RW,
                    ctypes.byref(cell_sz), ctypes.byref(chunk_sz), ctypes.byref(aoh), None,
                )
                if rc == 0:
                    ffi.libdaos.daos_array_destroy(aoh, ffi.DAOS_TX_NONE, None)
                    ffi.libdaos.daos_array_close(aoh, None)
            ffi.libdaos.daos_kv_remove(self._kv_oh, ffi.DAOS_TX_NONE, 0, fkey.encode("utf-8"), None)

        _CTX.executor.submit(_op).result()

    def __setstate__(self, state: dict[str, object]) -> None:
        self.pool = str(state["pool"])
        self.cont = str(state["cont"])
        self.prefix = str(state["prefix"])
        self._read_only = bool(state["read_only"])
        self.stripe_size = int(state["stripe_size"])  # type: ignore[arg-type]
        self._kv_oh = ffi.daos_handle_t(ffi.DAOS_HDL_INVAL)
        self._chunk_bytes_hint = None
        self._pending_writes = []
        self._flush_future = None
        self._is_open = bool(state["_is_open"])
        if self._is_open:
            _CTX.ensure_open(self.pool, self.cont)
            _CTX.executor.submit(self._open_kv_sync).result()

    def close(self) -> None:
        super().close()
        self._is_open = False
        if self._kv_oh.value != ffi.DAOS_HDL_INVAL:
            kv = self._kv_oh
            self._kv_oh = ffi.daos_handle_t(ffi.DAOS_HDL_INVAL)
            _CTX.executor.submit(lambda: ffi.libdaos.daos_kv_close(kv, None)).result()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DAOSArrayStore):
            return NotImplemented
        return (
            self.pool == other.pool
            and self.cont == other.cont
            and self.prefix == other.prefix
            and self.read_only == other.read_only
        )

    def _select_oclass(self, nbytes: int | None = None) -> int:
        sz = nbytes if nbytes is not None else (self._chunk_bytes_hint or 0)
        return _CTX.oc_sx if sz >= _STRIPE_THRESHOLD else _CTX.oc_s1

    def _array_oid(self, fkey: str, nbytes: int | None = None) -> ffi.daos_obj_id_t:
        return ffi.make_oid(_CTX.coh, f"zarr_chunk:{fkey}", ffi.DAOS_OT_ARRAY, self._select_oclass(nbytes))

    # --- KV metadata helpers ---

    _INLINE_THRESHOLD: int = 262144  # 256 KiB

    @staticmethod
    def _slice_bytes(data: bytearray, br: ByteRequest | None) -> bytearray:
        if br is None:
            return data
        if isinstance(br, RangeByteRequest):
            return data[br.start : br.end]
        if isinstance(br, OffsetByteRequest):
            return data[br.offset :]
        if isinstance(br, SuffixByteRequest):
            return data[-br.suffix :] if br.suffix > 0 else bytearray(0)
        return data

    def _kv_get_sync(self, fkey: str) -> bytearray | None:
        b_key = fkey.encode("utf-8")
        # Fast path: 1-RPC fetch into a 256 KiB + 16 B buffer
        hint = self._chunk_bytes_hint
        buf_len = (hint + 64) if (hint and hint <= self._INLINE_THRESHOLD) else (self._INLINE_THRESHOLD + 16)
        out = bytearray(buf_len)
        c_buf = (ctypes.c_char * buf_len).from_buffer(out)
        sz = ffi.daos_size_t(buf_len)
        rc = ffi.libdaos.daos_kv_get(self._kv_oh, ffi.DAOS_TX_NONE, 0, b_key, ctypes.byref(sz), c_buf, None)
        if rc == 0:
            if sz.value == 0:
                rel_key = fkey[len(self.prefix) + 1 :] if self.prefix else fkey
                return bytearray(0) if rel_key in self._list_keys_sync() else None
            del c_buf
            del out[sz.value :]
            return out
        if rc == _DER_NONEXIST:
            return None

        # Fallback for values larger than buf_len: 2-step size query + fetch
        sz = ffi.daos_size_t(ffi.DAOS_REC_ANY)
        rc = ffi.libdaos.daos_kv_get(self._kv_oh, ffi.DAOS_TX_NONE, 0, b_key, ctypes.byref(sz), None, None)
        if rc == _DER_NONEXIST:
            return None
        ffi.check_rc(rc, f"kv_get_size({fkey})")
        if sz.value == 0:
            rel_key = fkey[len(self.prefix) + 1 :] if self.prefix else fkey
            return bytearray(0) if rel_key in self._list_keys_sync() else None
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
            ffi.check_rc(
                ffi.libdaos.daos_kv_put(self._kv_oh, ffi.DAOS_TX_NONE, 0, b_key, 0, None, None),
                f"kv_put({fkey})",
            )
            return
        ptr, keep = _mv_to_void_ptr(mv)
        ffi.check_rc(
            ffi.libdaos.daos_kv_put(self._kv_oh, ffi.DAOS_TX_NONE, 0, b_key, nbytes, ptr, None),
            f"kv_put({fkey})",
        )
        del keep


    def _kv_put_batch_sync(self, items: list[tuple[str, bytes | bytearray | memoryview]]) -> None:
        m = len(items)
        if m == 0:
            return
        if m == 1:
            fkey, data = items[0]
            self._kv_put_sync(fkey, memoryview(data))
            return
        events = (ffi.daos_event_t * m)()
        keep: list[object] = []
        for i, (fkey, data) in enumerate(items):
            ffi.check_rc(ffi.libdaos.daos_event_init(ctypes.byref(events[i]), _CTX.eqh, None), "kv_put_ev_init")
            b_key = fkey.encode("utf-8")
            mv = memoryview(data)
            nbytes = len(mv)
            ptr, arr_keep = _mv_to_void_ptr(mv) if nbytes else (None, None)
            keep.extend((b_key, mv, arr_keep))
            ffi.check_rc(
                ffi.libdaos.daos_kv_put(self._kv_oh, ffi.DAOS_TX_NONE, 0, b_key, nbytes, ptr, ctypes.byref(events[i])),
                f"kv_put_async({fkey})",
            )
        ev_ptrs = (ctypes.POINTER(ffi.daos_event_t) * m)()
        completed = 0
        try:
            while completed < m:
                rc = ffi.libdaos.daos_eq_poll(_CTX.eqh, 1, ffi.DAOS_EQ_WAIT, m - completed, ev_ptrs)
                if rc < 0:
                    ffi.check_rc(rc, "daos_eq_poll(kv_put)")
                for j in range(rc):
                    ffi.check_rc(ev_ptrs[j].contents.ev_error, "kv_put_completion")
                completed += rc
        finally:
            for i in range(m):
                ffi.libdaos.daos_event_fini(ctypes.byref(events[i]))

    def _kv_get_batch_sync(self, fkeys: list[str]) -> list[bytearray | None]:
        m = len(fkeys)
        if m == 0:
            return []
        if m == 1:
            return [self._kv_get_sync(fkeys[0])]
        hint = self._chunk_bytes_hint
        buf_len = (hint + 64) if (hint and hint <= self._INLINE_THRESHOLD) else (self._INLINE_THRESHOLD + 16)
        events = (ffi.daos_event_t * m)()
        sizes = [ffi.daos_size_t(buf_len) for _ in range(m)]
        inited = [False] * m
        outs = [bytearray(buf_len) for _ in range(m)]
        c_bufs: list[object] = [(ctypes.c_char * buf_len).from_buffer(o) for o in outs]
        b_keys = [k.encode("utf-8") for k in fkeys]
        ev_to_idx: dict[int, int] = {}
        submitted = 0
        try:
            for i in range(m):
                ffi.check_rc(ffi.libdaos.daos_event_init(ctypes.byref(events[i]), _CTX.eqh, None), "kv_get_ev_init")
                inited[i] = True
                ev_to_idx[ctypes.addressof(events[i])] = i
                rc = ffi.libdaos.daos_kv_get(
                    self._kv_oh, ffi.DAOS_TX_NONE, 0, b_keys[i], ctypes.byref(sizes[i]), c_bufs[i], ctypes.byref(events[i])
                )
                if rc == _DER_NONEXIST:
                    sizes[i].value = 0
                    ffi.libdaos.daos_event_fini(ctypes.byref(events[i]))
                    inited[i] = False
                else:
                    ffi.check_rc(rc, f"kv_get_async({fkeys[i]})")
                    submitted += 1

            results: list[bytearray | None] = [None] * m
            ev_ptrs = (ctypes.POINTER(ffi.daos_event_t) * max(1, submitted))()
            completed = 0
            while completed < submitted:
                rc = ffi.libdaos.daos_eq_poll(_CTX.eqh, 1, ffi.DAOS_EQ_WAIT, submitted - completed, ev_ptrs)
                if rc < 0:
                    ffi.check_rc(rc, "daos_eq_poll(kv_get)")
                for j in range(rc):
                    ev_ptr = ev_ptrs[j]
                    idx = ev_to_idx[ctypes.addressof(ev_ptr.contents)]
                    err = ev_ptr.contents.ev_error
                    if err == 0 and sizes[idx].value > 0:
                        c_bufs[idx] = None  # release buffer export before resizing
                        del outs[idx][sizes[idx].value :]
                        results[idx] = outs[idx]
                    elif err != _DER_NONEXIST:
                        results[idx] = self._kv_get_sync(fkeys[idx])
                completed += rc
            return results
        finally:
            for i in range(m):
                if inited[i]:
                    ffi.libdaos.daos_event_fini(ctypes.byref(events[i]))

    # --- Pipelined Batch Array Write / Read ---

    def _open_or_create_array(self, fkey: str, nbytes: int) -> ffi.daos_handle_t:
        oid = self._array_oid(fkey, nbytes)
        aoh = ffi.daos_handle_t()
        rc = ffi.libdaos.daos_array_create(
            _CTX.coh, oid, ffi.DAOS_TX_NONE, 1, self.stripe_size, ctypes.byref(aoh), None
        )
        if rc == _DER_EXIST:
            cell_sz, chunk_sz = ffi.daos_size_t(), ffi.daos_size_t()
            rc = ffi.libdaos.daos_array_open(
                _CTX.coh, oid, ffi.DAOS_TX_NONE, ffi.DAOS_OO_RW,
                ctypes.byref(cell_sz), ctypes.byref(chunk_sz), ctypes.byref(aoh), None,
            )
            ffi.check_rc(rc, f"array_open_rw({fkey})")
            # Truncate existing array to exact target size before writing
            ffi.check_rc(
                ffi.libdaos.daos_array_set_size(aoh, ffi.DAOS_TX_NONE, nbytes, None),
                f"array_set_size({fkey})",
            )
        else:
            ffi.check_rc(rc, f"array_create({fkey})")
        return aoh

    def _write_arrays_batch_sync(self, chunk_items: list[tuple[str, memoryview]]) -> None:
        if not chunk_items:
            return

        # Route small chunks (<= _INLINE_THRESHOLD) directly into KV with 0x02 prefix
        # so _read_arrays_batch_sync's prefer_kv fast path hits on the first RPC.
        inline_items: list[tuple[str, bytes]] = []
        array_items: list[tuple[str, memoryview]] = []
        for fkey, mv in chunk_items:
            if len(mv) <= self._INLINE_THRESHOLD:
                inline_items.append((fkey, b"\x02" + bytes(mv)))
            else:
                array_items.append((fkey, mv))

        if inline_items:
            self._kv_put_batch_sync(inline_items)

        n = len(array_items)
        if n == 0:
            return

        # --- Phase 1: Pipeline daos_array_create asynchronously ---
        aohs = [ffi.daos_handle_t() for _ in range(n)]
        create_events = (ffi.daos_event_t * n)()

        for i, (fkey, mv) in enumerate(array_items):
            nbytes = len(mv)
            oid = self._array_oid(fkey, nbytes)
            ffi.check_rc(
                ffi.libdaos.daos_event_init(ctypes.byref(create_events[i]), _CTX.eqh, None),
                "event_init(create)",
            )
            ffi.check_rc(
                ffi.libdaos.daos_array_create(
                    _CTX.coh,
                    oid,
                    ffi.DAOS_TX_NONE,
                    1,
                    self.stripe_size,
                    ctypes.byref(aohs[i]),
                    ctypes.byref(create_events[i]),
                ),
                f"array_create_async({fkey})",
            )

        ev_ptrs = (ctypes.POINTER(ffi.daos_event_t) * n)()
        completed = 0
        try:
            while completed < n:
                rc = ffi.libdaos.daos_eq_poll(
                    _CTX.eqh, 1, ffi.DAOS_EQ_WAIT, n - completed, ev_ptrs
                )
                if rc < 0:
                    ffi.check_rc(rc, "daos_eq_poll(create)")
                completed += rc
        finally:
            for i in range(n):
                ffi.libdaos.daos_event_fini(ctypes.byref(create_events[i]))

        # Handle any chunks that already existed (_DER_EXIST) and separate non-empty writes
        non_empty: list[tuple[str, memoryview, ffi.daos_handle_t]] = []
        for i, (fkey, mv) in enumerate(array_items):
            nbytes = len(mv)
            err = create_events[i].ev_error
            if err == _DER_EXIST:
                oid = self._array_oid(fkey, nbytes)
                cell_sz, chunk_sz = ffi.daos_size_t(), ffi.daos_size_t()
                rc = ffi.libdaos.daos_array_open(
                    _CTX.coh,
                    oid,
                    ffi.DAOS_TX_NONE,
                    ffi.DAOS_OO_RW,  # <-- fixed: was missing
                    ctypes.byref(cell_sz),
                    ctypes.byref(chunk_sz),
                    ctypes.byref(aohs[i]),
                    None,
                )
                ffi.check_rc(rc, f"array_open_rw({fkey})")
                ffi.check_rc(
                    ffi.libdaos.daos_array_set_size(aohs[i], ffi.DAOS_TX_NONE, nbytes, None),
                    f"array_set_size({fkey})",
                )
            elif err != 0:
                ffi.check_rc(err, f"array_create_completion({fkey})")

            if nbytes == 0:
                ffi.libdaos.daos_array_close(aohs[i], None)
            else:
                non_empty.append((fkey, mv, aohs[i]))

        # --- Phase 2: Pipeline daos_array_write asynchronously ---
        m = len(non_empty)
        if m > 0:
            write_events = (ffi.daos_event_t * m)()
            keepalive: list[object] = []
            for i, (fkey, mv, aoh) in enumerate(non_empty):
                nbytes = len(mv)
                ffi.check_rc(
                    ffi.libdaos.daos_event_init(ctypes.byref(write_events[i]), _CTX.eqh, None),
                    "event_init(write)",
                )
                ptr, arr_keep = _mv_to_void_ptr(mv)
                iov = ffi.d_iov_t(iov_buf=ptr, iov_buf_len=nbytes, iov_len=nbytes)
                sgl = ffi.d_sg_list_t(sg_nr=1, sg_nr_out=0, sg_iovs=ctypes.pointer(iov))
                rg = ffi.daos_range_t(rg_idx=0, rg_len=nbytes)
                iod = ffi.daos_array_iod_t(
                    arr_nr=1,
                    arr_rgs=ctypes.pointer(rg),
                    arr_nr_short_read=0,
                    arr_nr_read=0,
                )
                keepalive.extend((arr_keep, iov, sgl, rg, iod))
                ffi.check_rc(
                    ffi.libdaos.daos_array_write(
                        aoh,
                        ffi.DAOS_TX_NONE,
                        ctypes.byref(iod),
                        ctypes.byref(sgl),
                        ctypes.byref(write_events[i]),
                    ),
                    f"array_write_async({fkey})",
                )

            w_ptrs = (ctypes.POINTER(ffi.daos_event_t) * m)()
            completed = 0
            try:
                while completed < m:
                    rc = ffi.libdaos.daos_eq_poll(
                        _CTX.eqh, 1, ffi.DAOS_EQ_WAIT, m - completed, w_ptrs
                    )
                    if rc < 0:
                        ffi.check_rc(rc, "daos_eq_poll(write)")
                    for j in range(rc):
                        ffi.check_rc(w_ptrs[j].contents.ev_error, "array_write_completion")
                    completed += rc
            finally:
                for i, (_, _, aoh) in enumerate(non_empty):
                    ffi.libdaos.daos_event_fini(ctypes.byref(write_events[i]))
                    ffi.libdaos.daos_array_close(aoh, None)

        # --- Phase 3: Pipeline KV index updates asynchronously ---
        kv_events = (ffi.daos_event_t * n)()
        marker = ctypes.c_char(b"\x01")
        marker_ptr = ctypes.cast(ctypes.byref(marker), ctypes.c_void_p)
        b_keys = [fkey.encode("utf-8") for fkey, _ in chunk_items]

        for i, b_key in enumerate(b_keys):
            ffi.check_rc(
                ffi.libdaos.daos_event_init(ctypes.byref(kv_events[i]), _CTX.eqh, None),
                "event_init(kv)",
            )
            ffi.check_rc(
                ffi.libdaos.daos_kv_put(
                    self._kv_oh,
                    ffi.DAOS_TX_NONE,
                    0,
                    b_key,
                    1,
                    marker_ptr,
                    ctypes.byref(kv_events[i]),
                ),
                "kv_put_async",
            )

        kv_ptrs = (ctypes.POINTER(ffi.daos_event_t) * n)()
        completed = 0
        try:
            while completed < n:
                rc = ffi.libdaos.daos_eq_poll(
                    _CTX.eqh, 1, ffi.DAOS_EQ_WAIT, n - completed, kv_ptrs
                )
                if rc < 0:
                    ffi.check_rc(rc, "daos_eq_poll(kv_put)")
                for j in range(rc):
                    ffi.check_rc(kv_ptrs[j].contents.ev_error, "kv_put_completion")
                completed += rc
        finally:
            for i in range(n):
                ffi.libdaos.daos_event_fini(ctypes.byref(kv_events[i]))

    def _read_arrays_batch_sync(
        self, chunk_reqs: list[tuple[str, ByteRequest | None]]
    ) -> list[bytearray | None]:
        if not chunk_reqs:
            return []

        results: list[bytearray | None] = [None] * len(chunk_reqs)
        active: list[tuple[int, ffi.daos_handle_t, bytearray, int, int]] = []

        prefer_kv = (self._chunk_bytes_hint is None) or (self._chunk_bytes_hint <= self._INLINE_THRESHOLD)
        kv_vals = self._kv_get_batch_sync([fk for fk, _ in chunk_reqs]) if prefer_kv else None
        for idx, (fkey, br) in enumerate(chunk_reqs):
            if kv_vals is not None:
                kv_val = kv_vals[idx]
                if kv_val is None:
                    continue
                if len(kv_val) >= 1 and kv_val[0] == 2:
                    results[idx] = self._slice_bytes(kv_val[1:], br)
                    continue

            oid = self._array_oid(fkey)
            aoh = ffi.daos_handle_t()
            cell_sz, chunk_sz = ffi.daos_size_t(), ffi.daos_size_t()
            rc = ffi.libdaos.daos_array_open(
                _CTX.coh, oid, ffi.DAOS_TX_NONE, ffi.DAOS_OO_RO,
                ctypes.byref(cell_sz), ctypes.byref(chunk_sz), ctypes.byref(aoh), None,
            )
            if rc == _DER_NONEXIST:
                if not prefer_kv:
                    kv_val = self._kv_get_sync(fkey)
                    if kv_val is not None and len(kv_val) >= 1 and kv_val[0] == 2:
                        results[idx] = self._slice_bytes(kv_val[1:], br)
                continue
            ffi.check_rc(rc, f"array_open_ro({fkey})")

            total_sz = ffi.daos_size_t()
            ffi.check_rc(
                ffi.libdaos.daos_array_get_size(aoh, ffi.DAOS_TX_NONE, ctypes.byref(total_sz), None),
                f"array_get_size({fkey})",
            )
            size = total_sz.value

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

            out = bytearray(length)
            results[idx] = out
            if length == 0:
                ffi.libdaos.daos_array_close(aoh, None)
                continue

            active.append((idx, aoh, out, offset, length))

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
            ffi.check_rc(ffi.libdaos.daos_event_init(ctypes.byref(events[i]), _CTX.eqh, None), "event_init")
            c_buf = (ctypes.c_char * length).from_buffer(out)
            keepalive.append(c_buf)

            iovs[i].iov_buf = ctypes.cast(c_buf, ctypes.c_void_p)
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
                    aoh, ffi.DAOS_TX_NONE, ctypes.byref(iods[i]), ctypes.byref(sgls[i]), ctypes.byref(events[i])
                ),
                "array_read_async",
            )

        ev_ptrs = (ctypes.POINTER(ffi.daos_event_t) * m)()
        completed = 0
        try:
            while completed < m:
                rc = ffi.libdaos.daos_eq_poll(_CTX.eqh, 1, ffi.DAOS_EQ_WAIT, m - completed, ev_ptrs)
                if rc < 0:
                    ffi.check_rc(rc, "daos_eq_poll(read)")
                for j in range(rc):
                    ffi.check_rc(ev_ptrs[j].contents.ev_error, "array_read_completion")
                completed += rc
        finally:
            for i, (_, aoh, _, _, _) in enumerate(active):
                ffi.libdaos.daos_event_fini(ctypes.byref(events[i]))
                ffi.libdaos.daos_array_close(aoh, None)

        return results

    # --- Zarr v3 Store Async API ---

    def _flush_get_batch(self, loop: asyncio.AbstractEventLoop) -> None:
        self._get_scheduled = False
        if getattr(self, "_get_in_flight", False) or not self._get_batch:
            return
        self._get_in_flight = True
        batch = self._get_batch[:64]
        del self._get_batch[:64]

        async def _run() -> None:
            try:
                reqs = [(self._full_key(k), br) for k, br, _, _ in batch]
                raws = await loop.run_in_executor(_CTX.executor, self._read_arrays_batch_sync, reqs)
                for (_, _, proto, fut), raw in zip(batch, raws):
                    if not fut.done():
                        fut.set_result(proto.buffer.from_bytes(raw) if raw is not None else None)
            except BaseException as exc:
                for _, _, _, fut in batch:
                    if not fut.done():
                        fut.set_exception(exc)
            finally:
                self._get_in_flight = False
                if self._get_batch:
                    self._flush_get_batch(loop)

        loop.create_task(_run())

    async def get(
        self,
        key: str,
        prototype: BufferPrototype | None = None,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        if prototype is None:
            prototype = default_buffer_prototype()
        if not _is_chunk_key(key) or (
            self._chunk_bytes_hint is not None and self._chunk_bytes_hint > self._INLINE_THRESHOLD
        ):
            res = await self.get_partial_values(prototype, [(key, byte_range)])
            return res[0]
        await self._ensure_open()
        if byte_range is not None and not isinstance(
            byte_range, (RangeByteRequest, OffsetByteRequest, SuffixByteRequest)
        ):
            raise ValueError(f"Unexpected byte_range, got {byte_range!r}")
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Buffer | None] = loop.create_future()
        if not hasattr(self, "_get_batch"):
            self._get_batch = []
            self._get_scheduled = False
            self._get_in_flight = False
        self._get_batch.append((key, byte_range, prototype, fut))
        if not self._get_in_flight and not self._get_scheduled:
            self._get_scheduled = True
            loop.call_soon(self._flush_get_batch, loop)
        return await fut

    async def get_partial_values(
        self,
        prototype: BufferPrototype,
        key_ranges: Iterable[tuple[str, ByteRequest | None]],
    ) -> list[Buffer | None]:
        await self._ensure_open()
        loop = asyncio.get_running_loop()
        reqs = list(key_ranges)
        for _, br in reqs:
            if br is not None and not isinstance(
                br, (RangeByteRequest, OffsetByteRequest, SuffixByteRequest)
            ):
                raise ValueError(f"Unexpected byte_range, got {br!r}")

        def _op() -> list[bytearray | None]:
            out: list[bytearray | None] = [None] * len(reqs)
            chunk_positions: list[int] = []
            chunk_args: list[tuple[str, ByteRequest | None]] = []

            for i, (key, br) in enumerate(reqs):
                fkey = self._full_key(key)
                if _is_chunk_key(key):
                    chunk_positions.append(i)
                    chunk_args.append((fkey, br))
                else:
                    raw = self._kv_get_sync(fkey)
                    if raw is not None and key.endswith("zarr.json"):
                        inferred = _infer_chunk_bytes_from_zarr_json(raw)
                        if inferred is not None:
                            self._chunk_bytes_hint = inferred
                    if raw is None or br is None:
                        out[i] = raw
                    elif isinstance(br, RangeByteRequest):
                        out[i] = raw[br.start : br.end]
                    elif isinstance(br, OffsetByteRequest):
                        out[i] = raw[br.offset :]
                    elif isinstance(br, SuffixByteRequest):
                        out[i] = raw[-br.suffix :]

            if chunk_args:
                chunk_vals = self._read_arrays_batch_sync(chunk_args)
                for pos, val in zip(chunk_positions, chunk_vals):
                    out[pos] = val
            return out

        raw_list = await loop.run_in_executor(_CTX.executor, _op)
        return [prototype.buffer.from_bytes(item) if item is not None else None for item in raw_list]

    async def set(self, key: str, value: Buffer) -> None:
        await self._ensure_open()
        self._check_writable()
        self._pending_writes.append((key, value))

        if self._flush_future is None:
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[None] = loop.create_future()
            self._flush_future = fut

            # Yield one tick so all ready Zarr chunk tasks enqueue into _pending_writes
            await asyncio.sleep(0)

            batch = self._pending_writes
            self._pending_writes = []
            self._flush_future = None
            try:
                await self.set_many(batch)
                if not fut.done():
                    fut.set_result(None)
            except Exception as exc:
                if not fut.done():
                    fut.set_exception(exc)
                    fut.exception()  # Mark retrieved if no other waiters exist
                raise
        else:
            await self._flush_future

    async def set_many(self, values: Iterable[tuple[str, Buffer]]) -> None:
        await self._ensure_open()
        self._check_writable()
        items = [(key, self._full_key(key), _buf_to_mv(buf)) for key, buf in values]
        loop = asyncio.get_running_loop()

        def _op() -> None:
            chunk_items: list[tuple[str, memoryview]] = []
            for key, fkey, mv in items:
                if _is_chunk_key(key):
                    chunk_items.append((fkey, mv))
                else:
                    self._kv_put_sync(fkey, mv)
            if chunk_items:
                self._write_arrays_batch_sync(chunk_items)

        await loop.run_in_executor(_CTX.executor, _op)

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
            return key in self._list_keys_sync()

        return await loop.run_in_executor(_CTX.executor, _op)

    async def delete(self, key: str) -> None:
        await self._ensure_open()
        self._check_writable()
        fkey = self._full_key(key)
        loop = asyncio.get_running_loop()

        def _op() -> None:
            if _is_chunk_key(key):
                oid = self._array_oid(fkey)
                aoh = ffi.daos_handle_t()
                cell_sz, chunk_sz = ffi.daos_size_t(), ffi.daos_size_t()
                rc = ffi.libdaos.daos_array_open(
                    _CTX.coh, oid, ffi.DAOS_TX_NONE, ffi.DAOS_OO_RW,
                    ctypes.byref(cell_sz), ctypes.byref(chunk_sz), ctypes.byref(aoh), None,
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
                    self._kv_oh, ffi.DAOS_TX_NONE, ctypes.byref(nr), kds, ctypes.byref(sgl), ctypes.byref(anchor), None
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
