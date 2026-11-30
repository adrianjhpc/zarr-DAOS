from __future__ import annotations

import os
import uuid
from typing import Any

import numpy as np
import pytest
import zarr
from zarr.abc.store import OffsetByteRequest, RangeByteRequest, SuffixByteRequest
from zarr.codecs import BloscCodec
from zarr.core.buffer import Buffer, cpu, default_buffer_prototype
from zarr.testing.store import StoreTests

from zarr_daos.adapter import store_from_daos_url
from zarr_daos.libdaos_store import DAOSArrayStore, _CTX

DAOS_POOL = os.environ.get("DAOS_TEST_POOL", "test_pool")
DAOS_CONT = os.environ.get("DAOS_TEST_CONT", "test_cont")


def _daos_available() -> bool:
    try:
        _CTX.ensure_open(DAOS_POOL, DAOS_CONT)
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _daos_available(),
    reason=f"DAOS pool '{DAOS_POOL}' / container '{DAOS_CONT}' not reachable",
)


class TestDAOSArrayStoreCompliance(StoreTests[DAOSArrayStore, cpu.Buffer]):
    store_cls = DAOSArrayStore
    buffer_cls = cpu.Buffer

    @pytest.fixture
    def store_kwargs(self) -> dict[str, Any]:
        return {
            "pool": DAOS_POOL,
            "cont": DAOS_CONT,
            "prefix": f"zarr_test_{uuid.uuid4().hex}",
        }

    @pytest.fixture
    def open_kwargs(self, store_kwargs: dict[str, Any]) -> dict[str, Any]:
        return store_kwargs

    async def get(self, store: DAOSArrayStore, key: str) -> Buffer:
        res = await store.get(key)
        assert res is not None
        return res

    async def set(self, store: DAOSArrayStore, key: str, value: Buffer) -> None:
        await store.set(key, value)


def test_sharding_and_url_adapter() -> None:
    prefix = f"zarr_shard_{uuid.uuid4().hex}"
    store = DAOSArrayStore(
        pool=DAOS_POOL,
        cont=DAOS_CONT,
        prefix=prefix,
    )
    data = np.arange(64 * 64, dtype="int32").reshape(64, 64)

    arr = zarr.create_array(
        store=store,
        shape=(64, 64),
        shards=(32, 32),
        chunks=(16, 16),
        dtype="int32",
        compressors=[BloscCodec(cname="lz4", clevel=1)],
    )
    arr[:] = data

    uri = f"daos://{store.pool}/{store.cont}/{store.prefix}"
    resolved_store, sub_path = store_from_daos_url(uri, read_only=True)
    assert sub_path == ""
    reopened = zarr.open_array(store=resolved_store, mode="r")
    np.testing.assert_array_equal(reopened[16:48, 16:48], data[16:48, 16:48])
    store.close()
    resolved_store.close()


def test_large_array_chunks_cold_reopen_and_overwrite() -> None:
    """Verify >256 KiB chunks route to daos_array, survive cold reopen, and support overwrite."""
    prefix = f"zarr_large_{uuid.uuid4().hex}"
    shape = (4, 256, 256)  # 1 MiB total; (2, 256, 256) = 512 KiB per chunk (> _INLINE_THRESHOLD)
    chunks = (2, 256, 256)

    rng = np.random.default_rng(101)
    data1 = rng.standard_normal(shape, dtype=np.float32)
    data2 = rng.standard_normal(shape, dtype=np.float32) + 10.0

    # 1. Write uncompressed 512 KiB chunks so payload size strictly exceeds 256 KiB
    w_store = DAOSArrayStore(pool=DAOS_POOL, cont=DAOS_CONT, prefix=prefix)
    arr = zarr.create_array(
        store=w_store,
        shape=shape,
        chunks=chunks,
        dtype="float32",
        compressors=[],
        overwrite=True,
    )
    arr[:] = data1
    w_store.close()

    # 2. Cold reopen on a fresh store instance (_chunk_bytes_hint starts as None)
    r_store = DAOSArrayStore(pool=DAOS_POOL, cont=DAOS_CONT, prefix=prefix, read_only=True)
    reopened = zarr.open_array(store=r_store, mode="r")
    out1 = reopened[:]
    assert np.any(out1 != 0), "Cold read returned all zeros (OID or size marker mismatch)"
    np.testing.assert_array_equal(out1, data1)
    r_store.close()

    # 3. Overwrite existing 512 KiB chunks in place (exercises DAOS_OO_RW overwrite path)
    ow_store = DAOSArrayStore(pool=DAOS_POOL, cont=DAOS_CONT, prefix=prefix)
    arr_ow = zarr.create_array(
        store=ow_store,
        shape=shape,
        chunks=chunks,
        dtype="float32",
        compressors=[],
        overwrite=True,
    )
    arr_ow[:] = data2
    ow_store.close()

    r_store2 = DAOSArrayStore(pool=DAOS_POOL, cont=DAOS_CONT, prefix=prefix, read_only=True)
    out2 = zarr.open_array(store=r_store2, mode="r")[:]
    np.testing.assert_array_equal(out2, data2)
    r_store2.close()


def test_consolidated_group_cold_open() -> None:
    """Verify cold group reads with consolidated metadata resolve large daos_array chunks."""
    prefix = f"zarr_cons_{uuid.uuid4().hex}"
    shape = (4, 256, 256)
    chunks = (2, 256, 256)  # 512 KiB chunks
    data = np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape) + 1.0

    w_store = DAOSArrayStore(pool=DAOS_POOL, cont=DAOS_CONT, prefix=prefix)
    root = zarr.open_group(store=w_store, mode="w")
    arr = root.create_array(
        name="cube",
        shape=shape,
        chunks=chunks,
        dtype="float32",
        compressors=[],
    )
    arr[:] = data
    zarr.consolidate_metadata(w_store)
    w_store.close()

    r_store = DAOSArrayStore(pool=DAOS_POOL, cont=DAOS_CONT, prefix=prefix, read_only=True)
    grp = zarr.open_group(store=r_store, mode="r")
    out = grp["cube"][:]
    assert np.any(out != 0)
    np.testing.assert_array_equal(out, data)
    r_store.close()


def test_large_sharded_partial_reads() -> None:
    """Verify byte-range slicing (daos_range_t) on multi-megabyte sharded daos_array objects."""
    prefix = f"zarr_bigshard_{uuid.uuid4().hex}"
    shape = (32, 256, 256)  # 8 MiB total
    shards = (16, 256, 256)  # Two 4 MiB outer shards (> _INLINE_THRESHOLD)
    chunks = (8, 64, 64)  # 128 KiB inner chunks

    data = np.random.default_rng(7).standard_normal(shape, dtype=np.float32)

    w_store = DAOSArrayStore(pool=DAOS_POOL, cont=DAOS_CONT, prefix=prefix)
    arr = zarr.create_array(
        store=w_store,
        shape=shape,
        shards=shards,
        chunks=chunks,
        dtype="float32",
        compressors=[],
    )
    arr[:] = data
    w_store.close()

    r_store = DAOSArrayStore(pool=DAOS_POOL, cont=DAOS_CONT, prefix=prefix, read_only=True)
    reopened = zarr.open_array(store=r_store, mode="r")
    # Sub-volume spanning both shards and partial inner chunks
    roi = reopened[8:24, 64:192, 64:192]
    assert np.any(roi != 0)
    np.testing.assert_array_equal(roi, data[8:24, 64:192, 64:192])
    r_store.close()


async def test_large_chunk_byte_ranges_and_delete() -> None:
    """Verify byte-range requests, exists(), and delete() on >256 KiB daos_array objects."""
    prefix = f"zarr_range_{uuid.uuid4().hex}"
    payload = os.urandom(512 * 1024)  # 512 KiB (> 256 KiB inline threshold)
    buf = cpu.Buffer.from_bytes(payload)
    proto = default_buffer_prototype()

    with await DAOSArrayStore.open(pool=DAOS_POOL, cont=DAOS_CONT, prefix=prefix) as store:
        await store.set("c/0/0", buf)
        assert await store.exists("c/0/0")

        full = await store.get("c/0/0", prototype=proto)
        assert full is not None and full.to_bytes() == payload

        rng = await store.get("c/0/0", prototype=proto, byte_range=RangeByteRequest(1024, 8192))
        assert rng is not None and rng.to_bytes() == payload[1024:8192]

        off = await store.get("c/0/0", prototype=proto, byte_range=OffsetByteRequest(500 * 1024))
        assert off is not None and off.to_bytes() == payload[500 * 1024 :]

        suf = await store.get("c/0/0", prototype=proto, byte_range=SuffixByteRequest(4096))
        assert suf is not None and suf.to_bytes() == payload[-4096:]

        await store.delete("c/0/0")
        assert not await store.exists("c/0/0")
        assert await store.get("c/0/0", prototype=proto) is None


def test_high_concurrency_batch_pagination() -> None:
    """Verify >64 concurrent chunks paginate cleanly across _get_batch[:64] and write coalescing."""
    prefix = f"zarr_batch_{uuid.uuid4().hex}"
    zarr.config.set({"async.concurrency": 32})

    # 128 chunks (exceeds the 64-request batch window in _flush_get_batch)
    shape = (128, 32, 32)
    chunks = (1, 32, 32)
    data = np.random.default_rng(55).standard_normal(shape, dtype=np.float32)

    w_store = DAOSArrayStore(pool=DAOS_POOL, cont=DAOS_CONT, prefix=prefix)
    arr = zarr.create_array(
        store=w_store,
        shape=shape,
        chunks=chunks,
        dtype="float32",
        compressors=[BloscCodec(cname="lz4", clevel=1)],
    )
    arr[:] = data
    w_store.close()

    r_store = DAOSArrayStore(pool=DAOS_POOL, cont=DAOS_CONT, prefix=prefix, read_only=True)
    out = zarr.open_array(store=r_store, mode="r")[:]
    np.testing.assert_array_equal(out, data)
    r_store.close()


def test_sync_api_large_chunk() -> None:
    """Verify get_sync, set_sync, and delete_sync on >256 KiB daos_array objects."""
    prefix = f"zarr_sync_{uuid.uuid4().hex}"
    payload = os.urandom(384 * 1024)  # 384 KiB
    buf = cpu.Buffer.from_bytes(payload)
    proto = default_buffer_prototype()

    store = DAOSArrayStore(pool=DAOS_POOL, cont=DAOS_CONT, prefix=prefix)
    try:
        store.set_sync("c/0/0", buf)
        got = store.get_sync("c/0/0", prototype=proto)
        assert got is not None and got.to_bytes() == payload

        sliced = store.get_sync("c/0/0", prototype=proto, byte_range=RangeByteRequest(100, 5000))
        assert sliced is not None and sliced.to_bytes() == payload[100:5000]

        store.delete_sync("c/0/0")
        assert store.get_sync("c/0/0", prototype=proto) is None
    finally:
        store.close()
