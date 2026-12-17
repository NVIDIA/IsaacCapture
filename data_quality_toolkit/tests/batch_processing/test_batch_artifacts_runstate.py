# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
import threading

import pytest
from data_quality_toolkit.batch_processing.artifacts import MANIFEST_NAME, ArtifactStore
from data_quality_toolkit.batch_processing.registry import Payload, ProcessResult
from data_quality_toolkit.batch_processing.runstate import (
    EventLog,
    RunLockedError,
    read_events,
    run_dir,
    run_lock,
    write_json_atomic,
)


def stage_text(store, name="out.txt", text="hello"):
    staged = store.stage()
    (staged / name).write_text(text)
    return staged


def publish(store, staged, key="k1", payloads=None):
    payloads = payloads if payloads is not None else (Payload("out.txt", "text"),)
    return store.publish(
        staged,
        episode_id="ep/1",
        process="proc",
        key=key,
        result=ProcessResult(payloads, coverage={"c": 1}, metadata={"m": 2}),
        details={"revision": "r"},
    )


def test_publish_is_atomic_and_lookup_returns_the_product(tmp_path):
    store = ArtifactStore(tmp_path)
    assert store.lookup("ep/1", "proc", "k1") is None
    staged = stage_text(store)
    handle = publish(store, staged)
    assert not staged.exists()
    assert handle.directory == store.directory("ep/1", "proc", "k1")
    assert handle.payload("out.txt").read_text() == "hello"
    found = store.lookup("ep/1", "proc", "k1")
    assert found is not None and found.manifest["coverage"] == {"c": 1}
    assert found.manifest["revision"] == "r"
    digest = hashlib.sha256(b"hello").hexdigest()
    assert found.manifest["payloads"] == [{"path": "out.txt", "type": "text", "bytes": 5, "sha256": digest}]


def test_lookup_rejects_unusable_manifests_and_payloads(tmp_path):
    store = ArtifactStore(tmp_path)
    handle = publish(store, stage_text(store))
    manifest_path = handle.directory / MANIFEST_NAME
    good = json.loads(manifest_path.read_text())

    def write(manifest):
        manifest_path.write_text(json.dumps(manifest))

    write({**good, "key": "other"})
    assert store.lookup("ep/1", "proc", "k1") is None
    write([1, 2])
    assert store.lookup("ep/1", "proc", "k1") is None
    write({**good, "payloads": [{"path": "out.txt", "bytes": 1}]})  # short or wrong size
    assert store.lookup("ep/1", "proc", "k1") is None
    write({**good, "payloads": [{"bytes": 5}]})  # no path
    assert store.lookup("ep/1", "proc", "k1") is None
    write({**good, "payloads": [5]})  # not an object
    assert store.lookup("ep/1", "proc", "k1") is None
    write(good)
    assert store.lookup("ep/1", "proc", "k1") is not None
    (handle.directory / "out.txt").unlink()
    assert store.lookup("ep/1", "proc", "k1") is None
    manifest_path.write_text("{torn")
    assert store.lookup("ep/1", "proc", "k1") is None


def test_payload_escaping_or_missing_is_refused_and_nothing_is_published(tmp_path):
    store = ArtifactStore(tmp_path)
    (tmp_path / "outside.txt").write_text("x")
    staged = stage_text(store)
    with pytest.raises(ValueError, match="outside the output directory"):
        publish(store, staged, payloads=(Payload("../../outside.txt", "text"),))
    with pytest.raises(ValueError, match="was not written"):
        publish(store, staged, payloads=(Payload("absent.txt", "text"),))
    with pytest.raises(ValueError, match="was not written"):
        (staged / "adir").mkdir()
        publish(store, staged, payloads=(Payload("adir", "dir"),))
    assert store.lookup("ep/1", "proc", "k1") is None
    store.discard(staged)
    assert not staged.exists()


def test_concurrent_publish_of_one_key_resolves_to_one_result(tmp_path):
    store = ArtifactStore(tmp_path)
    barrier = threading.Barrier(4)
    handles, errors = [], []

    def worker(index):
        try:
            staged = stage_text(store, text=f"same-{index}"[:5].ljust(5, "x"))
            barrier.wait()
            handles.append(publish(store, staged))
        except Exception as exc:  # pragma: no cover - reported through the assertion below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert {h.directory for h in handles} == {store.directory("ep/1", "proc", "k1")}
    assert store.lookup("ep/1", "proc", "k1") is not None
    # Losers' staging directories are removed.
    assert list((tmp_path / "staging").iterdir()) == []


def test_interrupted_leftover_without_a_valid_manifest_is_replaced(tmp_path):
    store = ArtifactStore(tmp_path)
    leftover = store.directory("ep/1", "proc", "k1")
    leftover.mkdir(parents=True)
    (leftover / "stale.bin").write_text("half")
    handle = publish(store, stage_text(store))
    assert not (leftover / "stale.bin").exists()
    assert handle.payload("out.txt").read_text() == "hello"


def test_write_json_atomic_replaces_and_cleans_up_after_failure(tmp_path):
    target = tmp_path / "sub" / "file.json"
    write_json_atomic(target, {"a": 1})
    write_json_atomic(target, {"a": 2})
    assert json.loads(target.read_text()) == {"a": 2}
    with pytest.raises(TypeError):
        write_json_atomic(target, {"a": object()})
    assert json.loads(target.read_text()) == {"a": 2}
    assert [p.name for p in target.parent.iterdir()] == ["file.json"]


def test_event_log_drops_a_truncated_final_record_and_reads_back_in_order(tmp_path):
    path = tmp_path / "runs" / "r" / "events.jsonl"
    assert read_events(path) == []
    log = EventLog(path)
    log.append({"n": 1})
    log.append({"n": 2})
    log.close()
    with path.open("ab") as handle:
        handle.write(b'{"n": 3, "tor')
    log = EventLog(path)
    log.append({"n": 4})
    log.close()
    assert [r["n"] for r in read_events(path)] == [1, 2, 4]
    # A complete file is left alone when reopened.
    EventLog(path).close()
    assert len(read_events(path)) == 3


def test_read_events_skips_garbage_blank_lines_and_non_objects(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_bytes(b'{"n": 1}\n\nnot json\n[1, 2]\n\xff\xfe\n{"n": 2}\n')
    assert [r["n"] for r in read_events(path)] == [1, 2]


def test_run_lock_is_exclusive_and_released(tmp_path):
    directory = run_dir(tmp_path, "r1")
    with run_lock(directory):
        with pytest.raises(RunLockedError, match="r1 is already in progress"):
            with run_lock(directory):
                pass
    with run_lock(directory):
        pass


def test_a_manifest_without_payloads_or_a_declared_output_type_is_not_reusable(tmp_path):
    store = ArtifactStore(tmp_path)
    handle = publish(store, stage_text(store))
    manifest_path = handle.directory / MANIFEST_NAME
    good = json.loads(manifest_path.read_text())
    assert store.lookup("ep/1", "proc", "k1", ("text",)) is not None
    # A declared type the product never published makes it unusable, even though its files are intact.
    assert store.lookup("ep/1", "proc", "k1", ("text", "table")) is None
    without_list = {k: v for k, v in good.items() if k != "payloads"}
    manifest_path.write_text(json.dumps(without_list))
    assert store.lookup("ep/1", "proc", "k1", ("text",)) is None
    assert store.lookup("ep/1", "proc", "k1") is None
    manifest_path.write_text(json.dumps({**good, "payloads": {"path": "out.txt"}}))
    assert store.lookup("ep/1", "proc", "k1") is None


def test_publish_refuses_a_product_missing_a_declared_output_and_publishes_nothing(tmp_path):
    store = ArtifactStore(tmp_path)
    staged = stage_text(store)
    with pytest.raises(ValueError, match="declared outputs: table"):
        store.publish(
            staged,
            episode_id="ep/1",
            process="proc",
            key="k1",
            result=ProcessResult((Payload("out.txt", "text"),)),
            outputs=("text", "table"),
            details={},
        )
    assert not store.directory("ep/1", "proc", "k1").exists()
    assert store.lookup("ep/1", "proc", "k1") is None


def corrupt_same_size(path, mtime_shift_ns=0):
    data = path.read_bytes()
    stat = path.stat()
    path.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    # Writing moves the modification time; a shift makes the change independent of the clock's granularity.
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + mtime_shift_ns))


def test_a_same_size_corruption_is_caught_by_the_digest(tmp_path):
    store = ArtifactStore(tmp_path)
    handle = publish(store, stage_text(store))
    corrupt_same_size(handle.directory / "out.txt", mtime_shift_ns=10_000_000_000)
    assert (handle.directory / "out.txt").stat().st_size == 5
    assert ArtifactStore(tmp_path).lookup("ep/1", "proc", "k1") is None


def test_the_verified_digest_memo_does_not_mask_a_later_same_size_change(tmp_path):
    store = ArtifactStore(tmp_path)
    handle = publish(store, stage_text(store))
    payload = handle.directory / "out.txt"
    assert store.lookup("ep/1", "proc", "k1") is not None
    # Served from the memo: the unchanged file is not hashed again.
    assert store.lookup("ep/1", "proc", "k1") is not None
    corrupt_same_size(payload, mtime_shift_ns=10_000_000_000)
    assert store.lookup("ep/1", "proc", "k1") is None
    # Restoring the original bytes makes the same store accept the product again.
    payload.write_text("hello")
    assert store.lookup("ep/1", "proc", "k1") is not None
