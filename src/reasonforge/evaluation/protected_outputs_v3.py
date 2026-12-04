"""Opt-in writer for new output sets using the v2 recovery journal format."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path

from reasonforge.checkpoints.hashing import atomic_write_json, canonical_json_bytes, sha256_file

from . import protected_outputs_v2 as v2
from .protected_outputs import (
    ProtectedOutputIntegrityError,
    ProtectedOutputRecord,
    ProtectedOutputShard,
)

WRITER_PROTOCOL_ID = "RFPT-PROTECTED-WRITER-v3"


class SinglePassProtectedOutputWriter:
    """Bind a fresh output set to a run plan, then verify each appended shard in one pass."""

    def __init__(self, output_directory: Path | str) -> None:
        self.output_directory = Path(output_directory)
        self.journal = v2.JournaledProtectedOutputWriter(self.output_directory)

    @contextmanager
    def _exclusive(self):
        # SQLite releases a reservation on process exit on both POSIX and Windows.
        lock_path = self.output_directory.parent / f".{self.output_directory.name}.writer-v3.sqlite"
        with closing(sqlite3.connect(lock_path)) as lock:
            lock.execute("BEGIN IMMEDIATE")
            yield

    def _check_binding(self):
        path = self.output_directory / v2._ADOPTION
        if not path.is_file():
            raise ProtectedOutputIntegrityError("output set has not been adopted by writer v3")
        ownership = json.loads(path.read_text("utf-8"))
        if (
            not isinstance(ownership, dict)
            or ownership.get("writer_protocol_id") != WRITER_PROTOCOL_ID
            or ownership.get("run_plan_sha256")
            != sha256_file(self.output_directory / "RUN_PLAN.json")
        ):
            raise ProtectedOutputIntegrityError("v3 writer or run plan mismatch")

    @classmethod
    def adopt(cls, output_directory: Path | str, *, run_plan_sha256: str):
        writer = cls(output_directory)
        with writer._exclusive():
            directory = writer.output_directory
            plan_hash = sha256_file(directory / "RUN_PLAN.json")
            if plan_hash != run_plan_sha256:
                raise ProtectedOutputIntegrityError("v3 adoption run plan mismatch")
            ownership = directory / v2._ADOPTION
            if ownership.is_file():
                writer._check_binding()
                writer.journal.verify()
            else:
                manifest = writer.journal.base.verify().manifest
                if manifest.shards or manifest.status != "IN_PROGRESS":
                    raise ProtectedOutputIntegrityError("v3 adoption requires an unused output set")
                atomic_write_json(
                    ownership,
                    {
                        "schema_version": 1,
                        "writer_protocol_id": WRITER_PROTOCOL_ID,
                        "run_plan_sha256": plan_hash,
                    },
                )
        return writer

    @classmethod
    def open(cls, output_directory: Path | str):
        writer = cls(output_directory)
        writer.verify()
        return writer

    def verify(self, *, require_complete=False):
        with self._exclusive():
            self._check_binding()
            return self.journal.verify(require_complete=require_complete)

    def complete(self):
        with self._exclusive():
            self._check_binding()
            return self.journal.complete()

    def append(self, record: ProtectedOutputRecord) -> None:
        with self._exclusive():
            self._check_binding()
            self._append(record)

    def _append(self, record: ProtectedOutputRecord) -> None:
        verification = self.journal.verify()
        manifest = verification.manifest
        if manifest.status == "COMPLETE":
            raise ProtectedOutputIntegrityError("cannot append to a complete output set")
        record.validate()
        self.journal.base._assert_record_identity(record, manifest.identity)
        if record.example_id not in manifest.expected_example_ids:
            raise ProtectedOutputIntegrityError(f"unexpected example ID: {record.example_id}")
        if record.example_id in verification.record_sha256:
            raise ProtectedOutputIntegrityError(f"duplicate example ID: {record.example_id}")

        shards = list(manifest.shards)
        prior = shards.pop() if shards and shards[-1].status == "IN_PROGRESS" else None
        filename = f"shard_{len(shards):03d}.jsonl"
        path = self.output_directory / filename
        prior_size = prior.byte_size if prior else 0
        prior_hash = prior.sha256 if prior else hashlib.sha256(b"").hexdigest()
        line = canonical_json_bytes(record.to_dict())
        journal = self.output_directory / v2._APPEND_JOURNAL
        atomic_write_json(
            journal,
            {
                "schema_version": 1,
                "operation": "APPEND",
                "writer_protocol_id": v2.WRITER_PROTOCOL_ID,
                "prior_manifest_sha256": sha256_file(self.output_directory / v2._MANIFEST),
                "filename": filename,
                "prior_byte_size": prior_size,
                "prior_prefix_sha256": prior_hash,
                "record": record.to_dict(),
                "record_line_sha256": hashlib.sha256(line).hexdigest(),
            },
        )
        with path.open("ab") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())

        # The prior bytes were parsed by verify(). Matching their digest and the new
        # canonical line validates the same ordered records without parsing them again.
        whole = hashlib.sha256()
        remaining = prior_size
        with path.open("rb") as handle:
            while remaining:
                block = handle.read(min(remaining, 1 << 20))
                if not block:
                    raise ProtectedOutputIntegrityError("incomplete prior shard after append")
                remaining -= len(block)
                whole.update(block)
            if whole.hexdigest() != prior_hash or handle.read(len(line) + 1) != line:
                raise ProtectedOutputIntegrityError("appended shard differs from journal")
        whole.update(line)
        ids = [*(prior.example_ids if prior else []), record.example_id]
        shards.append(
            ProtectedOutputShard(
                filename=filename,
                status="COMPLETE" if len(ids) == manifest.shard_max_records else "IN_PROGRESS",
                sha256=whole.hexdigest(),
                byte_size=prior_size + len(line),
                record_count=len(ids),
                example_ids=ids,
            )
        )
        atomic_write_json(
            self.output_directory / v2._MANIFEST, replace(manifest, shards=shards).to_dict()
        )
        journal.unlink()
