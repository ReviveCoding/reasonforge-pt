from pathlib import Path
from unittest.mock import patch

import pytest

from reasonforge.checkpoints.hashing import sha256_file
from reasonforge.evaluation import protected_outputs_v3 as v3
from reasonforge.evaluation.protected_outputs import (
    ProtectedOutputIdentity,
    ProtectedOutputIntegrityError,
    ProtectedOutputRecord,
    ProtectedOutputWriter,
)


def test_single_pass_writer_rollover_and_recovery(tmp_path):
    h = "a" * 64
    identity = ProtectedOutputIdentity("example", "p", "m", h, "t", "c", h, h)
    base = ProtectedOutputWriter.create(tmp_path, identity, ["a", "b", "c"], shard_max_records=2)
    directory = base.output_directory
    (directory / "RUN_PLAN.json").write_text("{}")
    writer = v3.SinglePassProtectedOutputWriter.adopt(
        directory, run_plan_sha256=sha256_file(directory / "RUN_PLAN.json")
    )

    def record(key):
        return ProtectedOutputRecord(
            "example", "p", "m", h, "c", h, key, "bench", "rev", "tpl", "text", "eos"
        )

    a, b, c = map(record, "abc")
    writer.append(a)
    with pytest.raises(ProtectedOutputIntegrityError, match="duplicate"):
        writer.append(a)
    original = v3.atomic_write_json

    def interrupt(path, payload):
        if Path(path).name == "manifest.json":
            raise OSError("interrupted")
        original(path, payload)

    with (
        patch.object(v3, "atomic_write_json", interrupt),
        pytest.raises(OSError, match="interrupted"),
    ):
        writer.append(b)
    reopened = v3.SinglePassProtectedOutputWriter.open(directory)
    reopened.append(c)
    result = reopened.complete()
    assert [r.example_id for r in result.records] == ["a", "b", "c"]
    for shard in result.manifest.shards:
        assert shard.sha256 == sha256_file(directory / shard.filename)
        assert shard.byte_size == (directory / shard.filename).stat().st_size
    with pytest.raises(ProtectedOutputIntegrityError):
        v3.v2.JournaledProtectedOutputWriter.open(directory)
