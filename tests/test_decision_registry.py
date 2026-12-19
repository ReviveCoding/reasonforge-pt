from pathlib import Path

import pytest
import yaml

from reasonforge.governance.final_decision import (
    DecisionEvidenceError,
    build_final_decision,
    require_prerequisite_registry,
)


def test_public_checkout_does_not_open_protected_evidence(tmp_path: Path) -> None:
    with pytest.raises(DecisionEvidenceError, match="validate_public_release"):
        build_final_decision(tmp_path)
    assert not (tmp_path / "evidence").exists()


def test_duplicate_or_incomplete_rows_cannot_pass(tmp_path: Path) -> None:
    path = tmp_path / "configs/EXPERIMENT_REGISTRY.yaml"
    path.parent.mkdir()
    rows = [
        {"experiment_id": f"E{i:02d}", "status": "COMPLETE"} for i in (4, 7, 24, 25, 26, 27, 28)
    ]
    path.write_text(yaml.safe_dump({"experiments": rows}), encoding="utf-8")
    require_prerequisite_registry(tmp_path)
    path.write_text(yaml.safe_dump({"experiments": [*rows, rows[0]]}), encoding="utf-8")
    with pytest.raises(DecisionEvidenceError, match="duplicate"):
        require_prerequisite_registry(tmp_path)
    rows[-1]["status"] = "PENDING"
    path.write_text(yaml.safe_dump({"experiments": rows}), encoding="utf-8")
    with pytest.raises(DecisionEvidenceError, match="E28"):
        require_prerequisite_registry(tmp_path)
