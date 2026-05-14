from __future__ import annotations

from pathlib import Path

import pytest

import backend.app.ai.data.dataset_validator as dv


def test_run_all_writes_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dv, "datasets_dir", lambda: tmp_path)
    (tmp_path / "raw" / "acne" / "images").mkdir(parents=True)
    (tmp_path / "raw" / "acne" / "labels").mkdir(parents=True)
    (tmp_path / "raw" / "skin_segmentation" / "images").mkdir(parents=True)
    (tmp_path / "raw" / "skin_segmentation" / "masks").mkdir(parents=True)
    out = tmp_path / "rep.json"
    dv.run_all(out)
    assert out.is_file()
    assert "acne" in out.read_text()


def test_validate_acne_empty_ok(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dv, "datasets_dir", lambda: tmp_path)
    (tmp_path / "raw" / "acne" / "images").mkdir(parents=True)
    (tmp_path / "raw" / "acne" / "labels").mkdir(parents=True)
    r = dv.validate_acne()
    assert r.task == "acne"
