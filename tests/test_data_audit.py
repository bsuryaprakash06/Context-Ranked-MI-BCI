"""Unit tests for dataset audit logic and saved Step B outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bci_study.data_audit import audit_single_run


def test_missing_run_reported_cleanly(tmp_path: Path) -> None:
    res = audit_single_run(999, 4, data_dir=tmp_path)
    assert res.exists is False
    assert res.readable is False
    assert res.read_error == "Missing EDF file"


def test_saved_step_b_audit_and_split_integrity() -> None:
    results_dir = PROJECT_ROOT / "results"
    splits_path = results_dir / "subject_splits.json"
    audit_path = results_dir / "dataset_audit.json"
    subj_csv = results_dir / "subject_audit.csv"
    if not splits_path.exists():
        return

    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    df = pd.read_csv(subj_csv)

    dev = set(splits["dev_subjects"])
    test = set(splits["test_subjects"])
    included = set(audit["included_subjects"])
    excluded = {e["subject_id"] for e in audit["exclusions"]}

    assert len(dev & test) == 0, "Dev and Test subject sets must be disjoint"
    assert dev | test == included, "Dev + Test must exactly partition included subjects"
    assert len(included & excluded) == 0
    assert len(included) + len(excluded) == 109
    assert len(df[df["included"]]) == len(included)
