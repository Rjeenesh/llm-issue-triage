"""End-to-end with the offline mock client on the prepared dataset (skipped if setup has not run)."""
import json

import pytest

from triage import runner, store
from triage.data import is_prepared

pytestmark = pytest.mark.skipif(not is_prepared(), reason="dataset not prepared - run setup.bat")


def test_dataset_selections_match_design():
    from triage.common import EXPERIMENTS_DIR, PROCESSED_DIR
    import pandas as pd
    audit = json.loads((PROCESSED_DIR / "audit.json").read_text(encoding="utf-8"))
    assert audit["train"]["rows"] == 1500 and audit["test"]["rows"] == 1500
    assert audit["selections"]["example_pool_rows"] == 1496
    fixed = json.loads((EXPERIMENTS_DIR / "fixed_examples.json").read_text(encoding="utf-8"))
    assert len(fixed) == 15 and all(e["issue_id"].startswith("train-") for e in fixed)
    ev = pd.read_csv(EXPERIMENTS_DIR / "eval_subset_ids.csv")
    assert len(ev) == 300 and ev["issue_id"].str.startswith("test-").all()
    pilot = pd.read_csv(EXPERIMENTS_DIR / "pilot_ids.csv")
    assert not set(pilot["issue_id"]) & {e["issue_id"] for e in fixed}


def test_mock_experiment_runs_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RAW_RESULTS_DIR", tmp_path)
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"run_name": "itest", "subject_set": "demo",
                               "strategies": ["zero_shot", "retrieved_balanced"], "trial_seeds": [101],
                               "workers": 1, "fresh": True}), encoding="utf-8")
    assert runner.run_experiment(str(cfg), provider="mock", limit=2) == 0
    out = store.read_jsonl(tmp_path / "itest_MOCK" / "outcomes.jsonl")
    assert len(out) == 4 and all(o["final_status"] == "valid" for o in out)
    assert all("reference" not in o and "label" not in o for o in out)
    cfg.write_text(cfg.read_text(encoding="utf-8").replace('"fresh": true', '"fresh": false'), encoding="utf-8")
    assert runner.run_experiment(str(cfg), provider="mock", limit=2) == 0
    assert len(store.read_jsonl(tmp_path / "itest_MOCK" / "outcomes.jsonl")) == 4   # nothing repeated


def test_schedule_is_deterministic_and_complete():
    a = runner.schedule(["i1", "i2", "i3"], ["zero_shot", "fixed_3shot"], [101, 102])
    assert a == runner.schedule(["i1", "i2", "i3"], ["zero_shot", "fixed_3shot"], [101, 102])
    assert len(a) == 12 and len({(t, i, s) for t, _, i, s, _ in a}) == 12
