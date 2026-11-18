"""Run store: append-only JSONL files, one folder per run.

results/raw/<run_name>/
    run_manifest.json   configuration, model, prompt/data hashes, package versions
    attempts.jsonl      every API attempt (including retries and failures) with raw response
    outcomes.jsonl      one line per logical run (issue x strategy x trial): prompt, raw content,
                        validation status, parsed label, tokens, latency. NO reference labels.
    run.log             human-readable execution log

The logical-run key is (issue_id, strategy, trial). A rerun skips keys already in outcomes.jsonl,
so an interrupted experiment resumes without repeating requests. Keys whose last outcome was an
infrastructure failure are attempted again; when a key appears more than once, the evaluator uses
the last line and all earlier attempts stay on record.
"""
from __future__ import annotations

import json
import shutil
import threading
from datetime import datetime
from pathlib import Path

from .common import RAW_RESULTS_DIR


class RunStore:
    def __init__(self, run_name: str, fresh: bool = False):
        self.dir = RAW_RESULTS_DIR / run_name
        if fresh and self.dir.exists():
            archive = RAW_RESULTS_DIR / "_previous" / f"{run_name}_{datetime.now():%Y%m%d_%H%M%S}"
            archive.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(self.dir), str(archive))
        self.dir.mkdir(parents=True, exist_ok=True)
        self.attempts_path = self.dir / "attempts.jsonl"
        self.outcomes_path = self.dir / "outcomes.jsonl"
        self.log_path = self.dir / "run.log"
        self._lock = threading.Lock()

    @staticmethod
    def key(issue_id: str, strategy: str, trial: int) -> str:
        return f"{issue_id}|{strategy}|{trial}"

    def completed_keys(self, include_infra_failures: bool = True) -> set[str]:
        done = {}
        for rec in read_jsonl(self.outcomes_path):
            done[self.key(rec["issue_id"], rec["strategy"], rec["trial"])] = rec["final_status"]
        if include_infra_failures:
            return set(done)
        return {k for k, s in done.items() if s not in ("infrastructure_failure", "paused")}

    def append(self, path: Path, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False)
        with self._lock, open(path, "a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")

    def add_attempts(self, base: dict, attempts: list[dict]) -> None:
        for a in attempts:
            self.append(self.attempts_path, {**base, **a})

    def add_outcome(self, record: dict) -> None:
        self.append(self.outcomes_path, record)


def read_jsonl(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out
