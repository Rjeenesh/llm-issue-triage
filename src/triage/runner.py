"""Experiment runner: schedules issue x strategy x trial, calls the pipeline, records everything.

* trial t uses its own seed to shuffle issue order and to randomise which strategy runs first
  for each issue (so prompt caching and API drift do not systematically favour one strategy)
* resumable: logical runs already in outcomes.jsonl are skipped
* account/quota/configuration errors pause the run with a clear message (exit code 3)
"""
from __future__ import annotations

import importlib.metadata as md
import platform
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import numpy as np

from .common import (EXPERIMENTS_DIR, STRATEGIES, TriageError, close_file_logs, get_logger,
                     load_json, sha256_file, write_json, PROMPTS_DIR)
from .data import load_fixed_examples, load_subjects
from .llm import FatalLLMError, make_client
from .pipeline import classify
from .prompts import PromptBuilder
from .retrieval import ExampleRetriever
from .store import RunStore

PACKAGES = ["openai", "pandas", "numpy", "scipy", "scikit-learn", "matplotlib", "jsonschema", "python-dotenv"]


def schedule(issue_ids: list[str], strategies: list[str], trial_seeds: list[int]) -> list[tuple]:
    """Deterministic list of (trial, seed, issue_id, strategy, position)."""
    jobs = []
    for t, seed in enumerate(trial_seeds, start=1):
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(issue_ids))
        for pos, i in enumerate(order):
            for s in rng.permutation(len(strategies)):
                jobs.append((t, seed, issue_ids[i], strategies[s], pos))
    return jobs


def package_versions() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for p in PACKAGES:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


MAX_CONSECUTIVE_INFRA_FAILURES = 5


def run_experiment(config_path: str, provider: str = "deepseek", limit: int | None = None) -> int:
    cfg = load_json(config_path)
    strategies = cfg["strategies"]
    unknown = set(strategies) - set(STRATEGIES)
    if unknown:
        raise TriageError(f"unknown strategies in {config_path}: {sorted(unknown)}")
    run_name = cfg["run_name"] + ("_MOCK" if provider == "mock" else "")
    store = RunStore(run_name, fresh=cfg.get("fresh", False))
    log = get_logger(log_file=store.log_path)
    try:
        log.info(f"=== Experiment '{run_name}' started ({config_path}) ===")
        subjects = load_subjects(cfg["subject_set"])
        if limit:
            subjects = subjects[:limit]
        by_id = {s.issue_id: s for s in subjects}
        log.info(f"Loaded {len(subjects)} subjects from experiments/{cfg['subject_set']}_ids.csv")
        retriever = ExampleRetriever.from_prepared()
        log.info(f"Retrieval index built over {len(retriever.pool)} training issues "
                 f"({retriever.matrix.shape[1]} TF-IDF features)")
        builder = PromptBuilder(retriever, load_fixed_examples())
        client = make_client(provider)
        log.info(f"Model: {client.model} via {client.provider}; params {client.request_params()}")

        jobs = schedule(list(by_id), strategies, cfg["trial_seeds"])
        # logical runs whose last outcome was an infrastructure failure are attempted again on resume;
        # every earlier attempt stays in attempts.jsonl and outcomes.jsonl (the evaluator uses the last)
        done = store.completed_keys(include_infra_failures=False)
        todo = [j for j in jobs if store.key(j[2], j[3], j[0]) not in done]
        log.info(f"Scheduled {len(jobs)} logical runs; {len(jobs) - len(todo)} already recorded; "
                 f"{len(todo)} to run")

        manifest_path = store.dir / "run_manifest.json"
        manifest = load_json(manifest_path) if manifest_path.exists() else {"sessions": []}
        manifest.update({
            "run_name": run_name, "config": cfg, "provider": client.provider, "model_requested": client.model,
            "params": client.request_params(),
            "system_prompt_sha256": sha256_file(PROMPTS_DIR / "system_prompt.txt"),
            "fixed_examples_sha256": sha256_file(EXPERIMENTS_DIR / "fixed_examples.json"),
            "subjects_file_sha256": sha256_file(EXPERIMENTS_DIR / f"{cfg['subject_set']}_ids.csv"),
            "scheduled_logical_runs": len(jobs), "environment": package_versions()})
        manifest["sessions"].append({"started_utc": datetime.now(timezone.utc).isoformat(), "to_run": len(todo)})
        write_json(manifest_path, manifest)

        def work(job):
            trial, seed, issue_id, strategy, pos = job
            ctx = {"run_name": run_name, "trial": trial, "trial_seed": seed, "order_position": pos}
            res = classify(by_id[issue_id], strategy, builder, client, log, ctx)
            base = {"run_name": run_name, "issue_id": issue_id, "strategy": strategy, "trial": trial}
            store.add_attempts(base, res.call.attempts)
            res.outcome["recorded_utc"] = datetime.now(timezone.utc).isoformat()
            store.add_outcome(res.outcome)
            return res.outcome["final_status"]

        counts: dict[str, int] = {}
        streak = 0
        t0 = time.perf_counter()
        workers = max(int(cfg.get("workers", 1)), 1)
        try:
            if workers == 1:
                for n, job in enumerate(todo, 1):
                    st = work(job)
                    counts[st] = counts.get(st, 0) + 1
                    streak = streak + 1 if st == "infrastructure_failure" else 0
                    if streak >= MAX_CONSECUTIVE_INFRA_FAILURES:
                        log.info(f"PAUSED: {streak} consecutive infrastructure failures (network or DeepSeek "
                                 f"service problem). Check the connection and run the same command again; "
                                 f"these runs will be retried and nothing else is repeated.")
                        return 3
                    if n % 25 == 0 or n == len(todo):
                        log.info(f"Progress {n}/{len(todo)} - {counts} - {time.perf_counter() - t0:.0f}s elapsed")
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = [pool.submit(work, j) for j in todo]
                    for n, f in enumerate(as_completed(futures), 1):
                        st = f.result()
                        counts[st] = counts.get(st, 0) + 1
                        if n % 25 == 0 or n == len(todo):
                            log.info(f"Progress {n}/{len(todo)} - {counts}")
        except FatalLLMError as e:
            store.add_attempts({"run_name": run_name, "issue_id": None, "strategy": None, "trial": None},
                               e.attempts)
            log.info(f"PAUSED: {e}. Fix the account/configuration problem (key, balance, model name) "
                     f"and run the same command again - completed runs are kept and skipped.")
            return 3
        log.info(f"=== Experiment '{run_name}' finished: {counts} in {time.perf_counter() - t0:.0f}s. "
                 f"Raw results in {store.dir} ===")
        return 0
    finally:
        close_file_logs(log)
