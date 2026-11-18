"""Command-line interface. Normally called by the .bat scripts, e.g.

    python -m triage prepare
    python -m triage check
    python -m triage classify --input examples\\input\\sample_issue.json
    python -m triage experiment --config config\\experiment_demo.json
    python -m triage baselines
    python -m triage analyze --all
    python -m triage estimate --config config\\experiment_full.json

``--provider mock`` replaces the LLM with a keyword stub for offline dry runs and tests.
"""
from __future__ import annotations

import argparse
import sys

from .common import ROOT, TriageError, get_logger


def cmd_prepare(a):
    from .data import prepare
    prepare(download=not a.no_download)
    return 0


def cmd_check(a):
    import importlib
    import platform
    log = get_logger()
    problems = []
    if sys.version_info < (3, 12):
        problems.append(f"Python {platform.python_version()} found; 3.12 or newer is required")
    for mod in ["openai", "pandas", "numpy", "scipy", "sklearn", "matplotlib", "jsonschema", "dotenv"]:
        try:
            importlib.import_module(mod)
        except ImportError:
            problems.append(f"Python package '{mod}' is missing - run setup.bat")
    from .data import is_prepared
    if not is_prepared():
        problems.append("Dataset not prepared - run setup.bat (it downloads and prepares the data)")
    if not (ROOT / ".env").exists():
        problems.append(".env file missing - run setup.bat, then put your key in .env")
    elif a.need_key:
        from .common import api_key
        try:
            api_key()
        except TriageError as e:
            problems.append(str(e))
    for p in problems:
        log.info(f"CHECK FAILED: {p}")
    if not problems:
        log.info(f"Environment OK: Python {platform.python_version()}, packages installed, data prepared"
                 + (", API key present" if a.need_key else ""))
    return 1 if problems else 0


def cmd_classify(a):
    from .single import run_single
    strategies = a.strategies.split(",") if a.strategies else None
    return run_single(a.input, provider=a.provider, strategies=strategies, refresh_examples=not a.no_refresh)


def cmd_experiment(a):
    from .runner import run_experiment
    return run_experiment(a.config, provider=a.provider, limit=a.limit)


def cmd_baselines(a):
    from .analysis import baseline_full_test
    from .baselines import run_baselines
    run_baselines()
    baseline_full_test()
    return 0


def cmd_analyze(a):
    from .analysis import analyze, analyze_all
    log = get_logger()
    runs = a.run or []
    if a.all or not runs:
        done = analyze_all()
        if not done:
            log.info("No experiment runs found in results/raw/ - nothing to analyse yet")
        return 0
    for r in runs:
        analyze(r)
    return 0


def cmd_estimate(a):
    """Offline estimate of tokens and cost: builds every prompt, calls no API."""
    import json
    from .common import load_json, model_config
    from .data import load_fixed_examples, load_subjects
    from .prompts import PromptBuilder
    from .retrieval import ExampleRetriever
    log = get_logger()
    cfg = load_json(a.config)
    subjects = load_subjects(cfg["subject_set"])
    builder = PromptBuilder(ExampleRetriever.from_prepared(), load_fixed_examples())
    price = model_config()["pricing_usd_per_million_tokens"]
    total_tok, total_req = 0, 0
    for s in cfg["strategies"]:
        chars = [sum(len(m["content"]) for m in builder.build(i, s).messages) for i in subjects]
        tok = sum(chars) / 3.5 * len(cfg["trial_seeds"])        # rough: ~3.5 characters per token
        total_tok += tok
        total_req += len(subjects) * len(cfg["trial_seeds"])
        log.info(f"{s:20s} mean prompt ~{sum(chars) / len(chars) / 3.5:,.0f} tokens per request")
    cost = total_tok * price["input_cache_miss"] / 1e6 + total_req * 8 * price["output"] / 1e6
    log.info(f"{cfg['run_name']}: {total_req:,} requests, ~{total_tok / 1e6:.2f}M prompt tokens, "
             f"worst-case cost ~${cost:.2f} (no cache hits, prices from config/model_config.json)")
    print(json.dumps({"requests": total_req, "prompt_tokens_est": round(total_tok), "cost_usd_upper_est": round(cost, 2)}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m triage", description="LLM-assisted GitHub issue classification")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="download, verify and prepare the dataset and selections")
    p.add_argument("--no-download", action="store_true")
    p.set_defaults(func=cmd_prepare)
    p = sub.add_parser("check", help="verify the environment")
    p.add_argument("--need-key", action="store_true")
    p.set_defaults(func=cmd_check)
    p = sub.add_parser("classify", help="classify one issue (JSON with title, body, repo) and write a trace")
    p.add_argument("--input", required=True)
    p.add_argument("--strategies", help="comma-separated subset; default all four")
    p.add_argument("--provider", default="deepseek", choices=["deepseek", "mock"])
    p.add_argument("--no-refresh", action="store_true", help="do not copy the trace into examples/")
    p.set_defaults(func=cmd_classify)
    p = sub.add_parser("experiment", help="run an experiment configuration")
    p.add_argument("--config", required=True)
    p.add_argument("--provider", default="deepseek", choices=["deepseek", "mock"])
    p.add_argument("--limit", type=int, help="only the first N subjects (debugging)")
    p.set_defaults(func=cmd_experiment)
    p = sub.add_parser("baselines", help="train and evaluate the non-LLM baselines")
    p.set_defaults(func=cmd_baselines)
    p = sub.add_parser("analyze", help="compute metrics, statistics, tables and figures")
    p.add_argument("--run", action="append")
    p.add_argument("--all", action="store_true")
    p.set_defaults(func=cmd_analyze)
    p = sub.add_parser("estimate", help="offline token/cost estimate for a configuration")
    p.add_argument("--config", required=True)
    p.set_defaults(func=cmd_estimate)
    a = ap.parse_args(argv)
    try:
        return a.func(a)
    except TriageError as e:
        get_logger().info(f"ERROR: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
