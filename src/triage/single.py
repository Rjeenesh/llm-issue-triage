"""Single-issue mode (run.bat): classify one issue with every strategy and write a complete
behind-the-scenes trace.

Output folder: outputs/run_<timestamp>/ (kept), then copied over examples/ so the shipped sample
artefacts always come from the latest real run:

  input/                 the input file as received
  intermediate/          module_A_to_B.json ... module_E_to_F.json - data passed between components
  prompts/               sample_prompt.txt (strategy C, exactly what was sent) + one per strategy
  llm_responses/         sample_llm_response.txt (raw text + raw JSON) + one per strategy
  logs/sample_run.log    timestamped execution log
  output/                sample_output.json (final result) and sample_review.csv (maintainer review)
"""
from __future__ import annotations

import csv
import io
import json
import shutil
from datetime import datetime
from pathlib import Path

from .common import (EXAMPLES_DIR, ROOT, STRATEGIES, STRATEGY_NAMES, TriageError, close_file_logs,
                     data_config, get_logger, load_json, write_json, write_text)
from .data import IssueRecord, normalize_text, prepare_target, text_key
from .llm import make_client
from .pipeline import classify
from .prompts import PromptBuilder, render_messages
from .retrieval import ExampleRetriever
from .data import load_fixed_examples

PRIMARY = "retrieved_balanced"

COMPONENTS = """Components in the trace (letters used in the file names)
A  Input validator     - reads the input file, normalises text, checks required fields
B  Example retriever   - TF-IDF search over the training pool (strategies C and D)
C  Prompt builder      - builds the chat messages for each strategy
D  DeepSeek API adapter- sends the request, measures time, retries transport errors
E  Response validator  - JSON parse + schema check, assigns a status and label
F  Output exporter     - writes the final recommendation and the review CSV

module_A_to_B.json  validated issue record (no label) passed to retriever / prompt builder
module_B_to_C.json  examples selected for every strategy, with similarity scores
module_C_to_D.json  request sent to the API for every strategy (model, parameters, messages)
module_D_to_E.json  what the API returned (raw content, finish reason, usage, latency, attempts)
module_E_to_F.json  validation result per strategy (status, label, detail)
"""


def read_input(path: Path) -> IssueRecord:
    try:
        obj = load_json(path)
    except (OSError, json.JSONDecodeError) as e:
        raise TriageError(f"Cannot read input file {path}: {e}") from e
    for k in ("title", "body"):
        if k not in obj or not isinstance(obj[k], str):
            raise TriageError(f"Input file {path} needs a string field '{k}' (body may be empty)")
    title, body = normalize_text(obj["title"]), normalize_text(obj["body"])
    if not title and not body:
        raise TriageError("Input issue has an empty title and body")
    return IssueRecord(issue_id=obj.get("issue_id", "input-0001"), repo=obj.get("repo", "unknown"),
                       title=title, body=body, text_key=text_key(title, body), split="input")


def run_single(input_path: str, provider: str = "deepseek", strategies: list[str] | None = None,
               refresh_examples: bool = True) -> int:
    input_path = Path(input_path)
    if not input_path.is_absolute():
        input_path = ROOT / input_path
    out = ROOT / "outputs" / f"run_{datetime.now():%Y%m%d_%H%M%S}"
    log_file = out / "logs" / "sample_run.log"
    log = get_logger(log_file=log_file)
    try:
        log.info(f"=== Single-issue run: {input_path.relative_to(ROOT)} ===")
        issue = read_input(input_path)
        (out / "input").mkdir(parents=True, exist_ok=True)
        shutil.copy(input_path, out / "input" / input_path.name)
        limits = data_config()["limits"]
        t, b, flags = prepare_target(issue.title, issue.body, limits)
        log.info(f"Input validator: issue '{issue.issue_id}' repo={issue.repo} title={len(issue.title)} chars, "
                 f"body={len(issue.body)} chars, flags={flags or 'none'}")
        write_json(out / "intermediate" / "module_A_to_B.json", {
            "from": "A Input validator", "to": "B Example retriever / C Prompt builder",
            "issue_record": issue.to_dict(),
            "prepared_target": {"title": t, "body": b, "flags": flags},
            "note": "No reference label exists in this record; the model never receives one."})

        retriever = ExampleRetriever.from_prepared()
        log.info(f"Example retriever: index over {len(retriever.pool)} training issues")
        builder = PromptBuilder(retriever, load_fixed_examples())
        client = make_client(provider)
        strategies = strategies or STRATEGIES
        if issue.repo not in builder.fixed and "fixed_3shot" in strategies:
            log.info(f"Repository '{issue.repo}' has no fixed examples: skipping fixed_3shot")
            strategies = [s for s in strategies if s != "fixed_3shot"]

        results = {}
        for s in strategies:
            log.info(f"--- Strategy {STRATEGY_NAMES[s]} ---")
            results[s] = classify(issue, s, builder, client, log, {"mode": "single"})

        write_json(out / "intermediate" / "module_B_to_C.json", {
            "from": "B Example retriever", "to": "C Prompt builder",
            "examples_by_strategy": {s: r.request.examples for s, r in results.items()}})
        write_json(out / "intermediate" / "module_C_to_D.json", {
            "from": "C Prompt builder", "to": "D DeepSeek API adapter",
            "requests": {s: {"model": client.model, "params": client.request_params(),
                             "prompt_hash": r.request.prompt_hash, "messages": r.request.messages}
                         for s, r in results.items()}})
        write_json(out / "intermediate" / "module_D_to_E.json", {
            "from": "D DeepSeek API adapter", "to": "E Response validator",
            "responses": {s: {"final_status": r.call.final_status, "raw_content": r.call.content,
                              "finish_reason": r.call.finish_reason, "model_returned": r.call.model_returned,
                              "usage": r.call.usage, "latency_s": r.call.latency_s,
                              "attempts": [{k: v for k, v in a.items() if k != "raw_response"}
                                           for a in r.call.attempts]}
                          for s, r in results.items()}})
        write_json(out / "intermediate" / "module_E_to_F.json", {
            "from": "E Response validator", "to": "F Output exporter",
            "validations": {s: (r.validation.to_dict() if r.validation else
                                {"status": r.outcome["final_status"], "label": None,
                                 "detail": r.outcome["validation_detail"]}) for s, r in results.items()}})
        write_text(out / "intermediate" / "README.txt", COMPONENTS)

        for s, r in results.items():
            header = (f"# Strategy: {STRATEGY_NAMES[s]}\n# Model: {client.model}  Params: "
                      f"{json.dumps(client.request_params())}\n# Input: {input_path.name}\n"
                      f"# Below: each chat message exactly as sent, then the identical JSON payload.\n\n")
            text = header + render_messages(r.request.messages) + "\n===== EXACT JSON PAYLOAD =====\n" + \
                json.dumps({"model": client.model, **client.request_params(),
                            "messages": r.request.messages}, ensure_ascii=False, indent=2) + "\n"
            write_text(out / "prompts" / f"sample_prompt_{s}.txt", text)
            resp = (f"# Strategy: {STRATEGY_NAMES[s]}\n# Raw message content returned by the model "
                    f"(before any processing):\n{r.call.content}\n\n# Processed by the response validator:\n"
                    f"#   status = {r.outcome['final_status']}\n#   label  = {r.outcome['predicted_label']}\n"
                    f"#   detail = {r.outcome['validation_detail']}\n\n# Complete raw API response (JSON):\n"
                    + json.dumps(r.call.raw_response, ensure_ascii=False, indent=2) + "\n")
            write_text(out / "llm_responses" / f"sample_llm_response_{s}.txt", resp)
        main = PRIMARY if PRIMARY in results else next(iter(results))
        shutil.copy(out / "prompts" / f"sample_prompt_{main}.txt", out / "prompts" / "sample_prompt.txt")
        shutil.copy(out / "llm_responses" / f"sample_llm_response_{main}.txt",
                    out / "llm_responses" / "sample_llm_response.txt")

        preds = {s: r.outcome["predicted_label"] for s, r in results.items()}
        final = {
            "input_file": f"examples/input/{input_path.name}", "issue_id": issue.issue_id, "repo": issue.repo,
            "title": issue.title, "model": client.model, "provider": client.provider,
            "recommended_label": preds.get(main), "recommended_by": STRATEGY_NAMES[main],
            "strategies": {s: {"status": r.outcome["final_status"], "label": r.outcome["predicted_label"],
                               "examples": [e["issue_id"] for e in r.request.examples],
                               "prompt_tokens": r.outcome["prompt_tokens"],
                               "completion_tokens": r.outcome["completion_tokens"],
                               "latency_s": r.outcome["latency_s"]} for s, r in results.items()},
            "all_strategies_agree": len({p for p in preds.values() if p}) == 1 and all(preds.values()),
            "note": "Recommendation for human review; a maintainer makes the final triage decision.",
        }
        write_json(out / "output" / "sample_output.json", final)
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["issue_id", "repo", "title", "recommended_label"] + [f"label_{s}" for s in results]
                   + ["human_label", "human_note"])
        w.writerow([issue.issue_id, issue.repo, issue.title, preds.get(main)] + [preds[s] for s in results] + ["", ""])
        write_text(out / "output" / "sample_review.csv", buf.getvalue())
        log.info(f"Final recommendation: {preds.get(main)} ({STRATEGY_NAMES[main]}); per strategy: {preds}")
        log.info(f"Trace written to {out.relative_to(ROOT)}")
        ok = all(r.outcome["final_status"] == "valid" for r in results.values())
    finally:
        close_file_logs(log)

    if refresh_examples:
        for sub in ("intermediate", "prompts", "llm_responses", "logs", "output"):
            dest = EXAMPLES_DIR / sub
            dest.mkdir(parents=True, exist_ok=True)
            for f in (out / sub).iterdir():
                shutil.copy(f, dest / f.name)
        print(f"[{datetime.now():%H:%M:%S}] Sample artefacts refreshed in examples\\ (copy of {out.relative_to(ROOT)})")
    return 0 if ok else 4
