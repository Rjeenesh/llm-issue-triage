"""Classification pipeline for one issue and one strategy, shared by single-issue mode
(run.bat) and the experiment runner. Returns every intermediate artefact so it can be traced.

  IssueRecord -> PromptBuilder (+ ExampleRetriever) -> LLM adapter -> ResponseValidator -> outcome
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from .common import model_config
from .data import IssueRecord
from .llm import LLMCall
from .prompts import PromptBuilder, PromptRequest
from .validate import Validation, validate_response


@dataclass
class StepResult:
    request: PromptRequest | None
    call: LLMCall | None
    validation: Validation | None
    outcome: dict


def estimate_cost(usage: dict, pricing: dict | None) -> float | None:
    if not usage or not pricing:
        return None
    hit = usage.get("prompt_cache_hit_tokens")
    miss = usage.get("prompt_cache_miss_tokens")
    prompt = usage.get("prompt_tokens")
    out = usage.get("completion_tokens")
    if prompt is None or out is None:
        return None
    if hit is None or miss is None:          # provider did not split cached tokens
        hit, miss = 0, prompt
    return round((hit * pricing["input_cache_hit"] + miss * pricing["input_cache_miss"]
                  + out * pricing["output"]) / 1e6, 8)


def classify(issue: IssueRecord, strategy: str, builder: PromptBuilder, client,
             log: logging.Logger, context: dict | None = None) -> StepResult:
    """Run one logical classification. ``context`` carries run/trial identifiers."""
    ctx = dict(context or {})
    pricing = None
    if getattr(client, "provider", "") == "deepseek":
        pricing = {k: v for k, v in model_config()["pricing_usd_per_million_tokens"].items()
                   if not k.startswith("_")}
    tag = f"{issue.issue_id} [{strategy}{', trial ' + str(ctx['trial']) if 'trial' in ctx else ''}]"

    request = builder.build(issue, strategy)
    if request.examples:
        ex = ", ".join(f"{e['issue_id']}({e['label']}"
                       + (f", sim={e['similarity']:.3f}" if e.get("similarity") is not None else "")
                       + ")" for e in request.examples)
        log.info(f"{tag} examples: {ex}")
    if request.target_flags:
        log.info(f"{tag} input flags: {', '.join(request.target_flags)}")
    log.info(f"{tag} sending request to {client.model} ({len(request.messages)} messages)")

    call: LLMCall = client.complete(request.messages)
    for a in call.attempts:
        if a["status"] != "ok":
            log.info(f"{tag} attempt {a['attempt']} failed: {a['status']} (HTTP {a.get('http_status')})"
                     + (f", waiting {a['wait_before_next_s']}s" if a.get("wait_before_next_s") else ""))

    validation = None
    if call.final_status == "ok":
        u = call.usage or {}
        log.info(f"{tag} response received in {call.latency_s:.2f}s: {call.content!r} "
                 f"(prompt {u.get('prompt_tokens')} tok, cached {u.get('prompt_cache_hit_tokens')}, "
                 f"completion {u.get('completion_tokens')} tok, finish={call.finish_reason})")
        validation = validate_response(call.content, call.finish_reason)
        final_status = validation.status
        log.info(f"{tag} validation: {validation.status.upper()}"
                 + (f" -> label={validation.label}" if validation.label else f" ({validation.detail})"))
    else:
        final_status = call.final_status
        log.info(f"{tag} no usable response: {call.final_status} ({call.error_type})")

    usage = call.usage or {}
    reasoning = ((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
    outcome = {
        **ctx,
        "issue_id": issue.issue_id, "split": issue.split, "row": issue.row, "repo": issue.repo,
        "text_key": issue.text_key, "strategy": strategy,
        "provider": getattr(client, "provider", "unknown"),
        "model_requested": client.model, "model_returned": call.model_returned,
        "params": client.request_params(), "prompt_hash": request.prompt_hash,
        "target_flags": request.target_flags, "examples": request.examples,
        "messages": request.messages,
        "raw_content": call.content, "finish_reason": call.finish_reason,
        "final_status": final_status,
        "predicted_label": validation.label if validation else None,
        "validation_detail": validation.detail if validation else call.error_type,
        "attempts": len(call.attempts), "retries": max(len(call.attempts) - 1, 0),
        "latency_s": call.latency_s, "total_wait_s": call.total_wait_s, "request_id": call.request_id,
        "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "cache_hit_tokens": usage.get("prompt_cache_hit_tokens"),
        "cache_miss_tokens": usage.get("prompt_cache_miss_tokens"),
        "reasoning_tokens": reasoning,
        "estimated_cost_usd": estimate_cost(usage, pricing),
    }
    if reasoning:
        log.info(f"{tag} WARNING: {reasoning} reasoning tokens reported - thinking mode appears to be ON")
    return StepResult(request, call, validation, outcome)
