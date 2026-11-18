"""Prompt builder.

Builds the chat message list for one target issue and one strategy. Only title and body of the
target are sent (repository name, dates and the reference label are never sent). Demonstration
labels appear only inside the assistant turns of few-shot strategies.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from .common import LABELS, PROMPTS_DIR, STRATEGIES, TriageError, data_config, sha256_text
from .data import IssueRecord, prepare_example, prepare_target
from .retrieval import ExampleRetriever


@dataclass
class PromptRequest:
    issue_id: str
    strategy: str
    messages: list[dict]
    examples: list[dict] = field(default_factory=list)   # id, repo, label, similarity, title
    target_flags: list[str] = field(default_factory=list)
    prompt_hash: str = ""

    def to_dict(self) -> dict:
        return {"issue_id": self.issue_id, "strategy": self.strategy, "prompt_hash": self.prompt_hash,
                "target_flags": self.target_flags, "examples": self.examples, "messages": self.messages}


def system_prompt() -> str:
    return (PROMPTS_DIR / "system_prompt.txt").read_text(encoding="utf-8").strip()


def user_message(title: str, body: str) -> str:
    """Issue data are JSON-escaped, so text inside an issue cannot break the message format."""
    return json.dumps({"title": title, "body": body}, ensure_ascii=False)


def assistant_message(label: str) -> str:
    if label not in LABELS:
        raise TriageError(f"invalid demonstration label {label!r}")
    return json.dumps({"label": label})


class PromptBuilder:
    def __init__(self, retriever: ExampleRetriever | None, fixed_examples: list[dict]):
        cfg = data_config()
        self.limits = cfg["limits"]
        self.k = cfg["retrieval"]["k"]
        self.retriever = retriever
        self.fixed = {}
        for ex in fixed_examples:
            self.fixed.setdefault(ex["repo"], {})[ex["label"]] = ex
        self.system = system_prompt()

    def _fixed_for(self, repo: str) -> list[dict]:
        if repo not in self.fixed:
            raise TriageError(f"no fixed examples for repository {repo!r}; fixed_3shot needs one of "
                              f"{sorted(self.fixed)}")
        return [dict(self.fixed[repo][lab], similarity=None) for lab in LABELS]

    def select_examples(self, issue: IssueRecord, strategy: str) -> list[dict]:
        if strategy == "zero_shot":
            return []
        if strategy == "fixed_3shot":
            return self._fixed_for(issue.repo)
        if self.retriever is None:
            raise TriageError("retrieval strategies need an ExampleRetriever")
        if strategy == "retrieved_balanced":
            found = self.retriever.balanced(issue)
        elif strategy == "retrieved_topk":
            found = self.retriever.top_k(issue, self.k)
        else:
            raise TriageError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")
        return [{"issue_id": e.issue_id, "repo": e.repo, "label": e.label, "title": e.title,
                 "body": e.body, "similarity": round(e.similarity, 4)} for e in found]

    def build(self, issue: IssueRecord, strategy: str) -> PromptRequest:
        title, body, flags = prepare_target(issue.title, issue.body, self.limits)
        examples = self.select_examples(issue, strategy)
        messages = [{"role": "system", "content": self.system}]
        for ex in examples:
            et, eb = prepare_example(ex["title"], ex["body"], self.limits["example_max_chars"])
            messages.append({"role": "user", "content": user_message(et, eb)})
            messages.append({"role": "assistant", "content": assistant_message(ex["label"])})
        messages.append({"role": "user", "content": user_message(title, body)})
        summary = [{k: ex[k] for k in ("issue_id", "repo", "label", "similarity", "title")} for ex in examples]
        return PromptRequest(issue_id=issue.issue_id, strategy=strategy, messages=messages,
                             examples=summary, target_flags=flags,
                             prompt_hash=sha256_text(json.dumps(messages, ensure_ascii=False)))


def render_messages(messages: list[dict]) -> str:
    """Human-readable rendering of exactly what is sent (used for examples/prompts)."""
    parts = []
    for m in messages:
        parts.append(f"===== {m['role'].upper()} =====\n{m['content']}\n")
    return "\n".join(parts)
