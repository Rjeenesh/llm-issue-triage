"""Response validator.

Two levels (D2 section 10):
  usability   - completed, non-empty response that parses as a JSON object matching
                prompts/output_schema.json (exactly one key "label" with an allowed value)
  correctness - checked later by the evaluator against the separate label store

DeepSeek's JSON mode guarantees JSON syntax but not the schema, so this local check is the only
schema enforcement. Nothing is repaired or guessed: Markdown fences, extra keys, other
capitalisation or invented labels are recorded as ``invalid_output`` with the raw text kept.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import jsonschema

from .common import PROMPTS_DIR, load_json

SCHEMA = load_json(PROMPTS_DIR / "output_schema.json")
_VALIDATOR = jsonschema.Draft202012Validator(SCHEMA)

VALID = "valid"
EMPTY = "empty_output"
INCOMPLETE = "incomplete_output"
FILTERED = "content_filtered"
INVALID = "invalid_output"
MODEL_OUTPUT_FAILURES = {EMPTY, INCOMPLETE, FILTERED, INVALID}


@dataclass
class Validation:
    status: str
    label: str | None
    detail: str
    parsed: object = None

    def to_dict(self) -> dict:
        return asdict(self)


def validate_response(content: str | None, finish_reason: str | None) -> Validation:
    if finish_reason == "length":
        return Validation(INCOMPLETE, None, "finish_reason=length: output cut at max_tokens")
    if finish_reason == "content_filter":
        return Validation(FILTERED, None, "finish_reason=content_filter")
    if content is None or not content.strip():
        return Validation(EMPTY, None, "response content is empty")
    try:
        parsed = json.loads(content.strip())
    except json.JSONDecodeError as e:
        return Validation(INVALID, None, f"json_parse_error: {e.msg} at char {e.pos}")
    errors = sorted(_VALIDATOR.iter_errors(parsed), key=lambda e: list(e.path))
    if errors:
        return Validation(INVALID, None, "schema_violation: " + "; ".join(e.message for e in errors[:3]),
                          parsed)
    return Validation(VALID, parsed["label"], "ok", parsed)
