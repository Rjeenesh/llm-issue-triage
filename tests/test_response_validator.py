"""Response validator: usable output vs every model-output failure type."""
import pytest

from triage.validate import EMPTY, FILTERED, INCOMPLETE, INVALID, VALID, validate_response


@pytest.mark.parametrize("content,label", [('{"label": "bug"}', "bug"), (' {"label":"feature"}\n', "feature"),
                                           ('{"label": "question"}', "question")])
def test_valid(content, label):
    v = validate_response(content, "stop")
    assert v.status == VALID and v.label == label


@pytest.mark.parametrize("content,finish,status", [
    (None, "stop", EMPTY),
    ("   ", "stop", EMPTY),
    ('{"label": "bu', "length", INCOMPLETE),
    ('{"label": "bug"}', "content_filter", FILTERED),
    ("bug", "stop", INVALID),                                   # not JSON
    ('```json\n{"label": "bug"}\n```', "stop", INVALID),          # Markdown fence is not repaired
    ('{"label": "Bug"}', "stop", INVALID),                        # wrong case is not mapped
    ('{"label": "enhancement"}', "stop", INVALID),                # invented label
    ('{"label": "bug", "reason": "x"}', "stop", INVALID),         # extra key
    ('{"category": "bug"}', "stop", INVALID),                     # missing key
    ('["bug"]', "stop", INVALID),                                 # wrong type
])
def test_failures_are_recorded_not_guessed(content, finish, status):
    v = validate_response(content, finish)
    assert v.status == status
    assert v.label is None
