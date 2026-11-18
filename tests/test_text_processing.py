"""Input validator: normalisation, duplicate keys and length limits."""
from triage.data import normalize_text, prepare_example, prepare_target, shorten_middle, text_key

LIMITS = {"target_title_max_chars": 512, "target_body_head_chars": 3840,
          "target_body_tail_chars": 3840, "example_max_chars": 2048}


def test_normalize_line_endings_and_outer_whitespace():
    assert normalize_text("  a\r\nb\rc  ") == "a\nb\nc"
    assert normalize_text(None) == ""
    assert normalize_text(float("nan")) == ""


def test_text_key_ignores_whitespace_but_not_case():
    assert text_key("Title", "a  b\n c") == text_key("Title", "a b c")
    assert text_key("Title", "abc") != text_key("title", "abc")


def test_shorten_middle_marks_removed_span():
    text = "A" * 10 + "B" * 100 + "C" * 10
    out, removed = shorten_middle(text, 10, 10)
    assert removed == 100
    assert out.startswith("A" * 10) and out.endswith("C" * 10)
    assert "[... 100 characters omitted ...]" in out
    assert shorten_middle("short", 10, 10) == ("short", 0)


def test_prepare_target_flags():
    t, b, flags = prepare_target("x" * 600, "", LIMITS)
    assert len(t) == 512 and b == ""
    assert "title_only" in flags and "title_truncated" in flags
    _, b, flags = prepare_target("t", "y" * 9000, LIMITS)
    assert any(f.startswith("body_middle_removed:") for f in flags)
    assert len(b) < 9000


def test_prepare_example_respects_budget():
    t, b = prepare_example("title", "z" * 10000, 2048)
    assert len(t) + len(b) <= 2048
