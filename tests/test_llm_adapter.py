"""LLM adapter: retries, failure classification and fatal errors, using a fake SDK client."""
import openai
import pytest

try:                      # openai>=3 ships its HTTP layer as httpx2
    import httpx2 as httpx
except ImportError:       # older openai releases use httpx
    import httpx

from triage.llm import DeepSeekClient, FatalLLMError

CFG = {"base_url": "https://example.invalid", "model": "test-model", "temperature": 0.0, "top_p": 1.0,
       "max_tokens": 64, "response_format": "json_object", "request_timeout_s": 5, "max_retries": 2,
       "backoff_s": [2, 4]}
REQ = httpx.Request("POST", "https://example.invalid/chat/completions")


def status_error(cls, code, headers=None):
    return cls(f"HTTP {code}", response=httpx.Response(code, request=REQ, headers=headers or {}), body=None)


class FakeCompletion:
    def __init__(self, content='{"label": "bug"}', finish="stop"):
        self._raw = {"id": "req-1", "model": "test-model-0001",
                     "choices": [{"index": 0, "finish_reason": finish,
                                  "message": {"role": "assistant", "content": content}}],
                     "usage": {"prompt_tokens": 100, "completion_tokens": 6, "total_tokens": 106,
                               "prompt_cache_hit_tokens": 64, "prompt_cache_miss_tokens": 36}}

    def model_dump(self):
        return self._raw


class FakeSDK:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        outer = self

        class Completions:
            def create(self, **kw):
                outer.calls.append(kw)
                item = outer.script.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

        class Chat:
            completions = Completions()
        self.chat = Chat()


def client(script):
    waits = []
    c = DeepSeekClient(CFG, sdk_client=FakeSDK(script), sleep=waits.append)
    return c, waits


MSG = [{"role": "user", "content": "x"}]


def test_success_records_usage_and_params():
    c, _ = client([FakeCompletion()])
    r = c.complete(MSG)
    assert r.final_status == "ok" and r.content == '{"label": "bug"}'
    assert r.usage["prompt_cache_hit_tokens"] == 64 and r.model_returned == "test-model-0001"
    sent = c.sdk.calls[0]
    assert sent["temperature"] == 0.0 and sent["max_tokens"] == 64
    assert sent["response_format"] == {"type": "json_object"} and sent["stream"] is False


def test_timeout_then_success_is_retried_with_backoff():
    c, waits = client([openai.APITimeoutError(request=REQ), FakeCompletion()])
    r = c.complete(MSG)
    assert r.final_status == "ok" and len(r.attempts) == 2 and waits == [2]


def test_retry_after_header_is_respected():
    c, waits = client([status_error(openai.RateLimitError, 429, {"retry-after": "7"}), FakeCompletion()])
    assert c.complete(MSG).final_status == "ok" and waits == [7.0]


def test_exhausted_retries_become_infrastructure_failure():
    errs = [status_error(openai.InternalServerError, 503) for _ in range(3)]
    c, waits = client(errs)
    r = c.complete(MSG)
    assert r.final_status == "infrastructure_failure" and len(r.attempts) == 3 and waits == [2, 4]
    assert r.content is None


def test_bad_request_is_not_retried():
    c, waits = client([status_error(openai.BadRequestError, 400)])
    r = c.complete(MSG)
    assert r.final_status == "request_error" and waits == []


@pytest.mark.parametrize("exc", [lambda: status_error(openai.AuthenticationError, 401),
                                 lambda: status_error(openai.APIStatusError, 402),
                                 lambda: status_error(openai.NotFoundError, 404)])
def test_account_and_config_errors_pause_the_batch(exc):
    c, _ = client([exc()])
    with pytest.raises(FatalLLMError):
        c.complete(MSG)
