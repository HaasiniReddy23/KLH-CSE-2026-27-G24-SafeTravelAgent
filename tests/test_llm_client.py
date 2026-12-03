import pytest

from src.llm_client import FakeLLMClient, GeminiClient, call_with_retry, get_llm_client


def test_fake_client_is_predictable():
    assert FakeLLMClient().generate("sys", "hi") == "[fake reply] hi"


def test_factory_returns_fake_client():
    assert isinstance(get_llm_client("fake"), FakeLLMClient)


def test_factory_rejects_unknown_provider():
    with pytest.raises(ValueError):
        get_llm_client("banana")


def test_gemini_client_requires_key_and_model():
    with pytest.raises(ValueError):
        GeminiClient(api_key="", model="")


class BusyError(Exception):
    def __init__(self, code):
        super().__init__("service busy")
        self.code = code


def test_retry_succeeds_after_a_busy_response():
    attempts, pauses = [], []

    def flaky():
        attempts.append(1)
        if len(attempts) < 3:
            raise BusyError(503)
        return "ok"

    assert call_with_retry(flaky, sleep=pauses.append) == "ok"
    assert len(attempts) == 3
    assert pauses == [2.0, 4.0]  # waits longer each time


def test_retry_does_not_repeat_errors_that_will_not_fix_themselves():
    attempts = []

    def bad_request():
        attempts.append(1)
        raise BusyError(400)

    with pytest.raises(BusyError):
        call_with_retry(bad_request, sleep=lambda _s: None)
    assert len(attempts) == 1


def test_retry_gives_up_after_the_last_attempt():
    attempts = []

    def always_busy():
        attempts.append(1)
        raise BusyError(429)

    with pytest.raises(BusyError):
        call_with_retry(always_busy, max_attempts=3, sleep=lambda _s: None)
    assert len(attempts) == 3
