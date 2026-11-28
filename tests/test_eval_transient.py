"""Which provider errors a multi-turn eval session waits out."""

from jutul_agent.eval.solver import is_transient_error


class RateLimitError(Exception):
    pass


class _Status(RuntimeError):
    def __init__(self, status: int) -> None:
        super().__init__("provider error")
        self.status_code = status


def test_named_transient_errors() -> None:
    assert is_transient_error(RateLimitError("slow down"))


def test_retry_error_text() -> None:
    assert is_transient_error(RuntimeError("RetryError[<Future raised AttemptTimeoutError>]"))


def test_status_codes() -> None:
    assert is_transient_error(_Status(429))
    assert is_transient_error(_Status(503))
    assert not is_transient_error(_Status(400))


def test_wrapped_cause() -> None:
    try:
        try:
            raise RateLimitError("inner")
        except RateLimitError as inner:
            raise RuntimeError("outer") from inner
    except RuntimeError as outer:
        assert is_transient_error(outer)


def test_other_errors_end_the_session() -> None:
    assert not is_transient_error(ValueError("prompt is too long"))
