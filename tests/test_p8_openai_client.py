"""P8 client tests use synthetic data and fake transports, with the key unset."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
from email.message import Message
from email.utils import format_datetime
from io import BytesIO
import json
import os
import socket
from types import SimpleNamespace
from urllib.error import HTTPError, URLError

import pytest

from citelink import citetracer_adapter as adapter, p8_openai_client as p8

pytestmark = pytest.mark.skipif(
    not adapter.CLONE_PATH.is_dir(), reason="optional pinned CiteTracer checkout is absent"
)

from citelink.h1a_cli import _load_factory

VERDICT = {
    "authors": {"reason": "same toy author", "overall": "exact"},
    "venue": {"reason": "same toy venue", "overall": "alias"},
    "publisher": {"reason": "both empty", "overall": "exact"},
}
INPUT = dict(citation_authors=["Toy A"], candidate_authors=["Toy A"],
             citation_venue="Toy venue", candidate_venue="TV",
             citation_publisher="", candidate_publisher="")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("P8_OPENAI_USAGE_JSONL", raising=False)

    def forbidden(*args, **kwargs):
        raise AssertionError("network forbidden")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


def response(verdict=VERDICT, **kwargs):
    return {"choices": [{"finish_reason": "stop", "message": {
        "content": json.dumps(verdict), **kwargs}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}


def http_error(status, retry_after=None, detail=None):
    headers = Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return HTTPError(p8.ENDPOINT, status, "private server text", headers,
                     BytesIO(json.dumps(detail or {}).encode()))


class Transport:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def __call__(self, payload):
        self.calls.append(deepcopy(payload))
        result = self.outcomes.pop(0)
        if isinstance(result, BaseException):
            raise result
        return deepcopy(result)


def log_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_factory_request_shape_and_private_usage_log(tmp_path, monkeypatch):
    path = tmp_path / "usage.jsonl"
    transport = Transport(response(), response())
    client = p8.make_client(usage_log_path=path, transport=transport)
    assert client.model_id == "gpt-6-luna"
    assert client.classify(**INPUT) == VERDICT
    assert client.classify(**INPUT) == VERDICT
    payload = transport.calls[0]
    assert transport.calls[1] == payload
    assert payload == {
        "model": "gpt-6-luna", "temperature": 0, "seed": 0,
        "max_completion_tokens": 2048, "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": adapter._core().bedrock_agents.FIELD_CLASSIFIER_PROMPT.format(**INPUT)}],
    }
    assert log_rows(path) == [{"model": "gpt-6-luna", "attempt": 1, "status": 200,
                              "usage": response()["usage"]}] * 2
    assert "Toy" not in path.read_text() and "reason" not in path.read_text()
    assert "OPENAI_API_KEY" not in os.environ
    monkeypatch.setenv("P8_OPENAI_USAGE_JSONL", str(path))
    loaded = _load_factory("citelink.p8_openai_client:make_client")()
    assert loaded.usage_log_path == path
    with pytest.raises(TypeError):
        p8.make_client(usage_log_path=path, model="another-model")


def test_usage_destination_required_and_checked_before_transport(tmp_path):
    with pytest.raises(ValueError, match="usage_log_path"):
        p8.make_client()
    with pytest.raises(FileNotFoundError):
        p8.make_client(usage_log_path=tmp_path / "missing" / "usage.jsonl")


def test_key_only_from_environment_and_no_network_when_absent(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("urlopen must not be reached without a key")

    monkeypatch.setattr(p8, "urlopen", forbidden)
    with pytest.raises(p8.P8APIError, match="OPENAI_API_KEY is required"):
        p8._request({"model": "gpt-6-luna"})


def test_urllib_wire_shape_with_fake_environment_and_urlopen(monkeypatch):
    # Replace only this module's environment object; the real key stays unset.
    monkeypatch.setattr(p8, "os", SimpleNamespace(environ={"OPENAI_API_KEY": "fake-test-key"}))
    calls = []

    def urlopen(request, timeout):
        calls.append(request)
        assert timeout == 60
        return BytesIO(json.dumps(response()).encode())

    monkeypatch.setattr(p8, "urlopen", urlopen)
    payload = {"model": "gpt-6-luna", "messages": []}
    assert p8._request(payload) == response()
    request = calls[0]
    assert request.full_url == "https://api.openai.com/v1/chat/completions"
    assert request.get_method() == "POST"
    assert request.get_header("Authorization") == "Bearer fake-test-key"
    assert request.get_header("Content-type") == "application/json"
    assert json.loads(request.data) == payload
    assert "OPENAI_API_KEY" not in os.environ


def test_retries_429_and_5xx_honor_retry_after(tmp_path):
    path, sleeps = tmp_path / "usage.jsonl", []
    transport = Transport(http_error(429, "7"), http_error(503), http_error(500, "1"), response())
    client = p8.make_client(usage_log_path=path, transport=transport, sleep=sleeps.append)
    assert client.classify(**INPUT) == VERDICT
    assert sleeps == [7.0, 2.0, 4.0]
    assert all(call == transport.calls[0] for call in transport.calls)
    rows = log_rows(path)
    assert [row["status"] for row in rows] == [429, 503, 500, 200]
    assert all(row["usage"]["total_tokens"] is None for row in rows[:-1])


def test_retry_after_http_date_and_invalid_values():
    date = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=120), usegmt=True)
    assert 118 <= p8._retry_delay({"Retry-After": date}, 1) <= 120
    for value in ("invalid", "nan", "-inf", "-2", "0"):
        assert p8._retry_delay({"Retry-After": value}, 3) == 4
    assert p8._retry_delay({}, 10) == 60


@pytest.mark.parametrize("retry_after", ["121", "1e100", "inf", format_datetime(
    datetime.now(timezone.utc) + timedelta(days=1), usegmt=True)])
def test_excessive_retry_after_fails_without_wait_or_retry(retry_after, tmp_path):
    sleeps = []
    error = http_error(429, retry_after)
    transport = Transport(error, response())
    client = p8.make_client(usage_log_path=tmp_path / "usage.jsonl",
                            transport=transport, sleep=sleeps.append)
    with pytest.raises(p8.P8APIError, match="^OpenAI Retry-After exceeds 120 seconds$") as exc:
        client.classify(**INPUT)
    assert exc.value.__suppress_context__
    assert error.closed
    assert not sleeps
    assert len(transport.calls) == 1


def test_retry_after_allows_exactly_120_seconds(tmp_path):
    sleeps = []
    client = p8.make_client(usage_log_path=tmp_path / "usage.jsonl",
                            transport=Transport(http_error(503, "120"), response()),
                            sleep=sleeps.append)
    assert client.classify(**INPUT) == VERDICT
    assert sleeps == [120.0]


@pytest.mark.parametrize("status", [401, 403, 404, 408, 422])
def test_non_retryable_http_error_is_sanitized(status, tmp_path):
    path, sleeps = tmp_path / "usage.jsonl", []
    client = p8.make_client(usage_log_path=path, transport=Transport(http_error(status)), sleep=sleeps.append)
    with pytest.raises(p8.P8APIError, match=f"^OpenAI HTTP {status}$"):
        client.classify(**INPUT)
    assert not sleeps
    assert len(log_rows(path)) == 1
    assert "private" not in path.read_text()


def test_retry_exhaustion_is_bounded(tmp_path):
    path, sleeps = tmp_path / "usage.jsonl", []
    transport = Transport(*(http_error(429) for _ in range(5)))
    client = p8.make_client(usage_log_path=path, transport=transport, sleep=sleeps.append)
    with pytest.raises(p8.P8APIError, match="HTTP 429"):
        client.classify(**INPUT)
    assert sleeps == [1, 2, 4, 8]
    assert len(transport.calls) == len(log_rows(path)) == 5


@pytest.mark.parametrize("parameter", ["temperature", "seed"])
def test_unsupported_determinism_control_is_removed_only_when_named(parameter, tmp_path):
    path, sleeps = tmp_path / "usage.jsonl", []
    transport = Transport(http_error(400, detail={"error": {
        "code": "unsupported_value", "param": parameter}}), response(), response())
    client = p8.make_client(usage_log_path=path, transport=transport, sleep=sleeps.append)
    assert client.classify(**INPUT) == VERDICT
    assert client.classify(**INPUT) == VERDICT
    assert parameter in transport.calls[0]
    assert parameter not in transport.calls[1] and parameter not in transport.calls[2]
    assert all(call["model"] == "gpt-6-luna" for call in transport.calls)
    assert not sleeps


@pytest.mark.parametrize("detail", [{}, {"error": {"code": "bad_request", "param": "seed"}},
                                  {"error": {"code": "unsupported_parameter", "param": "model"}}])
def test_other_400_errors_never_change_request(detail, tmp_path):
    transport = Transport(http_error(400, detail=detail))
    client = p8.make_client(usage_log_path=tmp_path / "usage.jsonl", transport=transport)
    with pytest.raises(p8.P8APIError, match="HTTP 400"):
        client.classify(**INPUT)
    assert len(transport.calls) == 1


@pytest.mark.parametrize("bad", [None, {}, {"choices": []}, response({}),
                              response(refusal="private refusal")])
def test_invalid_responses_fail_without_logging_text(bad, tmp_path):
    path = tmp_path / "usage.jsonl"
    client = p8.make_client(usage_log_path=path, transport=Transport(bad))
    with pytest.raises(p8.P8APIError, match="invalid classification"):
        client.classify(**INPUT)
    assert len(log_rows(path)) == 1
    assert "private" not in path.read_text()


def test_transport_failure_does_not_disclose_exception(tmp_path):
    path = tmp_path / "usage.jsonl"
    client = p8.make_client(usage_log_path=path, transport=Transport(URLError("fake-secret-text")))
    with pytest.raises(p8.P8APIError, match="^OpenAI transport failed$"):
        client.classify(**INPUT)
    assert "fake-secret-text" not in path.read_text()
    assert log_rows(path)[0]["status"] is None


def test_client_integrates_with_adapter_on_toy_input(tmp_path):
    record = {"record_id": "toy:one", "title_zh": "圖書服務", "author": "王小明",
              "year": 104, "school": "國立臺灣大學", "dept": "圖書資訊學系"}
    item = {"item_id": "item:012345abcdef", "pool": [record["record_id"]],
            "rendered": "王小明（2016）。圖書服務〔未出版之碩士論文〕。國立臺灣大學圖書資訊學系。"}
    transport = Transport(response())
    client = p8.make_client(usage_log_path=tmp_path / "usage.jsonl", transport=transport)
    result = adapter.run_item(item, [record], client, {})
    assert all(row["status"] == "ok" for row in result.values())
    assert len(transport.calls) == 1


def toy_item():
    record = {"record_id": "toy:one", "title_zh": "圖書服務", "author": "王小明",
              "year": 104, "school": "國立臺灣大學", "dept": "圖書資訊學系"}
    return {"item_id": "item:012345abcdef", "pool": [record["record_id"]],
            "records": [record],
            "rendered": "王小明（2016）。圖書服務〔未出版之碩士論文〕。國立臺灣大學圖書資訊學系。"}


@pytest.mark.parametrize("status,attempts", [(429, 5), (503, 5), (401, 1)])
def test_adapter_does_not_multiply_client_http_retries(status, attempts, tmp_path, monkeypatch):
    monkeypatch.setattr(adapter.time, "sleep", lambda _: pytest.fail("adapter retried API error"))
    transport = Transport(*(http_error(status) for _ in range(attempts)), response())
    sleeps, cache, item = [], {}, toy_item()
    client = p8.make_client(usage_log_path=tmp_path / "usage.jsonl",
                            transport=transport, sleep=sleeps.append)
    result = adapter.run_item(item, item["records"], client, cache)
    assert len(transport.calls) == attempts
    assert len(sleeps) == attempts - 1
    assert result["author"]["errors"] == {"toy:one": "P8APIError"}
    assert result["author"]["status"] == result["venue"]["status"] == "error"
    assert not cache


@pytest.mark.parametrize("bad", [response({}), response(refusal="private"),
                               {"choices": [{"finish_reason": "stop", "message": {"content": "not JSON"}}]}])
def test_adapter_never_rerequests_invalid_200_response(bad, tmp_path, monkeypatch):
    monkeypatch.setattr(adapter.time, "sleep", lambda _: pytest.fail("adapter retried invalid response"))
    transport = Transport(http_error(429), bad, response())
    sleeps, cache, item = [], {}, toy_item()
    client = p8.make_client(usage_log_path=tmp_path / "usage.jsonl",
                            transport=transport, sleep=sleeps.append)
    result = adapter.run_item(item, item["records"], client, cache)
    assert len(transport.calls) == 2
    assert sleeps == [1.0]
    assert result["author"]["status"] == result["venue"]["status"] == "error"
    assert not cache


def test_missing_key_aborts_split_before_items_without_output(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("missing key must fail before items or HTTP transport")

    monkeypatch.setattr(p8, "urlopen", forbidden)
    client = p8.make_client(usage_log_path=tmp_path / "usage.jsonl")
    cache, out, item = tmp_path / "cache.json", tmp_path / "out.json", toy_item()

    def items():
        forbidden()
        yield item

    with pytest.raises(p8.P8APIError, match="^OPENAI_API_KEY is required$"):
        adapter.run_split(items(), client, cache, out)
    with pytest.raises(p8.P8APIError, match="^OPENAI_API_KEY is required$"):
        adapter.run_item(item, item["records"], client, {})
    with pytest.raises(p8.P8APIError, match="^OPENAI_API_KEY is required$"):
        client.classify(**INPUT)
    assert not out.exists() and not cache.exists()
    assert not log_rows(tmp_path / "usage.jsonl")
    client = p8.make_client(usage_log_path=tmp_path / "usage.jsonl", transport=Transport(response()))
    assert adapter.run_split([item], client, cache, out)["complete"] is True
