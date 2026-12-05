"""Protocol fixtures only; these tests do not assert a real API call or LLM recovery."""

import json
from pathlib import Path

import pytest

from harness.llm import LLM


def test_no_credentials_is_explicit(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="agentic loop cannot run"):
        LLM(model="fixture-model")


def test_vision_json_protocol_and_no_key_in_artifacts(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-not-a-real-secret")

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def read(self, n):
            return json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "diagnosis": "Protocol fixture",
                                        "code": "observe()",
                                    }
                                )
                            }
                        }
                    ]
                }
            ).encode()

    class Opener:
        def open(self, request, timeout):
            body = json.loads(request.data)
            assert request.full_url == "https://example.invalid/v1/chat/completions"
            assert body["messages"][1]["content"][1]["text"] == "failed top"
            assert body["messages"][1]["content"][2]["image_url"]["url"].startswith(
                "data:image/png;base64,"
            )
            assert body["response_format"] == {"type": "json_object"}
            assert (
                request.headers["Authorization"] == "Bearer fixture-not-a-real-secret"
            )
            return Response()

    monkeypatch.setattr("urllib.request.build_opener", lambda *a: Opener())
    image = tmp_path / "top.png"
    image.write_bytes(b"protocol-fixture")
    client = LLM("fixture-model", "https://example.invalid/v1")
    result = client.generate({"task": "fixture"}, [("failed top", image)], tmp_path)
    assert result["code"] == "observe()"
    assert (
        "fixture-not-a-real-secret" not in (tmp_path / "llm_request.json").read_text()
    )
    assert (
        "fixture-not-a-real-secret" not in (tmp_path / "llm_response.json").read_text()
    )


def test_http_error_preserves_diagnosis_and_redacts_key(monkeypatch, tmp_path):
    import io
    import urllib.error

    secret = "fixture-secret-must-not-leak"
    monkeypatch.setenv("OPENAI_API_KEY", secret)

    class Opener:
        def open(self, request, timeout):
            body = json.dumps(
                {
                    "error": {
                        "code": "model_not_found",
                        "message": "Model gpt-6.2 does not exist; echoed key=" + secret,
                    }
                }
            ).encode()
            raise urllib.error.HTTPError(
                request.full_url, 404, "Not Found", {}, io.BytesIO(body)
            )

    monkeypatch.setattr("urllib.request.build_opener", lambda *a: Opener())
    client = LLM("fixture-model", "https://example.invalid/v1")
    with pytest.raises(RuntimeError, match="model_not_found") as failure:
        client.generate({"task": "fixture"}, [], tmp_path)
    assert secret not in str(failure.value)
    details = json.loads((tmp_path / "llm_api_error.json").read_text())
    assert details["status"] == 404
    assert details["code"] == "model_not_found"
    assert "[REDACTED]" in details["message"]
    assert secret not in (tmp_path / "llm_api_error.json").read_text()


def test_unstructured_http_error_is_safe(monkeypatch, tmp_path):
    import io
    import urllib.error

    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")

    class Opener:
        def open(self, request, timeout):
            raise urllib.error.HTTPError(
                request.full_url,
                502,
                "Bad Gateway",
                {},
                io.BytesIO(b"<html>upstream unavailable</html>"),
            )

    monkeypatch.setattr("urllib.request.build_opener", lambda *a: Opener())
    client = LLM("fixture-model", "https://example.invalid/v1")
    with pytest.raises(RuntimeError, match="HTTP 502"):
        client.generate({"task": "fixture"}, [], tmp_path)
    assert (
        json.loads((tmp_path / "llm_api_error.json").read_text())["code"] == "unknown"
    )
