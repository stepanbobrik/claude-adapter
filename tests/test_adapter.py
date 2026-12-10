import json
import ssl

import httpx
import pytest
from fastapi.testclient import TestClient

from claude_adapter.config import Config
from claude_adapter.main import create_app


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr("claude_adapter.backend.make_ssl_context", lambda settings: ssl.create_default_context())
    config = Config.model_validate({
        "model_list": [{"model_name": "test", "litellm_params": {"model": "openai/test-model", "api_base": "https://gateway.invalid/v1"}}],
        "litellm_settings": {"ssl_certificate": "client.pem", "ssl_verify": "ca.pem"},
        "request_settings": {"max_retries": 0},
    })
    return create_app(config)


def test_chat_tool_roundtrip(app):
    requests = []

    def upstream(request):
        requests.append(request)
        assert request.url.path == "/v1/chat/completions"
        assert "authorization" not in request.headers
        body = json.loads(request.content)
        assert body["messages"][0] == {"role": "system", "content": "be helpful"}
        assert body["tools"][0]["function"]["name"] == "read_file"
        return httpx.Response(200, json={"id": "chatcmpl-test", "object": "chat.completion", "created": 1,
            "model": "test-model", "choices": [{"index": 0, "message": {"role": "assistant", "content": None,
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a"}'}}]}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13}})

    with TestClient(app) as client:
        app.state.backend.clients["test"]._transport = httpx.MockTransport(upstream)
        response = client.post("/v1/messages", json={"model": "test", "max_tokens": 50,
            "system": "be helpful", "messages": [{"role": "user", "content": "read a"}],
            "tools": [{"name": "read_file", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}]})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["content"][0]["id"] == "call_1"
    assert result["content"][0]["input"] == {"path": "a"}
    assert result["stop_reason"] == "tool_use"
    assert len(requests) == 1


def test_endpoints_and_validation(app, monkeypatch):
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/v1/models").json()["data"][0]["id"] == "test"
        assert client.post("/v1/messages", json={"model": "missing", "max_tokens": 3, "messages": [{"role": "user", "content": "x"}]}).status_code == 404
        assert client.post("/v1/messages", json={"model": "test"}).status_code == 400
        assert client.post("/v1/messages/count_tokens", json={"model": "test", "messages": []}).json()["input_tokens"] > 0
        monkeypatch.setenv("CLAUDE_ADAPTER_API_KEY", "secret")
        assert client.get("/v1/models").status_code == 401
        assert client.get("/v1/models", headers={"x-api-key": "secret"}).status_code == 200


def test_streaming_and_tool_result(app):
    seen = []
    def upstream(request):
        data = json.loads(request.content)
        seen.extend(data["messages"])
        chunks = [
            {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "test-model", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello"}, "finish_reason": None}]},
            {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "test-model", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content="".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks) + "data: [DONE]\n\n")
    with TestClient(app) as client:
        app.state.backend.clients["test"]._transport = httpx.MockTransport(upstream)
        response = client.post("/v1/messages", json={"model": "test", "max_tokens": 30, "stream": True,
            "messages": [{"role": "assistant", "content": [{"type": "tool_use", "id": "call_1", "name": "read", "input": {"path": "a"}}]},
                         {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "file text"}]}]})
    assert response.status_code == 200
    assert 'event: message_start' in response.text
    assert 'event: content_block_delta' in response.text
    assert 'Hello' in response.text
    assert 'event: message_stop' in response.text
    assert any(msg.get("role") == "tool" and msg.get("tool_call_id") == "call_1" for msg in seen)


@pytest.mark.parametrize("status", [401, 403, 429, 500])
def test_upstream_errors(app, status, caplog):
    with TestClient(app) as client:
        app.state.backend.clients["test"]._transport = httpx.MockTransport(
            lambda request: httpx.Response(status, json={"error": {"message": "secret upstream detail", "type": "error"}}))
        response = client.post("/v1/messages", json={"model": "test", "max_tokens": 3, "messages": [{"role": "user", "content": "hi"}]})
    assert response.status_code == status
    assert "secret upstream detail" not in response.text
    assert f"status={status}" in caplog.text
    assert "secret upstream detail" not in caplog.text


def test_multiple_tool_calls_and_followup(app):
    seen = []
    def upstream(request):
        data = json.loads(request.content)
        seen.append(data)
        if len(seen) == 1:
            message = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_a", "type": "function", "function": {"name": "read", "arguments": '{"path":"a"}'}},
                {"id": "call_b", "type": "function", "function": {"name": "read", "arguments": '{"path":"b"}'}}]}
            finish = "tool_calls"
        else:
            message = {"role": "assistant", "content": "done"}
            finish = "stop"
        return httpx.Response(200, json={"id": "chatcmpl-test", "object": "chat.completion", "created": 1,
            "model": "test-model", "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13}})
    with TestClient(app) as client:
        app.state.backend.clients["test"]._transport = httpx.MockTransport(upstream)
        body = {"model": "test", "max_tokens": 50, "messages": [{"role": "user", "content": "read files"}],
                "tools": [{"name": "read", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}]}
        first = client.post("/v1/messages", json=body)
        assert first.status_code == 200, first.text
        blocks = first.json()["content"]
        assert [block["id"] for block in blocks] == ["call_a", "call_b"]
        body["messages"].extend([{"role": "assistant", "content": blocks}, {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "call_a", "content": "A"},
            {"type": "tool_result", "tool_use_id": "call_b", "content": "B"}]}])
        second = client.post("/v1/messages", json=body)
        assert second.status_code == 200, second.text
        assert second.json()["content"][0]["text"] == "done"
    assert [m["tool_call_id"] for m in seen[1]["messages"] if m["role"] == "tool"] == ["call_a", "call_b"]


def test_streaming_tool_json(app):
    chunks = [
        {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "test-model", "choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "read", "arguments": ""}}]}, "finish_reason": None}]},
        {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "test-model", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"path":"a"}'}}]}, "finish_reason": None}]},
        {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "test-model", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
    ]
    wire = "".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    with TestClient(app) as client:
        app.state.backend.clients["test"]._transport = httpx.MockTransport(lambda request: httpx.Response(200, headers={"content-type": "text/event-stream"}, content=wire))
        response = client.post("/v1/messages", json={"model": "test", "max_tokens": 30, "stream": True, "messages": [{"role": "user", "content": "read"}], "tools": [{"name": "read", "input_schema": {"type": "object"}}]})
    assert response.status_code == 200
    assert 'input_json_delta' in response.text
    assert 'call_1' in response.text
    assert 'event: message_stop' in response.text


def test_upstream_timeout(app):
    def timeout(request):
        raise httpx.ReadTimeout("test timeout", request=request)
    with TestClient(app) as client:
        app.state.backend.clients["test"]._transport = httpx.MockTransport(timeout)
        response = client.post("/v1/messages", json={"model": "test", "max_tokens": 3, "messages": [{"role": "user", "content": "hi"}]})
    assert response.status_code == 408


def test_invalid_request_logs_validation_without_request_content(app, caplog):
    with TestClient(app) as client:
        response = client.post("/v1/messages", json={"model": "test", "messages": [{"role": "user", "content": "sensitive prompt"}]})
    assert response.status_code == 400
    assert "max_tokens" in caplog.text
    assert "missing" in caplog.text
    assert "sensitive prompt" not in caplog.text


def test_invalid_request_logs_shape_without_value(app, caplog):
    with TestClient(app) as client:
        response = client.post("/v1/messages", json='{"messages":"secret"}')
    assert response.status_code == 400
    assert "model_attributes_type" in caplog.text
    assert "string" in caplog.text
    assert "secret" not in caplog.text


def test_invalid_content_type_logs_bytes_without_body(app, caplog):
    with TestClient(app) as client:
        response = client.post("/v1/messages", content='{"model":"secret"}', headers={"content-type": "text/plain"})
    assert response.status_code == 400
    assert "model_attributes_type" in caplog.text
    assert "bytes" in caplog.text
    assert "secret" not in caplog.text


def test_unsupported_parameters_logged_without_values(app, caplog):
    with TestClient(app) as client:
        response = client.post("/v1/messages", json={"model": "test", "max_tokens": 30,
            "messages": [{"role": "user", "content": "sensitive prompt"}],
            "thinking": {"type": "enabled", "secret": "private"}, "sensitive key": "private"})
    assert response.status_code == 400
    assert "thinking" in caplog.text
    assert "other_count=1" in caplog.text
    assert "sensitive" not in caplog.text
    assert "private" not in caplog.text


def test_api_key_model_uses_system_ca_without_client_certificate(monkeypatch):
    monkeypatch.setenv("TEST_GATEWAY_KEY", "test-secret")
    def no_mtls(settings):
        raise AssertionError("API-key-only models must not load a client certificate")
    monkeypatch.setattr("claude_adapter.backend.make_ssl_context", no_mtls)
    config = Config.model_validate({"model_list": [{"model_name": "key-model", "litellm_params": {
        "model": "openai/test-model", "api_base": "https://gateway.invalid/v1", "api_key_env": "TEST_GATEWAY_KEY"}}],
        "request_settings": {"max_retries": 0}})
    app = create_app(config)
    def upstream(request):
        assert request.headers["authorization"] == "Bearer test-secret"
        return httpx.Response(200, json={"id": "chatcmpl-test", "object": "chat.completion", "created": 1,
            "model": "test-model", "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
    with TestClient(app) as client:
        tls_context = app.state.backend.clients["key-model"]._transport._pool._ssl_context
        assert tls_context.verify_mode == ssl.CERT_REQUIRED
        assert tls_context.check_hostname
        app.state.backend.clients["key-model"]._transport = httpx.MockTransport(upstream)
        response = client.post("/v1/messages", json={"model": "key-model", "max_tokens": 3,
            "messages": [{"role": "user", "content": "hi"}]})
    assert response.status_code == 200, response.text


def test_mixed_models_use_separate_tls_contexts(monkeypatch):
    monkeypatch.setenv("TEST_GATEWAY_KEY", "test-secret")
    mtls_context = ssl.create_default_context()
    monkeypatch.setattr("claude_adapter.backend.make_ssl_context", lambda settings: mtls_context)
    config = Config.model_validate({"model_list": [
        {"model_name": "mtls", "litellm_params": {"model": "openai/a", "api_base": "https://one.invalid/v1"}},
        {"model_name": "key", "litellm_params": {"model": "openai/b", "api_base": "https://two.invalid/v1", "api_key_env": "TEST_GATEWAY_KEY"}}],
        "litellm_settings": {"ssl_certificate": "client.pem", "ssl_verify": "ca.pem"}})
    with TestClient(create_app(config)) as client:
        clients = client.app.state.backend.clients
        assert clients["mtls"]._transport._pool._ssl_context is mtls_context
        assert clients["key"]._transport._pool._ssl_context is not mtls_context
