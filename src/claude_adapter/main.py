import hmac
import json
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from .backend import Backend
from .config import Config

logger = logging.getLogger(__name__)


class Messages(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str
    max_tokens: int = Field(gt=0)
    messages: list[dict] = Field(min_length=1)
    stream: bool = False


def error(status: int, kind: str, message: str):
    return JSONResponse(status_code=status, content={"type": "error", "error": {"type": kind, "message": message}})


def upstream_error(exc: Exception):
    status = getattr(exc, "status_code", None)
    if not isinstance(status, int) or status not in (400, 401, 403, 404, 408, 429, 500, 502, 503, 504):
        status = 502
    kind = {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error",
            404: "not_found_error", 408: "api_error", 429: "rate_limit_error",
            503: "overloaded_error"}.get(status, "api_error")
    return status, kind, "Upstream request failed"


def log_upstream_error(exc: Exception):
    # Exception messages and response bodies may contain credentials or prompts.
    chain = []
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen and len(chain) < 8:
        seen.add(id(current))
        chain.append(type(current).__name__)
        current = current.__cause__ or current.__context__
    status = getattr(exc, "status_code", None)
    logger.warning("Upstream request failed: status=%s error_chain=%s",
                   status if isinstance(status, int) else "unknown", chain)


def create_app(config: Config, backend=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.backend = backend or Backend(config)
        try:
            yield
        finally:
            await app.state.backend.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    models = {model.model_name: model for model in config.model_list}

    @app.middleware("http")
    async def authorize(request: Request, call_next):
        key = os.environ.get("CLAUDE_ADAPTER_API_KEY")
        if key and request.url.path != "/health":
            auth = request.headers.get("x-api-key", "")
            bearer = request.headers.get("authorization", "")
            if bearer.lower().startswith("bearer "):
                auth = bearer[7:]
            if not hmac.compare_digest(auth, key):
                return error(401, "authentication_error", "Invalid API key")
        return await call_next(request)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        # Do not log Pydantic's input values, messages or arbitrary field names:
        # they may contain prompt text or other private data.
        known_fields = {"model", "max_tokens", "messages", "stream"}
        issues = []
        for issue in exc.errors():
            location = issue.get("loc", ())
            field = location[1] if len(location) > 1 and location[1] in known_fields else "request"
            kind = issue.get("type", "validation_error")
            if kind == "model_attributes_type":
                value = issue.get("input")
                shape = ("null" if value is None else "object" if isinstance(value, dict)
                         else "array" if isinstance(value, list) else "string" if isinstance(value, str)
                         else "bytes" if isinstance(value, bytes) else "boolean" if isinstance(value, bool)
                         else "number" if isinstance(value, (int, float))
                         else "other")
                issues.append((field, kind, shape))
            else:
                issues.append((field, kind))
        logger.warning("Invalid request: path=%s validation=%s", request.url.path, issues)
        return error(400, "invalid_request_error", "Invalid request")

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    async def list_models():
        data = [{"type": "model", "id": name, "display_name": name, "created_at": "2024-01-01T00:00:00Z"} for name in models]
        return {"data": data, "has_more": False, "first_id": data[0]["id"], "last_id": data[-1]["id"]}

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request):
        try:
            data = await request.json()
            if not isinstance(data, dict) or data.get("model") not in models or not isinstance(data.get("messages"), list):
                logger.warning("Invalid count_tokens request: expected a configured model and messages list")
                return error(400, "invalid_request_error", "Invalid model or messages")
            # Conservative byte-based estimate, no remote tokenizer or model metadata.
            text = json.dumps({k: data.get(k) for k in ("system", "messages", "tools")}, ensure_ascii=False)
            return {"input_tokens": max(1, len(text.encode("utf-8")) // 3)}
        except (ValueError, TypeError):
            logger.warning("Invalid JSON in count_tokens request")
            return error(400, "invalid_request_error", "Invalid request")

    @app.post("/v1/messages")
    async def messages(body: Messages, request: Request):
        model = models.get(body.model)
        if not model:
            return error(404, "not_found_error", "Unknown model")
        payload = body.model_dump(exclude_none=True)
        # Do not silently drop unsupported extensions that can alter semantics or trigger SDK side effects.
        supported = {"model", "max_tokens", "messages", "stream", "system", "temperature", "stop_sequences", "tools", "tool_choice", "top_p", "top_k", "metadata"}
        unsupported = set(payload) - supported
        if unsupported:
            # Log only known parameter names: arbitrary keys may contain private data.
            known = {"thinking", "output_config", "output_format", "context_management", "container",
                     "mcp_servers", "service_tier", "speed", "stream_options", "inference_geo",
                     "cache_control", "compaction", "reasoning_effort", "safeguards", "thread", "diagnostics"}
            logger.warning("Unsupported request parameters: known=%s other_count=%d",
                           sorted(unsupported & known), len(unsupported - known))
            return error(400, "invalid_request_error", "Unsupported request parameter")
        try:
            response = await request.app.state.backend.messages(model, payload)
        except Exception as exc:
            log_upstream_error(exc)
            return error(*upstream_error(exc))
        if not body.stream:
            result = response.model_dump(exclude_none=True) if hasattr(response, "model_dump") else dict(response)
            result["model"] = body.model
            return JSONResponse(result)

        async def events():
            try:
                async for event in response:
                    if isinstance(event, bytes):
                        yield event
                    elif isinstance(event, str):
                        yield event.encode()
                    else:
                        data = event.model_dump(exclude_none=True) if hasattr(event, "model_dump") else dict(event)
                        yield f"event: {data['type']}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()
            except Exception as exc:
                log_upstream_error(exc)
                _, kind, message = upstream_error(exc)
                data = json.dumps({"type": "error", "error": {"type": kind, "message": message}})
                yield f"event: error\ndata: {data}\n\n".encode()
            finally:
                close = getattr(response, "aclose", None)
                if close:
                    await close()

        return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app
