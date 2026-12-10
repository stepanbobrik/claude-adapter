import os
import ssl
from urllib.parse import urlsplit

# These must be set before LiteLLM is imported.
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
os.environ["LITELLM_TELEMETRY"] = "False"
os.environ["LITELLM_MODE"] = "PRODUCTION"

import httpx
import litellm
from openai import AsyncOpenAI
from litellm.llms.anthropic.messages.adapters.handler import LiteLLMMessagesToCompletionTransformationHandler

from .config import Config, Model
from .tls import make_ssl_context

litellm.telemetry = False
litellm.suppress_debug_info = True


class Backend:
    def __init__(self, config: Config):
        self.config = config
        self.clients: dict[str, httpx.AsyncClient] = {}
        self.sdk_clients: dict[str, AsyncOpenAI] = {}
        mtls_context = None
        key_context = None
        for model in config.model_list:
            params = model.litellm_params
            target = urlsplit(params.api_base)
            base_path = target.path.rstrip("/")
            expected_path = base_path + "/chat/completions"
            key = os.environ.get(params.api_key_env, "") if params.api_key_env else ""
            if params.api_key_env and not key:
                raise ValueError(f"Environment variable {params.api_key_env} is not set")
            if params.api_key_env:
                if key_context is None:
                    key_context = ssl.create_default_context()
                context = key_context
            else:
                if mtls_context is None:
                    mtls_context = make_ssl_context(config.litellm_settings)
                context = mtls_context

            async def guard(request: httpx.Request, *, host=target.hostname, port=target.port or 443,
                            path=expected_path, send_auth=bool(key)):
                if (request.url.scheme != "https" or request.url.host != host
                        or (request.url.port or 443) != port or request.url.path != path
                        or request.url.query):
                    raise RuntimeError("Blocked unexpected upstream destination")
                if not send_auth:
                    request.headers.pop("authorization", None)

            settings = config.request_settings
            self.clients[model.model_name] = httpx.AsyncClient(
                verify=context, trust_env=False, follow_redirects=False,
                timeout=httpx.Timeout(settings.read_timeout, connect=settings.connect_timeout),
                event_hooks={"request": [guard]},
            )
            self.sdk_clients[model.model_name] = AsyncOpenAI(
                api_key=key or "local-mtls-placeholder", base_url=params.api_base,
                http_client=self.clients[model.model_name], max_retries=settings.max_retries,
                timeout=httpx.Timeout(settings.read_timeout, connect=settings.connect_timeout),
            )

    async def close(self):
        for client in self.clients.values():
            await client.aclose()

    async def messages(self, model: Model, payload: dict):
        params = model.litellm_params
        api_key = os.environ.get(params.api_key_env, "") if params.api_key_env else ""
        allowed = {"max_tokens", "messages", "system", "temperature", "stop_sequences", "stream",
                   "tools", "tool_choice", "top_p", "top_k", "metadata"}
        arguments = {key: value for key, value in payload.items() if key in allowed and value is not None}
        return await LiteLLMMessagesToCompletionTransformationHandler.async_anthropic_messages_handler(
            model=params.model, **arguments, api_base=params.api_base,
            api_key=api_key or "local-mtls-placeholder", client=self.sdk_clients[model.model_name],
            num_retries=self.config.request_settings.max_retries,
            drop_params=self.config.litellm_settings.drop_params,
        )
