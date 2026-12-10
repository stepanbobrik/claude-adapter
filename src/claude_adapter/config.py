from pathlib import Path
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Server(StrictModel):
    host: str = "127.0.0.1"
    port: int = Field(default=4000, ge=1, le=65535)


class ModelParams(StrictModel):
    model: str
    api_base: str
    api_key_env: str | None = None

    @model_validator(mode="after")
    def validate_target(self):
        url = urlsplit(self.api_base)
        if (url.scheme != "https" or not url.hostname or url.username or url.password
                or url.query or url.fragment):
            raise ValueError("api_base must be an HTTPS URL without credentials, query or fragment")
        if not self.model.startswith("openai/") or self.model.startswith("openai/responses/"):
            raise ValueError("model must use the openai/ Chat Completions provider")
        return self


class Model(StrictModel):
    model_name: str = Field(min_length=1)
    litellm_params: ModelParams


class LiteLLMSettings(StrictModel):
    ssl_certificate: Path | None = None
    ssl_key: Path | None = None
    ssl_verify: Path | None = None
    drop_params: bool = True
    telemetry: bool = False

    @model_validator(mode="after")
    def no_telemetry(self):
        if self.telemetry:
            raise ValueError("telemetry must be false")
        return self


class RequestSettings(StrictModel):
    connect_timeout: float = Field(default=15, gt=0)
    read_timeout: float = Field(default=300, gt=0)
    max_retries: int = Field(default=1, ge=0, le=5)


class Logging(StrictModel):
    level: str = "INFO"
    log_request_body: bool = False
    log_response_body: bool = False

    @model_validator(mode="after")
    def no_bodies(self):
        if self.log_request_body or self.log_response_body:
            raise ValueError("body logging is not supported")
        return self


class Config(StrictModel):
    server: Server = Field(default_factory=Server)
    model_list: list[Model] = Field(min_length=1)
    litellm_settings: LiteLLMSettings = Field(default_factory=LiteLLMSettings)
    request_settings: RequestSettings = Field(default_factory=RequestSettings)
    logging: Logging = Field(default_factory=Logging)

    @model_validator(mode="after")
    def unique_models(self):
        names = [m.model_name for m in self.model_list]
        if len(set(names)) != len(names):
            raise ValueError("duplicate model_name")
        if any(not model.litellm_params.api_key_env for model in self.model_list):
            if not self.litellm_settings.ssl_certificate or not self.litellm_settings.ssl_verify:
                raise ValueError("mTLS models require ssl_certificate and ssl_verify")
        return self


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as f:
        config = Config.model_validate(yaml.safe_load(f))
    tls = config.litellm_settings
    for name in ("ssl_certificate", "ssl_key", "ssl_verify"):
        value = getattr(tls, name)
        if value is not None and not value.is_absolute():
            setattr(tls, name, (path.parent / value).resolve())
    return config
