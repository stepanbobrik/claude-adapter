import ssl

from .config import LiteLLMSettings


def make_ssl_context(settings: LiteLLMSettings) -> ssl.SSLContext:
    if settings.ssl_verify is None or settings.ssl_certificate is None:
        raise ValueError("mTLS requires a CA bundle and client certificate")
    context = ssl.create_default_context(cafile=str(settings.ssl_verify))
    context.load_cert_chain(str(settings.ssl_certificate), str(settings.ssl_key) if settings.ssl_key else None)
    return context
