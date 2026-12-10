import ssl
import subprocess

import pytest
from pydantic import ValidationError

from claude_adapter.config import LiteLLMSettings, ModelParams
from claude_adapter.tls import make_ssl_context


def test_tls_context(tmp_path):
    cert = tmp_path / "cert.pem"
    key = tmp_path / "key.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key), "-out", str(cert), "-subj", "/CN=localhost", "-days", "1"], check=True, capture_output=True)
    settings = LiteLLMSettings(ssl_certificate=cert, ssl_key=key, ssl_verify=cert)
    context = make_ssl_context(settings)
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname
    combined = tmp_path / "combined.pem"
    combined.write_bytes(cert.read_bytes() + key.read_bytes())
    assert make_ssl_context(LiteLLMSettings(ssl_certificate=combined, ssl_verify=cert)).check_hostname


@pytest.mark.parametrize("url", ["http://gateway/v1", "https://user:pass@gateway/v1", "https://gateway/v1?x=y"])
def test_reject_unsafe_url(url):
    with pytest.raises(ValidationError):
        ModelParams(model="openai/test", api_base=url)
