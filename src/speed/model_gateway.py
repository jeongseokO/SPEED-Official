"""Route external evaluation models through the configured OpenAI-compatible gateway."""
from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlsplit

class GatewayConfigurationError(RuntimeError):
    """External evaluation must not fall back to a personal provider account."""


def gateway_client_kwargs() -> dict:
    base_url = os.environ.get("SKIML_BASE_URL", "").strip().rstrip("/")
    parsed = urlsplit(base_url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise GatewayConfigurationError(
            "Set SKIML_BASE_URL to the gateway API base URL; direct provider credentials are not used."
        )
    api_key = os.environ.get("SKIML_API_KEY", "").strip()
    if not api_key:
        key_file = os.environ.get("SKIML_API_KEY_FILE", "").strip()
        if key_file:
            try:
                api_key = Path(key_file).expanduser().read_text().strip()
            except OSError:
                raise GatewayConfigurationError("Cannot read SKIML_API_KEY_FILE.") from None
    if not api_key or any(c.isspace() for c in api_key):
        raise GatewayConfigurationError(
            "Set SKIML_API_KEY or SKIML_API_KEY_FILE to your gateway Virtual Key."
        )
    return {"base_url": base_url, "api_key": api_key}


def gateway_ssl_verify() -> bool:
    value = os.environ.get("SKIML_SSL_VERIFY")
    if value is None:
        return True
    if value.lower() not in {"true", "false", "1", "0"}:
        raise GatewayConfigurationError("SKIML_SSL_VERIFY must be true or false.")
    return value.lower() in {"true", "1"}


def gateway_extra_body(extra_body: dict | None = None) -> dict:
    body = dict(extra_body or {})
    # The gateway caches responses by default; evaluation repeats must remain independent.
    body["cache"] = {**body.get("cache", {}), "no-cache": True, "no-store": True}
    return body


def gateway_completion_kwargs(kwargs: dict) -> dict:
    connection = gateway_client_kwargs()
    routed = dict(kwargs)
    # A supplied provider client or fallback can bypass api_base/api_key.
    if routed.get("client") is not None or routed.get("model_list"):
        raise GatewayConfigurationError("Provider clients/model lists cannot bypass the evaluation gateway.")
    for key in (
        "base_url", "api_version", "azure_endpoint", "azure_ad_token", "azure_ad_token_provider",
        "organization", "project", "fallbacks", "context_window_fallback_dict", "ssl_verify",
    ):
        routed.pop(key, None)
    routed.update(api_base=connection["base_url"], api_key=connection["api_key"], custom_llm_provider="openai",
                  extra_body=gateway_extra_body(routed.get("extra_body")))
    return routed


def completion(*args, **kwargs):
    import litellm

    routed = gateway_completion_kwargs(kwargs)
    with _openai_client(routed) as client:
        return litellm.completion(*args, **routed, client=client)


async def acompletion(*args, **kwargs):
    import litellm

    routed = gateway_completion_kwargs(kwargs)
    async with _openai_client(routed, asynchronous=True) as client:
        return await litellm.acompletion(*args, **routed, client=client)


def text_completion(*args, **kwargs):
    import litellm

    routed = gateway_completion_kwargs(kwargs)
    with _openai_client(routed) as client:
        return litellm.text_completion(*args, **routed, client=client)


def _openai_client(routed: dict, asynchronous: bool = False):
    import httpx
    from openai import AsyncOpenAI, OpenAI

    # LiteLLM's OpenAI path forwards ssl_verify as a request-body field instead
    # of configuring TLS. Set it on our own client without changing global TLS.
    sdk = AsyncOpenAI if asynchronous else OpenAI
    transport = httpx.AsyncClient if asynchronous else httpx.Client
    return sdk(api_key=routed["api_key"], base_url=routed["api_base"],
               http_client=transport(verify=gateway_ssl_verify(), timeout=600))


def alpaca_gateway_kwargs(kwargs: dict) -> dict:
    import httpx

    connection = gateway_client_kwargs()
    routed = dict(kwargs)
    annotation = dict(routed.get("annotation_kwargs") or {})
    client = dict(annotation.get("client_kwargs") or {})
    for key in ("api_key", "base_url", "organization", "project", "azure_endpoint", "api_version"):
        client.pop(key, None)
    if "http_client" not in client:
        client["http_client"] = httpx.Client(verify=gateway_ssl_verify(), timeout=600)
    # The decoder's logging redacts top-level api_key fields, but not keys
    # nested inside client_kwargs. Keep the credential in openai_api_keys.
    annotation.update(
        client_config_path=os.devnull,
        openai_api_keys=[connection["api_key"]],
        openai_api_base=connection["base_url"],
        openai_organization_ids=[None],
        client_kwargs=client,
        extra_body=gateway_extra_body(annotation.get("extra_body")),
    )
    routed["annotation_kwargs"] = annotation
    return routed


if __name__ == "__main__":
    gateway_client_kwargs()
    print("External model gateway configuration is present (credentials omitted).")
