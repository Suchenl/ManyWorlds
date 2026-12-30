"""Provider-agnostic multimodal transport for the resident semantic VLM.

This is intentionally small and mirrors the three provider families already
validated in Open-Robot-Harness:
- OpenAI-compatible Chat Completions
- OpenAI-compatible Responses
- Anthropic Messages

The semantic layer stays stateless and content-addressed even when a provider
also supports provider-managed conversation state.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SemanticProviderConfig:
    name: str
    kind: str
    model: str
    base_url: str = ""
    base_url_env: str = ""
    api_key_env: str = ""
    api_key_optional: bool = False
    image_detail: str | None = None
    max_output_tokens: int = 8192
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    reasoning_effort: str | None = None
    thinking_mode: str | None = None
    reasoning_split: bool | None = None
    service_tier: str | None = None
    chat_template_kwargs: dict[str, Any] | None = None  # openai_chat on vLLM, e.g. {"enable_thinking": false}

    @classmethod
    def from_json(cls, path: str | Path) -> "SemanticProviderConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("semantic provider config must be a JSON object")
        return cls(**raw)

    def resolved_base_url(self) -> str:
        if self.base_url_env:
            value = os.getenv(self.base_url_env, self.base_url)
        else:
            value = self.base_url
        if not value:
            raise RuntimeError(
                f"semantic provider {self.name!r} has no base URL; "
                f"set {self.base_url_env or 'base_url'}"
            )
        return value.rstrip("/")

    def api_key(self) -> str:
        value = os.getenv(self.api_key_env, "") if self.api_key_env else ""
        if not value and not self.api_key_optional:
            raise RuntimeError(
                f"missing API key environment variable: {self.api_key_env}"
            )
        return value


def _endpoint(base_url: str, suffix: str) -> str:
    return base_url.rstrip("/") + "/" + suffix.lstrip("/")


def _post_json(
    url: str,
    *,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: int = 600,
) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"semantic provider HTTP {exc.code} from {url}: {body[:2000]}"
        ) from exc


def _image_url_from_block(block: dict[str, Any]) -> str:
    image = block.get("image_url")
    if isinstance(image, dict):
        url = image.get("url")
    else:
        url = image
    if not isinstance(url, str) or not url:
        raise ValueError("image_url block is missing a URL")
    return url


def _openai_responses_content(
    content: list[dict[str, Any]],
    *,
    image_detail: str | None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for block in content:
        kind = block.get("type")
        if kind == "text":
            out.append({"type": "input_text", "text": str(block.get("text", ""))})
        elif kind == "image_url":
            item: dict[str, Any] = {
                "type": "input_image",
                "image_url": _image_url_from_block(block),
            }
            if image_detail is not None:
                item["detail"] = image_detail
            out.append(item)
        else:
            raise ValueError(f"unsupported semantic content block: {kind!r}")
    return out


def _anthropic_content(content: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for block in content:
        kind = block.get("type")
        if kind == "text":
            out.append({"type": "text", "text": str(block.get("text", ""))})
            continue
        if kind != "image_url":
            raise ValueError(f"unsupported semantic content block: {kind!r}")
        url = _image_url_from_block(block)
        if url.startswith("data:image/"):
            header, payload = url.split(",", 1)
            media_type = header[5:].split(";", 1)[0]
            out.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": payload,
                    },
                }
            )
        else:
            out.append(
                {"type": "image", "source": {"type": "url", "url": url}}
            )
    return out


def _extract_chat_text(result: dict[str, Any]) -> str:
    content = result["choices"][0]["message"]["content"]
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces = [
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        return "".join(pieces)
    raise RuntimeError("chat provider did not return textual message content")


def _extract_responses_text(result: dict[str, Any]) -> str:
    if isinstance(result.get("output_text"), str):
        return result["output_text"]
    pieces: list[str] = []
    for item in result.get("output") or []:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        for block in item.get("content") or []:
            if (
                isinstance(block, dict)
                and block.get("type") in {"output_text", "text"}
                and isinstance(block.get("text"), str)
            ):
                pieces.append(block["text"])
    if not pieces:
        raise RuntimeError("Responses provider did not return output text")
    return "".join(pieces)


def _extract_anthropic_text(result: dict[str, Any]) -> str:
    pieces = [
        str(block.get("text", ""))
        for block in result.get("content") or []
        if isinstance(block, dict) and block.get("type") == "text"
    ]
    if not pieces:
        raise RuntimeError("Anthropic provider did not return text content")
    return "".join(pieces)


def complete_multimodal(
    config: SemanticProviderConfig,
    *,
    system: str,
    content: list[dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    """Run one stateless multimodal semantic call and return text + raw response."""
    base_url = config.resolved_base_url()
    api_key = config.api_key()

    if config.kind == "openai_chat":
        user_content: list[dict[str, Any]] = []
        for block in content:
            if block.get("type") == "image_url" and config.image_detail is not None:
                image = dict(block.get("image_url") or {})
                image["detail"] = config.image_detail
                user_content.append({"type": "image_url", "image_url": image})
            else:
                user_content.append(block)
        payload: dict[str, Any] = {
            "model": config.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_content},
            ],
            "max_tokens": config.max_output_tokens,
            "stream": False,
        }
        for key in ("temperature", "top_p"):
            value = getattr(config, key)
            if value is not None:
                payload[key] = value
        if config.top_k is not None:
            payload["top_k"] = config.top_k
        if config.reasoning_effort is not None:
            payload["reasoning_effort"] = config.reasoning_effort
        if config.thinking_mode is not None:
            payload["thinking"] = {"type": config.thinking_mode}
        if config.reasoning_split is not None:
            payload["reasoning_split"] = config.reasoning_split
        if config.service_tier is not None:
            payload["service_tier"] = config.service_tier
        if config.chat_template_kwargs is not None:
            payload["chat_template_kwargs"] = dict(config.chat_template_kwargs)
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        result = _post_json(
            _endpoint(base_url, "chat/completions"),
            payload=payload,
            headers=headers,
        )
        return _extract_chat_text(result), result

    if config.kind == "openai_responses":
        payload = {
            "model": config.model,
            "instructions": system,
            "input": [
                {
                    "role": "user",
                    "content": _openai_responses_content(
                        content, image_detail=config.image_detail
                    ),
                }
            ],
            "max_output_tokens": config.max_output_tokens,
        }
        for key in ("temperature", "top_p"):
            value = getattr(config, key)
            if value is not None:
                payload[key] = value
        if config.reasoning_effort is not None:
            payload["reasoning"] = {"effort": config.reasoning_effort}
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        result = _post_json(
            _endpoint(base_url, "responses"),
            payload=payload,
            headers=headers,
        )
        return _extract_responses_text(result), result

    if config.kind == "anthropic_messages":
        payload = {
            "model": config.model,
            "max_tokens": config.max_output_tokens,
            "system": system,
            "messages": [
                {"role": "user", "content": _anthropic_content(content)}
            ],
        }
        for key in ("temperature", "top_p", "top_k"):
            value = getattr(config, key)
            if value is not None:
                payload[key] = value
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        }
        if api_key:
            headers["x-api-key"] = api_key
        result = _post_json(
            _endpoint(base_url, "messages"),
            payload=payload,
            headers=headers,
        )
        return _extract_anthropic_text(result), result

    raise ValueError(f"unsupported semantic provider kind: {config.kind!r}")
