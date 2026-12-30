"""Unified local & cloud vision-model client (zero extra SDK dependencies).

Supports three standard HTTP wire protocols using `requests`:
- `ollama`    : Native Ollama `/api/chat` (default; keeps `think=False`, `keep_alive="30m"`, VRAM unload).
- `openai`    : Standard OpenAI-compatible `/chat/completions` (OpenAI, Gemini OpenAI endpoint,
                OpenRouter, Groq, Together, LM Studio, llama.cpp `llama-server`, vLLM, Ollama `/v1`).
- `anthropic` : Native Anthropic Messages API (`/v1/messages`, `x-api-key` + `anthropic-version`).

API keys are read strictly from environment variables (never stored in `config.json` or logs)
and remote non-HTTPS credential transmission is rejected by default.
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import time
import urllib.parse
from typing import Any, Dict, List, Optional

import requests

VALID_PROVIDERS = {"ollama", "openai", "anthropic"}
_DEFAULT_URLS = {
    "ollama": "http://127.0.0.1:11434",
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
}
_DEFAULT_KEY_ENVS = {
    "ollama": "",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}
_ANTHROPIC_VERSION = "2023-06-01"


def _is_loopback_url(url: str) -> bool:
    host = (urllib.parse.urlsplit(url).hostname or "").strip().lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _redact(text: str, secret: str) -> str:
    return text.replace(secret, "[REDACTED]") if secret else text


def _extract_json_dict(raw: str) -> Optional[Dict[str, Any]]:
    txt = (raw or "").strip()
    if not txt:
        return None
    try:
        parsed = json.loads(txt)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    # Strip optional markdown code fences or prose wrapping a JSON object
    fence = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.IGNORECASE | re.DOTALL).strip()
    m = re.search(r"\{[\s\S]*\}", fence)
    if not m:
        return None
    try:
        parsed = json.loads(m.group(0))
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _openai_chat_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"


def _anthropic_messages_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1/messages"):
        return base
    if base.endswith("/v1"):
        return f"{base}/messages"
    return f"{base}/v1/messages"


def _ollama_chat_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/api/chat"):
        return base
    if base.endswith("/v1"):
        base = base[:-3]
    return f"{base}/api/chat"


def resolve_provider(
    cfg: Optional[Dict[str, Any]] = None,
    *,
    provider: Optional[str] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    api_key_env: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve effective LLM provider config with precedence: explicit arg -> env -> config.json -> default."""
    c = cfg or {}
    eff_provider = str(provider or os.environ.get("PHOTOAI_PROVIDER") or c.get("provider") or "ollama").strip().lower()
    if eff_provider not in VALID_PROVIDERS:
        raise ValueError(f"Unsupported provider '{eff_provider}'. Choose one of: {', '.join(sorted(VALID_PROVIDERS))}.")

    raw_url = (
        base_url
        or os.environ.get("PHOTOAI_BASE_URL")
        or c.get("base_url")
        or (c.get("ollama_url") if eff_provider == "ollama" else "")
        or _DEFAULT_URLS[eff_provider]
    )
    eff_url = str(raw_url).strip().rstrip("/")
    parsed_url = urllib.parse.urlsplit(eff_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise ValueError(f"Invalid provider base_url '{eff_url}' (must start with http:// or https://).")

    eff_key_env = str(
        api_key_env
        if api_key_env is not None
        else (os.environ.get("PHOTOAI_API_KEY_ENV") or c.get("api_key_env") or _DEFAULT_KEY_ENVS[eff_provider])
    ).strip()
    api_key = ""
    if eff_key_env:
        api_key = os.environ.get(eff_key_env, "").strip()
    if not api_key and eff_provider != "ollama":
        api_key = os.environ.get("PHOTOAI_API_KEY", "").strip()

    is_loopback = _is_loopback_url(eff_url)
    if (
        api_key
        and parsed_url.scheme != "https"
        and not is_loopback
        and os.environ.get("PHOTOAI_ALLOW_INSECURE_HTTP") != "1"
    ):
        raise ValueError(
            f"Refusing to send API credentials over unencrypted http:// to non-loopback host '{parsed_url.hostname}'. "
            "Use https:// (or set PHOTOAI_ALLOW_INSECURE_HTTP=1 only on a trusted LAN)."
        )

    eff_model = str(
        model
        or os.environ.get("PHOTOAI_MODEL")
        or c.get("default_model")
        or ("gemma4:e4b" if eff_provider == "ollama" else "")
    ).strip()

    return {
        "provider": eff_provider,
        "base_url": eff_url,
        "model": eff_model,
        "api_key_env": eff_key_env,
        "api_key": api_key,
        "is_loopback": is_loopback,
    }


def apply_provider_overrides(
    cfg: Dict[str, Any],
    *,
    provider: Optional[str] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    api_key_env: Optional[str] = None,
) -> Dict[str, Any]:
    """Return a shallow copy of cfg with explicit provider overrides applied."""
    out = dict(cfg)
    if provider:
        out["provider"] = provider.strip().lower()
    if base_url:
        cleaned = base_url.strip().rstrip("/")
        out["base_url"] = cleaned
        if out.get("provider", "ollama") == "ollama":
            out["ollama_url"] = cleaned
    if model:
        out["default_model"] = model.strip()
    if api_key_env is not None and api_key_env.strip():
        out["api_key_env"] = api_key_env.strip()
    return out


def _convert_messages_openai(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    converted: List[Dict[str, Any]] = []
    for m in messages:
        role = str(m.get("role", "user"))
        content = str(m.get("content") or "")
        imgs = m.get("images") or []
        if imgs and role == "user":
            parts: List[Dict[str, Any]] = [{"type": "text", "text": content}]
            for b64 in imgs:
                parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
            converted.append({"role": role, "content": parts})
        else:
            converted.append({"role": role, "content": content})
    return converted


def _convert_messages_anthropic(messages: List[Dict[str, Any]]) -> tuple[str, List[Dict[str, Any]]]:
    sys_parts: List[str] = []
    conv: List[Dict[str, Any]] = []
    for m in messages:
        role = str(m.get("role", "user"))
        content = str(m.get("content") or "")
        if role == "system":
            if content:
                sys_parts.append(content)
            continue
        imgs = m.get("images") or []
        if imgs and role == "user":
            blocks: List[Dict[str, Any]] = [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
                }
                for b64 in imgs
            ]
            blocks.append({"type": "text", "text": content})
            conv.append({"role": role, "content": blocks})
        else:
            conv.append({"role": role if role in {"user", "assistant"} else "user", "content": content})
    return "\n\n".join(sys_parts), conv


def _post_ollama(
    spec: Dict[str, Any],
    messages: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    *,
    schema: Optional[Dict[str, Any]],
    temperature: float,
    num_predict: int,
    timeout: int,
    keep_alive: Optional[str],
) -> str:
    url = _ollama_chat_url(spec["base_url"])
    opts: Dict[str, Any] = {"temperature": float(temperature), "num_predict": int(num_predict)}
    if cfg.get("num_ctx") is not None:
        opts["num_ctx"] = int(cfg["num_ctx"])
    payload: Dict[str, Any] = {
        "model": spec["model"],
        "stream": False,
        "think": False,
        "format": schema if schema is not None else "json",
        "options": opts,
        "messages": messages,
    }
    if keep_alive:
        payload["keep_alive"] = keep_alive
    resp = requests.post(url, json=payload, timeout=timeout)
    if resp.status_code == 400 and "think" in resp.text.lower():
        payload.pop("think", None)
        resp = requests.post(url, json=payload, timeout=timeout)
    if not resp.ok:
        raise RuntimeError(f"Ollama HTTP {resp.status_code}: {resp.text[:350]}")
    msg = resp.json().get("message") or {}
    return str(msg.get("content") or msg.get("thinking") or "").strip()


def _post_openai(
    spec: Dict[str, Any],
    messages: List[Dict[str, Any]],
    *,
    schema: Optional[Dict[str, Any]],
    temperature: float,
    num_predict: int,
    timeout: int,
) -> str:
    api_key = spec["api_key"]
    if not spec["is_loopback"] and not api_key:
        env_name = spec["api_key_env"] or "OPENAI_API_KEY"
        raise ValueError(f"Missing API key for remote OpenAI-compatible endpoint ({spec['base_url']}). Set {env_name}.")
    headers: Dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    url = _openai_chat_url(spec["base_url"])
    base_payload: Dict[str, Any] = {
        "model": spec["model"],
        "messages": _convert_messages_openai(messages),
        "temperature": float(temperature),
        "max_tokens": int(num_predict),
        # Standard OpenAI param preventing thinking models (e.g. Gemma 4, Gemini 2.5) from starving max_tokens.
        "reasoning_effort": "none",
    }

    formats: List[Optional[Dict[str, Any]]] = []
    if schema is not None:
        formats.append({"type": "json_schema", "json_schema": {"name": "photoai_response", "schema": schema}})
    formats.append({"type": "json_object"})
    formats.append(None)

    last_err = ""
    drop_reasoning = False
    for fmt in formats:
        payload = dict(base_payload)
        if drop_reasoning:
            payload.pop("reasoning_effort", None)
        if fmt is not None:
            payload["response_format"] = fmt
        resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
        if not resp.ok and not drop_reasoning and resp.status_code in {400, 422} and "reasoning" in resp.text.lower():
            drop_reasoning = True
            payload.pop("reasoning_effort", None)
            resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
        if resp.ok:
            choices = resp.json().get("choices") or []
            if not choices:
                raise RuntimeError(f"OpenAI-compatible endpoint returned empty choices for {spec['model']}.")
            msg = choices[0].get("message") or {}
            content = msg.get("content")
            if isinstance(content, list):
                text = "".join(str(p.get("text") or "") for p in content if isinstance(p, dict)).strip()
            else:
                text = str(content or "").strip()
            return text or str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
        last_err = _redact(f"HTTP {resp.status_code}: {resp.text[:350]}", api_key)
        # Retry without strict response_format only when server explicitly rejects format/schema option.
        if resp.status_code in {400, 422} and any(w in resp.text.lower() for w in ("response_format", "json_schema", "json_object")):
            continue
        raise RuntimeError(f"OpenAI-compatible error ({spec['model']}): {last_err}")
    raise RuntimeError(f"OpenAI-compatible error ({spec['model']}): {last_err}")


def _post_anthropic(
    spec: Dict[str, Any],
    messages: List[Dict[str, Any]],
    *,
    temperature: float,
    num_predict: int,
    timeout: int,
) -> str:
    api_key = spec["api_key"]
    if not api_key:
        env_name = spec["api_key_env"] or "ANTHROPIC_API_KEY"
        raise ValueError(f"Missing API key for Anthropic ({spec['base_url']}). Set {env_name}.")
    sys_text, conv = _convert_messages_anthropic(messages)
    if not conv:
        raise ValueError("Anthropic request requires at least one user message.")
    payload: Dict[str, Any] = {
        "model": spec["model"],
        "max_tokens": int(num_predict),
        "temperature": float(temperature),
        "messages": conv,
    }
    if sys_text:
        payload["system"] = sys_text
    headers = {
        "Content-Type": "application/json",
        "x-api-key": api_key,
        "anthropic-version": _ANTHROPIC_VERSION,
    }
    url = _anthropic_messages_url(spec["base_url"])
    resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
    if not resp.ok:
        raise RuntimeError(_redact(f"Anthropic HTTP {resp.status_code}: {resp.text[:350]}", api_key))
    blocks = resp.json().get("content") or []
    return "".join(str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text").strip()


def chat_json(
    cfg: Optional[Dict[str, Any]],
    messages: List[Dict[str, Any]],
    *,
    model: Optional[str] = None,
    schema: Optional[Dict[str, Any]] = None,
    temperature: float = 0.20,
    num_predict: int = 1200,
    timeout: int = 120,
    retries: int = 2,
    keep_alive: Optional[str] = None,
) -> Dict[str, Any]:
    """Send a multimodal chat request to Ollama, OpenAI-compatible, or Anthropic and return a parsed JSON dict."""
    eff_cfg = cfg or {}
    spec = resolve_provider(eff_cfg, model=model)
    if not spec["model"]:
        raise ValueError(f"No model configured for provider '{spec['provider']}'. Pass --model or set default_model.")

    work_msgs = list(messages)
    if schema is not None and spec["provider"] == "anthropic":
        hint = f"\n\nReturn ONLY a single valid JSON object matching this schema:\n{json.dumps(schema)}"
        work_msgs.append({"role": "user", "content": hint})

    last_raw = ""
    last_exc: Optional[Exception] = None
    for attempt in range(max(1, int(retries))):
        try:
            if spec["provider"] == "ollama":
                last_raw = _post_ollama(
                    spec, work_msgs, eff_cfg,
                    schema=schema, temperature=temperature, num_predict=num_predict,
                    timeout=timeout, keep_alive=keep_alive,
                )
            elif spec["provider"] == "openai":
                last_raw = _post_openai(
                    spec, work_msgs,
                    schema=schema, temperature=temperature, num_predict=num_predict,
                    timeout=timeout,
                )
            else:
                last_raw = _post_anthropic(
                    spec, work_msgs,
                    temperature=temperature, num_predict=num_predict,
                    timeout=timeout,
                )
            parsed = _extract_json_dict(last_raw)
            if parsed is not None:
                return parsed
            last_exc = RuntimeError(f"Non-JSON response from {spec['provider']}/{spec['model']}: {last_raw[:200]!r}")
            work_msgs.append({"role": "assistant", "content": last_raw})
            work_msgs.append({"role": "user", "content": "Return strictly valid compact JSON matching the requested schema."})
        except ValueError:
            raise
        except Exception as exc:
            last_exc = RuntimeError(_redact(str(exc), spec["api_key"]))
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"LLM JSON call failed ({spec['provider']}/{spec['model']}): {last_exc}")


def check_provider_health(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Check readiness for the configured local or cloud provider without spending paid tokens."""
    spec = resolve_provider(cfg)
    prov = spec["provider"]
    info: Dict[str, Any] = {
        "provider": prov,
        "base_url": spec["base_url"],
        "default_model": spec["model"],
        "is_loopback": spec["is_loopback"],
        "api_key_env": spec["api_key_env"],
        "api_key_present": bool(spec["api_key"]),
        "reachable": False,
        "model_installed": False,
        "ready": False,
    }
    if prov == "ollama":
        tags_base = spec["base_url"][:-3] if spec["base_url"].endswith("/v1") else spec["base_url"]
        try:
            r = requests.get(f"{tags_base}/api/tags", timeout=3)
            if r.ok:
                names = [m.get("name", "") for m in (r.json().get("models") or [])]
                info["reachable"] = True
                info["model_installed"] = any(n == spec["model"] or n.startswith(f"{spec['model']}:") for n in names)
        except Exception:
            pass
        info["ready"] = bool(info["reachable"] and info["model_installed"])
        return info

    if prov == "openai":
        has_auth = spec["is_loopback"] or bool(spec["api_key"])
        headers = {"Authorization": f"Bearer {spec['api_key']}"} if spec["api_key"] else {}
        if has_auth:
            try:
                models_url = f"{spec['base_url'].rstrip('/')}/models"
                r = requests.get(models_url, headers=headers, timeout=4)
                info["reachable"] = r.ok
                if r.ok:
                    data = r.json().get("data") or []
                    ids = [str(m.get("id", "")) for m in data if isinstance(m, dict)]
                    info["model_installed"] = (not ids) or (spec["model"] in ids)
            except Exception:
                # Some compatible gateways restrict /models; don't block when creds + model are set.
                info["reachable"] = False
        info["ready"] = bool(spec["model"] and (info["reachable"] if spec["is_loopback"] else has_auth))
        return info

    # anthropic: verify credentials and model configured without making a billed call
    info["reachable"] = bool(spec["api_key"])
    info["model_installed"] = bool(spec["model"])
    info["ready"] = bool(spec["api_key"] and spec["model"])
    return info
