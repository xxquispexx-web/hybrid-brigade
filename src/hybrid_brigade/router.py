"""Plug-and-Play OpenAI-Compatible Local & Cloud Router Client (`hybrid_brigade.router`).

Pure Python stdlib HTTP client featuring:
  - No-redirect security opener (prevents Bearer token leakage across 30x redirects).
  - Bounded transient HTTP 503 backoff during llama-server router model swaps.
  - Thinking-token starvation auto-retry (preserving `reasoning_effort=None` for non-reasoning models) + fallback.
  - Safe delta VRAM snapshot returning `None` on probe failure (never evicting models blindly).
  - Strict `/v1/embeddings` response validation with L2 normalization.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import re
import time
import urllib.error
import urllib.request
from typing import Any, Sequence

DEFAULT_ROLE_PRIORITIES: dict[str, list[str]] = {
    "architect": ["muse-glimmer-1.5", "qwen4-35b-a3b", "bonsai-2.5-27b", "llama-3.3-70b"],
    "critic": ["qwen4-35b-a3b", "nemotron-cascade-3", "muse-glimmer-1.5", "bonsai-2.5-27b"],
    "embeddings": ["bge-m3", "nomic-embed-text"],
}


class UpstreamError(RuntimeError):
    """Typed upstream error preserving HTTP status codes when available."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise urllib.error.HTTPError(req.full_url, code, "HTTP redirect blocked for credential safety", headers, fp)


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler())


def strip_reasoning_blocks(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()


def _urlopen_safe(req: urllib.request.Request, timeout: int = 120) -> Any:
    backoffs = (0, 3, 6)
    last_exc: Exception | None = None
    for idx, delay in enumerate(backoffs):
        if delay:
            time.sleep(delay)
        try:
            return _NO_REDIRECT_OPENER.open(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code == 503 and idx + 1 < len(backoffs):
                continue
            raise
    assert last_exc is not None
    raise last_exc


class OpenAICompatClient:
    """Zero-dependency client for OpenAI-compatible local (`llama-server`, `vLLM`) or cloud endpoints."""

    def __init__(self, base_url: str, api_key: str = "", timeout: int = 300) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key.strip()
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _root_url(self) -> str:
        return self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url

    def _v1_url(self, suffix: str) -> str:
        s = suffix.lstrip("/")
        return f"{self.base_url}/{s}" if self.base_url.endswith("/v1") else f"{self.base_url}/v1/{s}"

    def list_models(self) -> list[dict[str, Any]] | None:
        """Return model metadata list, or `None` if the endpoint is unreachable/errored."""
        for url in (f"{self._root_url()}/models", self._v1_url("models")):
            try:
                req = urllib.request.Request(url, headers=self._headers(), method="GET")
                with _NO_REDIRECT_OPENER.open(req, timeout=6) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                if isinstance(data, dict) and isinstance(data.get("data"), list):
                    return list(data["data"])
            except Exception:
                continue
        return None

    def model_ids(self) -> list[str]:
        rows = self.list_models()
        return [m["id"] for m in (rows or []) if isinstance(m, dict) and m.get("id")]

    def is_healthy(self) -> bool:
        return self.list_models() is not None

    def snapshot_loaded(self) -> set[str] | None:
        """Snapshot loaded model IDs; returns `None` on probe failure so callers skip blind unload."""
        rows = self.list_models()
        if rows is None:
            return None
        return {
            m["id"]
            for m in rows
            if isinstance(m, dict) and m.get("id") and (m.get("status") or {}).get("value") == "loaded"
        }

    def unload_models(
        self,
        *,
        only_models: Sequence[str] | None = None,
        exclude: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        if exclude is None:
            return []
        rows = self.list_models()
        if rows is None:
            return []
        only_set = set(only_models) if only_models is not None else None
        results: list[dict[str, Any]] = []
        root = self._root_url()
        for m in rows:
            mid = m.get("id") if isinstance(m, dict) else None
            if not mid or mid in exclude or (m.get("status") or {}).get("value") != "loaded":
                continue
            if only_set is not None and mid not in only_set:
                continue
            try:
                req = urllib.request.Request(
                    f"{root}/models/unload?wait=1",
                    data=json.dumps({"model": mid}).encode("utf-8"),
                    headers=self._headers(),
                    method="POST",
                )
                with _NO_REDIRECT_OPENER.open(req, timeout=30) as resp:
                    results.append({"model": mid, "status": resp.status})
            except Exception as exc:
                results.append({"model": mid, "error": str(exc)})
        return results

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 8192,
        reasoning_effort: str | None = "low",
        temperature: float | None = None,
        fallback_models: Sequence[str] = (),
    ) -> tuple[str, str, dict[str, Any]]:
        """Chat completion with anti-truncation retry and cross-model fallback."""
        candidates = [model] + [fb for fb in fallback_models if fb and fb != model]
        last_finish = ""
        last_content = ""
        last_model = model
        last_err: Exception | None = None
        retry_effort = "low" if reasoning_effort is not None else None

        for cand in candidates:
            last_model = cand
            attempts = ((reasoning_effort, max_tokens), (retry_effort, max(max_tokens * 2, 16384)))
            for idx, (eff, mt) in enumerate(attempts):
                payload: dict[str, Any] = {"model": cand, "messages": messages, "max_tokens": mt}
                if eff is not None:
                    payload["reasoning_effort"] = eff
                if temperature is not None:
                    payload["temperature"] = temperature
                req = urllib.request.Request(
                    self._v1_url("chat/completions"),
                    data=json.dumps(payload).encode("utf-8"),
                    headers=self._headers(),
                    method="POST",
                )
                try:
                    with _urlopen_safe(req, timeout=self.timeout) as resp:
                        data = json.loads(resp.read().decode("utf-8", errors="replace"))
                except urllib.error.HTTPError as exc:
                    last_err = UpstreamError(f"Upstream HTTP {exc.code} on model '{cand}'", status_code=exc.code)
                    if exc.code in (400, 401, 403):
                        raise last_err from exc
                    break
                except Exception as exc:
                    last_err = UpstreamError(f"Upstream transport failure on model '{cand}': {exc}", status_code=502)
                    break

                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                finish = (choice.get("finish_reason") or "").lower()
                content = strip_reasoning_blocks((msg.get("content") or "").strip())
                if content and finish != "length":
                    return content, cand, dict(data.get("usage") or {})
                last_finish = finish
                last_content = content
                if idx == 0:
                    continue

        if last_err is not None and not last_content and not last_finish:
            raise last_err
        if last_content:
            raise UpstreamError(f"Model '{last_model}' truncated response (finish_reason={last_finish}).", status_code=502)
        raise UpstreamError(f"Model '{last_model}' starved content inside reasoning tokens (tried={candidates}).", status_code=502)

    def embeddings(
        self,
        model: str,
        texts: Sequence[str],
        *,
        batch_size: int = 16,
        max_chars: int = 18_000,
        normalize: bool = True,
    ) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), max(1, batch_size)):
            batch = [t[:max_chars] if t.strip() else " " for t in texts[start : start + batch_size]]
            req = urllib.request.Request(
                self._v1_url("embeddings"),
                data=json.dumps({"model": model, "input": batch}).encode("utf-8"),
                headers=self._headers(),
                method="POST",
            )
            with _urlopen_safe(req, timeout=180) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            rows = sorted(data.get("data") or [], key=lambda r: int(r.get("index", 0)))
            if len(rows) != len(batch):
                raise UpstreamError(f"Embedding response count mismatch: sent {len(batch)}, received {len(rows)}.")
            for r in rows:
                vec = [float(x) for x in (r.get("embedding") or [])]
                if not vec:
                    raise UpstreamError(f"Empty embedding vector returned by '{model}'.")
                if normalize:
                    norm = math.sqrt(sum(v * v for v in vec))
                    if norm > 1e-12:
                        vec = [v / norm for v in vec]
                out.append(vec)
        return out


def select_role_model(
    role: str,
    available: Sequence[str],
    *,
    roles_file: pathlib.Path | None = None,
    explicit: str | None = None,
) -> str:
    if explicit:
        return explicit
    env_val = os.environ.get(f"HYBRID_MODEL_{role.upper()}", "").strip()
    if env_val and (not available or env_val in available):
        return env_val
    priority = list(DEFAULT_ROLE_PRIORITIES.get(role) or [])
    if roles_file and roles_file.is_file():
        try:
            data = json.loads(roles_file.read_text(encoding="utf-8"))
            spec = (data.get("roles") or {}).get(role) or {}
            if spec.get("priority"):
                priority = list(spec["priority"])
        except (OSError, json.JSONDecodeError):
            pass
    for cand in priority:
        if cand in available:
            return cand
    if available:
        return available[0]
    if priority:
        return priority[0]
    raise ValueError(f"No model available or configured for role '{role}'.")
