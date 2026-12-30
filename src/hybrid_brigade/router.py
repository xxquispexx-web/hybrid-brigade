"""Plug-and-Play OpenAI-Compatible Local & Cascading Cloud Router Client (`hybrid_brigade.router`).

Pure Python stdlib HTTP client featuring:
  - Dedicated no-proxy, no-redirect opener (`ProxyHandler({}) + _NoRedirectHandler`) preventing Bearer token
    leakage across ambient system HTTP proxies or 30x redirects.
  - Bounded transient retry on HTTP 502/503 and immediate (<3s) connection resets (never double-billing long reads).
  - Thinking-token starvation auto-retry (preserving `reasoning_effort=None` for non-reasoning models),
    empty-choices safety, and transport/5xx cross-model fallback.
  - `CascadingCloudClient` for automatic multi-provider cloud failover on quota/429/5xx/transport exhaustion.
  - `probe_endpoints_parallel` for concurrent multi-host discovery.
  - Safe delta VRAM snapshot returning `None` on probe failure (never evicting models blindly).
  - Strict `/v1/embeddings` response validation (count, non-empty, `math.isfinite`) with L2 normalization.
"""
from __future__ import annotations

import concurrent.futures
import http.client
import json
import math
import os
import pathlib
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Sequence

DEFAULT_ROLE_PRIORITIES: dict[str, list[str]] = {
    "architect": ["muse-glimmer-1.5", "qwen4-35b-a3b", "bonsai-2.5-27b", "llama-3.3-70b"],
    "critic": ["qwen4-35b-a3b", "nemotron-cascade-3", "muse-glimmer-1.5", "bonsai-2.5-27b"],
    "embeddings": ["bge-m3", "nomic-embed-text"],
}

_CASCADE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504, 529})
_LOOPBACK_HOSTNAMES = frozenset({"127.0.0.1", "localhost", "::1"})
_EMBED_HINT_RE = re.compile(r"(?:^|[-_/])(embed|embeddings|bge|e5|gte|minilm|rerank)(?:$|[-_/])", re.IGNORECASE)


class UpstreamError(RuntimeError):
    """Typed upstream error preserving HTTP status codes when available."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise urllib.error.HTTPError(req.full_url, code, "HTTP redirect blocked for credential safety", headers, fp)


# Explicit ProxyHandler({}) ensures local Bearer tokens & data never traverse ambient HTTP_PROXY settings.
_NO_REDIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())


def validate_cloud_url(url: str, *, allow_insecure_http: bool = False) -> str:
    """Require HTTPS for non-loopback cloud endpoints so API keys and documents never travel in cleartext."""
    cleaned = url.strip()
    parsed = urllib.parse.urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if scheme == "https":
        return cleaned.rstrip("/")
    if scheme == "http" and (allow_insecure_http or host in _LOOPBACK_HOSTNAMES):
        return cleaned.rstrip("/")
    raise ValueError(
        f"Refusing insecure non-HTTPS cloud URL '{cleaned}'. Use https:// (or pass allow_insecure_http=True for trusted LAN proxies)."
    )


def endpoint_origin(url: str) -> tuple[str, str, int]:
    """Return canonical `(scheme, hostname, effective_port)` for safe same-origin credential comparison."""
    parsed = urllib.parse.urlparse(url.strip())
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port or (443 if scheme == "https" else 80)
    return scheme, host, port


def strip_reasoning_blocks(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()


def _is_transient_connect_exc(exc: BaseException, elapsed_sec: float) -> bool:
    """Retry immediate socket disconnects/resets only (<3s elapsed — never double-billing a long generation read)."""
    if elapsed_sec > 3.0:
        return False
    if isinstance(exc, (http.client.RemoteDisconnected, ConnectionResetError, ConnectionAbortedError)):
        return True
    if isinstance(exc, urllib.error.URLError):
        reason = getattr(exc, "reason", None)
        if isinstance(reason, (http.client.RemoteDisconnected, ConnectionResetError, ConnectionAbortedError, TimeoutError, socket.timeout)):
            return True
    return False


def _urlopen_safe(req: urllib.request.Request, timeout: int = 120) -> Any:
    backoffs = (0, 2, 5)
    last_exc: Exception | None = None
    for idx, delay in enumerate(backoffs):
        if delay:
            time.sleep(delay)
        t0 = time.monotonic()
        try:
            return _NO_REDIRECT_OPENER.open(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in (502, 503) and idx + 1 < len(backoffs):
                continue
            raise
        except Exception as exc:
            last_exc = exc
            if _is_transient_connect_exc(exc, time.monotonic() - t0) and idx + 1 < len(backoffs):
                continue
            raise
    assert last_exc is not None
    raise last_exc


class OpenAICompatClient:
    """Zero-dependency client for OpenAI-compatible local (`llama-server`, `vLLM`) or cloud endpoints."""

    def __init__(self, base_url: str, api_key: str = "", timeout: int = 300, label: str | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key.strip()
        self.timeout = timeout
        parsed = urllib.parse.urlparse(self.base_url)
        self.label = label or (parsed.hostname or "endpoint")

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

    def list_models(self, timeout: float = 4.0) -> list[dict[str, Any]] | None:
        """Return model metadata list, or `None` if the endpoint is unreachable/errored."""
        for url in (f"{self._root_url()}/models", self._v1_url("models")):
            try:
                req = urllib.request.Request(url, headers=self._headers(), method="GET")
                with _NO_REDIRECT_OPENER.open(req, timeout=timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                if isinstance(data, dict) and isinstance(data.get("data"), list):
                    return list(data["data"])
            except Exception:
                continue
        return None

    def model_ids(self, timeout: float = 4.0) -> list[str]:
        rows = self.list_models(timeout=timeout)
        return [m["id"] for m in (rows or []) if isinstance(m, dict) and m.get("id")]

    def is_healthy(self, timeout: float = 4.0) -> bool:
        return bool(self.model_ids(timeout=timeout))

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
        """Chat completion with anti-truncation retry, empty-choices safety, and cross-model fallback."""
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

                choices = data.get("choices") if isinstance(data, dict) else None
                if not isinstance(choices, list) or not choices:
                    last_finish = "empty_choices"
                    last_content = ""
                    if idx == 0:
                        continue
                    break
                choice = choices[0] if isinstance(choices[0], dict) else {}
                msg = choice.get("message") or {}
                finish = (choice.get("finish_reason") or "").lower()
                if finish == "content_filter":
                    last_err = UpstreamError(f"Model '{cand}' blocked output (finish_reason=content_filter).", status_code=502)
                    break
                content = strip_reasoning_blocks((msg.get("content") or "").strip())
                if content and finish != "length":
                    usage = dict(data.get("usage") or {})
                    usage.setdefault("_provider", self.label)
                    return content, cand, usage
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
                if not vec or not all(math.isfinite(v) for v in vec):
                    raise UpstreamError(f"Empty or non-finite embedding vector returned by '{model}'.")
                if normalize:
                    norm = math.sqrt(sum(v * v for v in vec))
                    if norm > 1e-12:
                        vec = [v / norm for v in vec]
                out.append(vec)
        return out


class CascadingCloudClient:
    """Automatic multi-provider cloud cascade wrapper.

    Tries each `(client, override_model)` tier in order, failing over automatically on quota/429,
    5xx/529 outages, or transport failures while preserving `400` bad-request errors.
    """

    def __init__(self, tiers: Sequence[tuple[OpenAICompatClient, str | None]]) -> None:
        if not tiers:
            raise ValueError("CascadingCloudClient requires at least one provider tier.")
        self.tiers = list(tiers)
        self.last_provider_used: str | None = None

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 8192,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        fallback_models: Sequence[str] = (),
    ) -> tuple[str, str, dict[str, Any]]:
        last_exc: Exception | None = None
        for idx, (client, tier_model) in enumerate(self.tiers):
            target_model = tier_model or model
            try:
                text, used_m, usage = client.chat(
                    target_model,
                    messages,
                    max_tokens=max_tokens,
                    reasoning_effort=reasoning_effort,
                    temperature=temperature,
                    fallback_models=fallback_models,
                )
                self.last_provider_used = client.label
                usage = dict(usage or {})
                usage["_provider"] = client.label
                usage["_cascade_tier"] = idx + 1
                return text, used_m, usage
            except UpstreamError as exc:
                last_exc = exc
                if exc.status_code == 400:
                    raise
                if idx + 1 < len(self.tiers) and (exc.status_code in _CASCADE_STATUS_CODES or exc.status_code in (401, 403, 404)):
                    continue
                raise
            except Exception as exc:
                last_exc = exc
                if idx + 1 < len(self.tiers):
                    continue
                raise
        assert last_exc is not None
        raise last_exc


def probe_endpoints_parallel(
    clients: Sequence[OpenAICompatClient],
    timeout: float = 3.0,
) -> list[tuple[OpenAICompatClient, list[str]]]:
    """Probe multiple local/remote OpenAI-compatible routers concurrently while preserving order."""
    client_list = list(clients)
    if not client_list:
        return []
    if len(client_list) == 1:
        return [(client_list[0], client_list[0].model_ids(timeout=timeout))]
    results: dict[int, list[str]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(client_list))) as ex:
        futs = {ex.submit(c.model_ids, timeout): idx for idx, c in enumerate(client_list)}
        for fut in concurrent.futures.as_completed(futs):
            idx = futs[fut]
            try:
                results[idx] = fut.result()
            except Exception:
                results[idx] = []
    return [(client_list[i], results.get(i, [])) for i in range(len(client_list))]


def select_role_model(
    role: str,
    available: Sequence[str],
    *,
    roles_file: pathlib.Path | None = None,
    explicit: str | None = None,
    strict_role: bool = False,
    exclude: Sequence[str] = (),
) -> str:
    if explicit:
        return explicit
    exclude_set = set(exclude)
    env_val = os.environ.get(f"HYBRID_MODEL_{role.upper()}", "").strip()
    if env_val and (not available or env_val in available):
        return env_val
    priority = list(DEFAULT_ROLE_PRIORITIES.get(role) or [])
    if roles_file and roles_file.is_file():
        try:
            data = json.loads(roles_file.read_text(encoding="utf-8-sig"))
            spec = (data.get("roles") or {}).get(role) or {}
            if spec.get("priority"):
                priority = list(spec["priority"])
        except (OSError, json.JSONDecodeError):
            pass

    # Filter out embedding-only models when resolving chat roles (`architect`/`critic`)
    pool = list(available)
    if role != "embeddings":
        non_embed = [m for m in pool if not _EMBED_HINT_RE.search(m)]
        if non_embed:
            pool = non_embed

    for cand in priority:
        if cand in pool and cand not in exclude_set:
            return cand
    for cand in priority:
        if cand in pool:
            return cand
    if strict_role and available:
        raise RuntimeError(
            f"No `{role}` model matching {priority} is available on router (available: {', '.join(available)})."
        )
    if pool:
        for cand in pool:
            if cand not in exclude_set:
                return cand
        return pool[0]
    if priority:
        return priority[0]
    raise ValueError(f"No model available or configured for role '{role}'.")
