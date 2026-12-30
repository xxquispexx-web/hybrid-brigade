"""Zero-Dependency OpenAI-Compatible Hybrid Compiler HTTP Proxy (`hybrid_brigade.proxy`).

Hardened for production/SDK compatibility:
  - Strict model allowlist (`VIRTUAL_MODELS`) returning HTTP `404` on unknown models (typos never leak to cloud).
  - Full OpenAI SSE streaming (`stream: true` -> `chat.completion.chunk` + `data: [DONE]`).
  - Proper multi-turn chat extraction (last `user` turn = active task; prior turns labeled by role; rejects unsupported `tools`/`response_format`/`image_url` with `400`).
  - Security controls: requires Bearer token (`hmac.compare_digest`) for non-loopback binds, validates `Content-Type`, rejects `Transfer-Encoding` (`411`), allowlists `Host` (including bracketed IPv6 `[::1]`), blocks cross-origin browser requests (`Origin`), sets `Connection: close` on early errors, maps upstream `401`/`403` to `502`, enforces socket timeout (`30s`) and concurrency cap (`BoundedSemaphore(8)` -> `429`), and never leaks raw internal exceptions.
"""
from __future__ import annotations

import dataclasses
import hmac
import json
import logging
import os
import pathlib
import socket
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Sequence

from . import __version__
from .compiler import PrivacyFirewallError
from .pipeline import CloudClientLike, HybridConfig, run_hybrid_pipeline
from .router import OpenAICompatClient, UpstreamError, select_role_model

logger = logging.getLogger("hybrid_brigade.proxy")

VIRTUAL_MODELS = (
    "hybrid-brigade-auto",
    "hybrid-brigade-compress",
    "hybrid-brigade-local",
)
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _parse_host_header(raw_host: str) -> str:
    """Normalize HTTP Host header (strips optional port for both IPv4/hostnames and bracketed IPv6 `[::1]:8787`)."""
    h = raw_host.strip().lower()
    if h.startswith("["):
        end = h.find("]")
        return h[: end + 1] if end != -1 else h
    return h.rsplit(":", 1)[0] if ":" in h else h


def _extract_prompt_and_docs(messages: list[dict[str, Any]]) -> tuple[str, list[tuple[pathlib.Path, str]]]:
    """Preserve chat semantics cleanly: last user turn is the active task; large context turns become documents."""
    if not all(isinstance(m, dict) for m in messages):
        raise ValueError("Every item in `messages` must be a JSON object.")

    last_user_idx = -1
    for i, m in enumerate(messages):
        if str(m.get("role") or "").lower() == "user":
            last_user_idx = i
    if last_user_idx == -1:
        raise ValueError("`messages` must contain at least one `user` message.")

    sys_parts: list[str] = []
    history_parts: list[str] = []
    docs: list[tuple[pathlib.Path, str]] = []
    active_task = ""
    doc_idx = 0

    for i, msg in enumerate(messages):
        role = str(msg.get("role") or "user").lower()
        content = msg.get("content")
        if isinstance(content, list):
            text_chunks: list[str] = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = str(part.get("type") or "")
                if ptype == "text":
                    text_chunks.append(str(part.get("text") or ""))
                elif ptype == "image_url":
                    raise ValueError("Proxy does not accept inline `image_url` parts yet; pre-process via CLI.")
            text = "\n".join(text_chunks)
        elif isinstance(content, str) or content is None:
            text = str(content or "")
        else:
            raise ValueError(f"Unsupported `content` type in message index {i}.")

        if not text.strip():
            continue
        if i == last_user_idx:
            if len(text) > 4000:
                doc_idx += 1
                doc_name = f"user_context_{doc_idx}.md"
                docs.append((pathlib.Path(doc_name), text))
                active_task = f"Execute the user's request contained in `{doc_name}` accurately and completely."
            else:
                active_task = text.strip()
        elif role == "system":
            sys_parts.append(text.strip())
        elif len(text) > 4000:
            doc_idx += 1
            doc_name = f"context_{doc_idx}_{role}.md"
            docs.append((pathlib.Path(doc_name), f"[{role}]:\n{text}"))
        else:
            history_parts.append(f"[{role}]: {text.strip()}")

    prompt_parts = []
    if sys_parts:
        prompt_parts.append("SYSTEM INSTRUCTIONS:\n" + "\n\n".join(sys_parts))
    if history_parts:
        prompt_parts.append("CONVERSATION HISTORY:\n" + "\n".join(history_parts))
    prompt_parts.append("USER REQUEST:\n" + (active_task or "Respond accurately to the attached context."))
    return "\n\n".join(prompt_parts), docs


class _SecureThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"


class _SecureThreadingHTTPServerV6(_SecureThreadingHTTPServer):
    address_family = socket.AF_INET6


def create_proxy_server(
    host: str,
    port: int,
    config: HybridConfig,
    *,
    local_client: OpenAICompatClient | None = None,
    cloud_client: CloudClientLike | None = None,
    auth_token: str | None = None,
    allowed_hosts: Sequence[str] | None = None,
    max_concurrency: int = 8,
) -> ThreadingHTTPServer:
    """Create an OpenAI-compatible HTTP proxy serving `/health`, `/v1/models`, and `/v1/chat/completions`."""
    effective_token = (auth_token if auth_token is not None else os.environ.get("HYBRID_PROXY_TOKEN", "")).strip()
    is_wildcard = host in ("0.0.0.0", "::", "")
    if host not in _LOOPBACK_HOSTS and not effective_token:
        raise ValueError(
            f"Refusing to bind non-loopback host '{host}' without an auth token (set `HYBRID_PROXY_TOKEN` or `auth_token`)."
        )

    sem = threading.BoundedSemaphore(max(1, max_concurrency))
    if allowed_hosts:
        host_allowlist: set[str] | None = {h.strip().lower() for h in allowed_hosts if h.strip()} | {"localhost", "127.0.0.1", "[::1]", "::1"}
    elif is_wildcard:
        host_allowlist = None
    else:
        norm_host = f"[{host.lower()}]" if (":" in host and not host.startswith("[")) else host.lower()
        host_allowlist = {norm_host, host.lower(), "localhost", "127.0.0.1", "[::1]", "::1"}

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 30

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            logger.debug(format, *args)

        def _send_json(
            self,
            code: int,
            payload: dict[str, Any],
            close_conn: bool = False,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-Hybrid-Brigade-Version", __version__)
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            if close_conn:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(raw)

        def _send_sse(self, req_id: str, model: str, text: str, verification_status: str) -> None:
            created = int(time.time())
            chunks: list[bytes] = []
            step = 180
            for i in range(0, max(1, len(text)), step):
                piece = text[i : i + step]
                ev = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": piece} if i == 0 else {"content": piece}, "finish_reason": None}],
                }
                chunks.append(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
            final_ev = {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            chunks.append(f"data: {json.dumps(final_ev)}\n\n".encode("utf-8"))
            chunks.append(b"data: [DONE]\n\n")
            body = b"".join(chunks)

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Hybrid-Brigade-Version", __version__)
            self.send_header("X-Hybrid-Verification-Status", verification_status)
            self.end_headers()
            self.wfile.write(body)

        def _check_security(self) -> bool:
            if host_allowlist is not None:
                host_only = _parse_host_header(self.headers.get("Host") or "")
                if host_only and host_only not in host_allowlist:
                    self._send_json(403, {"error": {"message": "Forbidden Host header", "type": "security_error"}}, close_conn=True)
                    return False

            origin = (self.headers.get("Origin") or "").strip()
            if origin:
                self._send_json(403, {"error": {"message": "Cross-origin browser requests are disabled", "type": "security_error"}}, close_conn=True)
                return False

            if effective_token:
                auth = (self.headers.get("Authorization") or "").strip()
                provided = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
                try:
                    ok_tok = hmac.compare_digest(provided.encode("utf-8"), effective_token.encode("utf-8"))
                except Exception:
                    ok_tok = False
                if not ok_tok:
                    self._send_json(401, {"error": {"message": "Invalid or missing Bearer token", "type": "authentication_error"}}, close_conn=True)
                    return False
            return True

        def do_GET(self) -> None:  # noqa: N802
            if not self._check_security():
                return
            path = self.path.rstrip("/")
            if path in ("", "/health", "/v1/health"):
                self._send_json(
                    200,
                    {"status": "ok", "engine": "hybrid-brigade", "version": __version__, "threshold_bytes": config.threshold_bytes},
                )
                return
            if path in ("/models", "/v1/models"):
                now = int(time.time())
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": m, "object": "model", "created": now, "owned_by": "hybrid-brigade"} for m in VIRTUAL_MODELS],
                    },
                )
                return
            self._send_json(404, {"error": {"message": "Unknown endpoint", "type": "invalid_request_error"}}, close_conn=True)

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_security():
                return
            if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": {"message": "Unknown endpoint", "type": "invalid_request_error"}}, close_conn=True)
                return
            if self.headers.get("Transfer-Encoding"):
                self._send_json(411, {"error": {"message": "Transfer-Encoding is not supported; send Content-Length", "type": "invalid_request_error"}}, close_conn=True)
                return
            ctype = (self.headers.get("Content-Type") or "").lower()
            if "application/json" not in ctype:
                self._send_json(415, {"error": {"message": "Content-Type must be application/json", "type": "invalid_request_error"}}, close_conn=True)
                return

            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                self._send_json(400, {"error": {"message": "Invalid Content-Length header", "type": "invalid_request_error"}}, close_conn=True)
                return
            if length <= 0 or length > 25_000_000:
                self._send_json(413 if length > 25_000_000 else 400, {"error": {"message": "Content-Length must be 1..25MB", "type": "invalid_request_error"}}, close_conn=True)
                return

            if not sem.acquire(blocking=False):
                self._send_json(429, {"error": {"message": "Proxy concurrency limit reached; retry shortly", "type": "rate_limit_error"}}, close_conn=True)
                return

            req_id = f"chatcmpl-{uuid.uuid4().hex[:20]}"
            try:
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    self._send_json(400, {"error": {"message": "Malformed JSON request body", "type": "invalid_request_error"}}, close_conn=True)
                    return

                if not isinstance(body, dict):
                    self._send_json(400, {"error": {"message": "JSON body must be an object", "type": "invalid_request_error"}}, close_conn=True)
                    return

                for unsupported in ("tools", "tool_choice", "response_format", "functions"):
                    if body.get(unsupported) is not None:
                        self._send_json(400, {"error": {"message": f"Unsupported parameter `{unsupported}` in hybrid proxy", "type": "invalid_request_error"}})
                        return

                req_model = str(body.get("model") or "hybrid-brigade-auto")
                if req_model not in VIRTUAL_MODELS:
                    self._send_json(404, {"error": {"message": f"Unknown model `{req_model}`. Valid: {', '.join(VIRTUAL_MODELS)}", "type": "model_not_found"}})
                    return

                messages = body.get("messages")
                if not isinstance(messages, list) or not messages:
                    self._send_json(400, {"error": {"message": "`messages` must be a non-empty list", "type": "invalid_request_error"}})
                    return

                try:
                    prompt, docs = _extract_prompt_and_docs(messages)
                except ValueError as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                    return

                req_max_tokens = body.get("max_tokens") or body.get("max_completion_tokens")
                eff_max_tokens = int(req_max_tokens) if isinstance(req_max_tokens, int) and 1 <= req_max_tokens <= 32768 else config.max_tokens
                want_stream = bool(body.get("stream", False))

                try:
                    if req_model == "hybrid-brigade-local":
                        loc = local_client or OpenAICompatClient(config.local_url, api_key=config.local_api_key)
                        avail = loc.model_ids()
                        mid = select_role_model("architect", avail, explicit=config.local_architect_model)
                        text, used_m, _ = loc.chat(mid, messages, max_tokens=eff_max_tokens)
                        metrics: dict[str, Any] = {"routing_branch": "local-only", "local_model": used_m, "est_total_cloud_tokens": 0, "verification_status": "local-only"}
                        out_text = text
                        v_status = "local-only"
                    else:
                        run_cfg = dataclasses.replace(
                            config,
                            max_tokens=eff_max_tokens,
                            keep_warm=True,
                            force_local_plan=config.force_local_plan or (req_model == "hybrid-brigade-compress"),
                        )
                        res = run_hybrid_pipeline(prompt, docs, run_cfg, local_client=local_client, cloud_client=cloud_client)
                        out_text = res.content
                        metrics = res.metrics
                        v_status = res.verification_status
                except PrivacyFirewallError as exc:
                    self._send_json(403, {"error": {"message": str(exc), "type": "privacy_firewall_error"}})
                    return
                except UpstreamError as exc:
                    # Never masquerade upstream 401/403 as a proxy client authentication failure
                    code = 502 if exc.status_code in (401, 403) else (exc.status_code if 400 <= exc.status_code < 600 else 502)
                    logger.warning("Proxy upstream failure [%s]: %s", req_id, exc)
                    self._send_json(code, {"error": {"message": f"Upstream model error (request_id={req_id})", "type": "upstream_error"}})
                    return
                except Exception as exc:
                    logger.exception("Unhandled proxy error [%s]: %s", req_id, exc)
                    self._send_json(502, {"error": {"message": f"Internal proxy error (request_id={req_id})", "type": "server_error"}})
                    return

                if want_stream:
                    self._send_sse(req_id, req_model, out_text, v_status)
                    return

                est_prompt_tok = max(1, int(metrics.get("est_total_cloud_tokens", len(prompt) // 4)))
                est_comp_tok = max(1, len(out_text) // 4)
                self._send_json(
                    200,
                    {
                        "id": req_id,
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": req_model,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": out_text}, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": est_prompt_tok,
                            "completion_tokens": est_comp_tok,
                            "total_tokens": est_prompt_tok + est_comp_tok,
                        },
                        "x_hybrid_metrics": metrics,
                    },
                    extra_headers={"X-Hybrid-Verification-Status": v_status},
                )
            finally:
                sem.release()

    server_cls = _SecureThreadingHTTPServerV6 if ":" in host else _SecureThreadingHTTPServer
    return server_cls((host, port), _Handler)
