"""Standalone CLI for Hybrid Brigade (`hybrid-brigade run | serve | doctor | rag-index | rag-search | rag-status`)."""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import shutil
import sqlite3
import sys
import time
from typing import Sequence

from . import __version__
from .compiler import PrivacyFirewallError, decode_text_bytes_safely, guard_path_for_cloud
from .pipeline import CloudClientLike, HybridConfig, dry_run_hybrid_pipeline, run_hybrid_pipeline
from .proxy import create_proxy_server
from .rag import HybridVectorStore
from .router import (
    CascadingCloudClient,
    OpenAICompatClient,
    endpoint_origin,
    probe_endpoints_parallel,
    select_role_model,
    validate_cloud_url,
)


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _atomic_write_text(dest: pathlib.Path, content: str, *, backup: bool = False) -> None:
    """Atomic write that retries Windows file locks and preserves `.tmp` if destination stays locked."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if backup and dest.is_file():
        ts_bak = dest.with_suffix(dest.suffix + ".bak")
        try:
            shutil.copy2(dest, ts_bak)
        except OSError:
            pass
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    tmp.write_text(content, encoding="utf-8", newline="\n")
    backoffs = (0.0, 0.1, 0.25, 0.5)
    last_err: OSError | None = None
    for delay in backoffs:
        if delay:
            time.sleep(delay)
        try:
            os.replace(tmp, dest)
            return
        except OSError as exc:
            last_err = exc
    raise OSError(f"Output destination `{dest}` is locked ({last_err}); paid output preserved at: {tmp}")


def _build_config_from_args(args: argparse.Namespace) -> HybridConfig:
    rag_db_raw = getattr(args, "rag_db", None)
    return HybridConfig(
        local_url=args.local_url or os.environ.get("HYBRID_LOCAL_URL", "http://127.0.0.1:8080"),
        local_api_key=args.local_key or os.environ.get("HYBRID_LOCAL_API_KEY", ""),
        cloud_url=args.cloud_url or os.environ.get("HYBRID_CLOUD_URL", ""),
        cloud_api_key=args.cloud_key or os.environ.get("HYBRID_CLOUD_API_KEY", ""),
        cloud_draft_model=args.cloud_draft_model or os.environ.get("HYBRID_CLOUD_DRAFT_MODEL", "gpt-4.1-mini"),
        cloud_heal_model=args.cloud_heal_model or os.environ.get("HYBRID_CLOUD_HEAL_MODEL", "gpt-4.1"),
        local_architect_model=getattr(args, "architect_model", None),
        local_critic_model=getattr(args, "critic_model", None),
        threshold_bytes=int(getattr(args, "threshold_bytes", 100_000)),
        force_local_plan=bool(getattr(args, "force_local_plan", False)),
        enable_heal=not bool(getattr(args, "no_heal", False)),
        keep_warm=bool(getattr(args, "keep_warm", False)),
        allow_insecure_cloud_http=bool(getattr(args, "allow_insecure_cloud_http", False)),
        rag_db_path=pathlib.Path(rag_db_raw) if rag_db_raw else None,
        rag_query=getattr(args, "rag_query", None),
        rag_top_k=int(getattr(args, "rag_top_k", 6)),
        rag_embed_model=getattr(args, "rag_embed_model", None),
    )


def _build_cloud_client(args: argparse.Namespace, cfg: HybridConfig) -> CloudClientLike | None:
    fallbacks = list(getattr(args, "cloud_fallback_url", None) or [])
    if not fallbacks:
        return None
    if not cfg.cloud_url:
        raise ValueError("`--cloud-url` (or HYBRID_CLOUD_URL) is required when using `--cloud-fallback-url`.")
    primary_url = validate_cloud_url(cfg.cloud_url, allow_insecure_http=cfg.allow_insecure_cloud_http)
    primary_origin = endpoint_origin(primary_url)

    tiers: list[tuple[OpenAICompatClient, str | None]] = [
        (OpenAICompatClient(primary_url, api_key=cfg.cloud_api_key, label="primary"), None)
    ]
    for idx, spec in enumerate(fallbacks, start=2):
        parts = [p.strip() for p in spec.split("|")]
        if len(parts) > 3 or not parts[0]:
            raise ValueError(
                f"Invalid `--cloud-fallback-url` spec '{spec}'. Expected `URL`, `URL|MODEL`, or `URL|MODEL|API_KEY_ENV_VAR`."
            )
        fb_url = validate_cloud_url(parts[0], allow_insecure_http=cfg.allow_insecure_cloud_http)
        fb_model = (parts[1] or None) if len(parts) >= 2 else None
        fb_env_name = parts[2] if len(parts) == 3 else ""

        if fb_env_name:
            fb_key = os.environ.get(fb_env_name, "").strip()
            if not fb_key:
                raise ValueError(
                    f"Fallback tier {idx} ({fb_url}) requires non-empty environment variable `{fb_env_name}`."
                )
        elif endpoint_origin(fb_url) == primary_origin:
            fb_key = cfg.cloud_api_key
        else:
            raise ValueError(
                f"Refusing to forward primary cloud API key to different origin '{fb_url}'. "
                "Specify a dedicated env var via `URL|MODEL|ENV_VAR_NAME` (or `URL||ENV_VAR_NAME`)."
            )
        tiers.append((OpenAICompatClient(fb_url, api_key=fb_key, label=f"fallback-{idx}"), fb_model))
    return CascadingCloudClient(tiers)


def _add_endpoint_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--local-url", help="Local llama.cpp / vLLM OpenAI-compatible URL (default: http://127.0.0.1:8080)")
    p.add_argument("--local-key", help="Optional Bearer key for remote local-GPU host (prefer HYBRID_LOCAL_API_KEY env var)")
    p.add_argument("--cloud-url", help="Cloud Frontier OpenAI-compatible HTTPS URL (or HYBRID_CLOUD_URL)")
    p.add_argument("--cloud-key", help="Cloud Frontier API key (prefer HYBRID_CLOUD_API_KEY env var over argv)")
    p.add_argument(
        "--cloud-fallback-url",
        action="append",
        help=(
            "Repeatable fallback cloud tier: `URL|MODEL|KEY_ENV_VAR` (cross-origin requires explicit KEY_ENV_VAR; "
            "primary key is ONLY reused for identical scheme/host/port)."
        ),
    )
    p.add_argument("--allow-insecure-cloud-http", action="store_true", help="Allow plain http:// for non-loopback cloud URLs (trusted LAN only)")
    p.add_argument("--cloud-draft-model", help="Stage 3 Frontier draft model ID")
    p.add_argument("--cloud-heal-model", help="Stage 5 Frontier micro-heal model ID")
    p.add_argument("--architect-model", help="Override local Stage 2 architect model ID (or HYBRID_MODEL_ARCHITECT)")
    p.add_argument("--critic-model", help="Override local Stage 4 critic model ID (or HYBRID_MODEL_CRITIC)")
    p.add_argument("--threshold-bytes", type=int, default=100_000, help="Size threshold separating Precision-First vs Local-First (default: 100000)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"Hybrid Brigade v{__version__} — Local-GPU + Frontier Inference Compiler")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Compile context files through the 5-stage Auto-Hybrid pipeline")
    _add_endpoint_args(p_run)
    p_run.add_argument("--prompt", required=True, help="Task instructions")
    p_run.add_argument("--dry-run", action="store_true", help="Validate privacy, local router, RAG index, and routing plan ($0 tokens)")
    p_run.add_argument("--rag-db", help="Optional local SQLite Hybrid-RRF index for Stage 1 retrieval")
    p_run.add_argument("--rag-query", help="Optional Stage 1 RAG retrieval query (always enforces cloud-safe sticky local_only filtering)")
    p_run.add_argument("--rag-top-k", type=int, default=6, help="Top-K RAG hits to inject (default: 6)")
    p_run.add_argument("--rag-embed-model", help="Optional Stage 1 RAG embeddings model ID (or HYBRID_MODEL_EMBEDDINGS)")
    p_run.add_argument("--force-local-plan", action="store_true", help="Force local GPU pre-compression even when <= threshold")
    p_run.add_argument("--no-heal", action="store_true", help="Skip Stage 5 micro-heal")
    p_run.add_argument("--keep-warm", action="store_true", help="Skip delta VRAM unload after run")
    p_run.add_argument("--out", help="Optional output Markdown path (atomic write + .bak if overwriting)")
    p_run.add_argument("--metrics-out", help="Optional JSON telemetry output path (atomic write)")
    p_run.add_argument("files", nargs="*", help="Input context files")

    p_srv = sub.add_parser("serve", help="Start the OpenAI-compatible HTTP proxy (`POST /v1/chat/completions`; models stay warm by default)")
    _add_endpoint_args(p_srv)
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1; non-loopback requires HYBRID_PROXY_TOKEN)")
    p_srv.add_argument("--port", type=int, default=8787, help="Bind port (default: 8787)")
    p_srv.add_argument("--allowed-host", action="append", help="Optional allowed Host header value for wildcard binds (repeatable)")
    p_srv.add_argument("--force-local-plan", action="store_true")
    p_srv.add_argument("--no-heal", action="store_true")

    p_doc = sub.add_parser("doctor", help="Probe local/remote routers in parallel and inspect optional RAG index ($0)")
    p_doc.add_argument("--local-url", help="Primary local OpenAI-compatible URL (or HYBRID_LOCAL_URL)")
    p_doc.add_argument("--local-key", help="Optional Bearer key (or HYBRID_LOCAL_API_KEY)")
    p_doc.add_argument("--extra-local-url", action="append", help="Additional fallback local router URL to probe in parallel")
    p_doc.add_argument("--cloud-url", help="Cloud URL to verify configuration (or HYBRID_CLOUD_URL)")
    p_doc.add_argument("--db", help="Optional SQLite RAG database to inspect read-only")

    p_ri = sub.add_parser("rag-index", help="Build/update an incremental SQLite local vector index")
    p_ri.add_argument("--db", required=True, help="SQLite database path")
    p_ri.add_argument("--local-url", help="Local router URL (default: HYBRID_LOCAL_URL or http://127.0.0.1:8080)")
    p_ri.add_argument("--local-key", help="Optional Bearer key (or HYBRID_LOCAL_API_KEY)")
    p_ri.add_argument("--model", help="Embeddings model ID (default: auto-resolved `bge-m3`)")
    p_ri.add_argument("--local-only", action="store_true", help="Permanently mark indexed files/directories sticky local-only (excluded from cloud-bound RAG)")
    p_ri.add_argument("--rebuild", action="store_true", help="Transactionally rebuild index into live DB (aborts on any failure; preserves sticky local_only provenance)")
    p_ri.add_argument("paths", nargs="+", help="Files or directories to index")

    p_rs = sub.add_parser("rag-search", help="Hybrid Dense + Lexical RRF search over local SQLite index")
    p_rs.add_argument("--db", required=True, help="SQLite database path")
    p_rs.add_argument("--query", required=True, help="Search query")
    p_rs.add_argument("--top-k", type=int, default=8)
    p_rs.add_argument("--local-url", help="Local router URL (default: HYBRID_LOCAL_URL or http://127.0.0.1:8080)")
    p_rs.add_argument("--local-key", help="Optional Bearer key (or HYBRID_LOCAL_API_KEY)")
    p_rs.add_argument("--model", help="Embeddings model ID")
    p_rs.add_argument("--cloud-bound", action="store_true", help="Filter out sticky local-only chunks, directories, hashes, and sensitive paths before ranking")

    p_rst = sub.add_parser("rag-status", help="Read-only $0 inspection of a local SQLite RAG index")
    p_rst.add_argument("--db", required=True, help="SQLite database path")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _configure_utf8_stdio()
    args = build_parser().parse_args(argv)
    try:
        if args.command == "run":
            cfg = _build_config_from_args(args)
            docs: list[tuple[pathlib.Path, str]] = []
            for raw in args.files:
                fp = pathlib.Path(raw)
                if cfg.enforce_privacy:
                    guard_path_for_cloud(fp)
                if not fp.is_file():
                    raise FileNotFoundError(f"Input file not found: {fp}")
                docs.append((fp, decode_text_bytes_safely(fp.read_bytes(), str(fp))))
            cld_override = _build_cloud_client(args, cfg)
            if args.dry_run:
                rep = dry_run_hybrid_pipeline(args.prompt, docs, cfg, cloud_client=cld_override)
                print(json.dumps(dataclasses.asdict(rep), indent=2))
                return 0 if rep.ok else 2
            res = run_hybrid_pipeline(args.prompt, docs, cfg, cloud_client=cld_override)
            if args.out:
                dest = pathlib.Path(args.out)
                _atomic_write_text(dest, res.content + "\n", backup=True)
                print(f"OK: Wrote {len(res.content)} chars ({res.routing_branch}) -> {dest}")
            else:
                print(res.content)
            if args.metrics_out:
                _atomic_write_text(pathlib.Path(args.metrics_out), json.dumps(res.metrics, indent=2) + "\n")
            if res.verification_status in ("unverified", "reverted"):
                print(
                    f"WARN: Deliverable returned {res.verification_status.upper()} "
                    "(critic unavailable or requested patch not applied); exit=5.",
                    file=sys.stderr,
                )
                return 5
            return 0

        if args.command == "serve":
            cfg = _build_config_from_args(args)
            cld_override = _build_cloud_client(args, cfg)
            srv = create_proxy_server(args.host, args.port, cfg, cloud_client=cld_override, allowed_hosts=args.allowed_host)
            print(f"Hybrid Brigade v{__version__} OpenAI-compatible proxy listening on http://{args.host}:{args.port}/v1")
            try:
                srv.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                srv.server_close()
            return 0

        if args.command == "doctor":
            primary_url = args.local_url or os.environ.get("HYBRID_LOCAL_URL", "http://127.0.0.1:8080")
            local_key = args.local_key or os.environ.get("HYBRID_LOCAL_API_KEY", "")
            primary_origin = endpoint_origin(primary_url)
            clients = [OpenAICompatClient(primary_url, api_key=local_key)]
            for extra_url in list(args.extra_local_url or []):
                extra_key = local_key if endpoint_origin(extra_url) == primary_origin else ""
                clients.append(OpenAICompatClient(extra_url, api_key=extra_key))
            probed = probe_endpoints_parallel(clients, timeout=3.0)
            endpoints = [
                {"url": c.base_url, "healthy": bool(mids), "model_count": len(mids), "models": mids}
                for c, mids in probed
            ]
            rag_info = HybridVectorStore(pathlib.Path(args.db), read_only=True).inspect() if args.db else None
            rag_ok = True if rag_info is None else (bool(rag_info.get("exists")) and not rag_info.get("error"))
            any_local_ok = any(e["healthy"] for e in endpoints)
            cloud_url = args.cloud_url or os.environ.get("HYBRID_CLOUD_URL", "")
            report = {
                "version": __version__,
                "ok": bool(any_local_ok and rag_ok),
                "local_endpoints": endpoints,
                "cloud_configured": bool(cloud_url),
                "rag_index": rag_info,
            }
            print(json.dumps(report, indent=2))
            return 0 if report["ok"] else 1

        if args.command == "rag-index":
            local_url = args.local_url or os.environ.get("HYBRID_LOCAL_URL", "http://127.0.0.1:8080")
            local_key = args.local_key or os.environ.get("HYBRID_LOCAL_API_KEY", "")
            client = OpenAICompatClient(local_url, api_key=local_key)
            mid = select_role_model("embeddings", client.model_ids(), explicit=args.model, strict_role=True)
            store = HybridVectorStore(pathlib.Path(args.db))
            stats = store.index_paths(
                [pathlib.Path(p) for p in args.paths],
                client,
                mid,
                local_only=bool(args.local_only),
                rebuild=bool(args.rebuild),
            )
            print(json.dumps(stats, indent=2))
            if stats.get("failed_files") or stats.get("skipped_missing"):
                print(
                    f"WARN: rag-index incomplete (failed={len(stats.get('failed_files') or [])}, "
                    f"missing={len(stats.get('skipped_missing') or [])}).",
                    file=sys.stderr,
                )
                return 1
            return 0

        if args.command == "rag-search":
            local_url = args.local_url or os.environ.get("HYBRID_LOCAL_URL", "http://127.0.0.1:8080")
            local_key = args.local_key or os.environ.get("HYBRID_LOCAL_API_KEY", "")
            client = OpenAICompatClient(local_url, api_key=local_key)
            mid = select_role_model("embeddings", client.model_ids(), explicit=args.model, strict_role=True)
            store = HybridVectorStore(pathlib.Path(args.db), read_only=True)
            hits = store.search(args.query, client, mid, top_k=args.top_k, cloud_bound=bool(args.cloud_bound))
            for i, h in enumerate(hits, start=1):
                tag = " [LOCAL-ONLY]" if h.local_only else ""
                print(
                    f"[{i}] {pathlib.Path(h.path).name}:{h.start_line}-{h.end_line} "
                    f"({h.section}){tag} dense={h.dense_score} lex={h.lexical_score}"
                )
            return 0

        if args.command == "rag-status":
            info = HybridVectorStore(pathlib.Path(args.db), read_only=True).inspect()
            print(json.dumps(info, indent=2))
            return 0 if (info.get("exists") and not info.get("error")) else 1
    except PrivacyFirewallError as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 4
    except (FileNotFoundError, ValueError, RuntimeError, sqlite3.Error, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
