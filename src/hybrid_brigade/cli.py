"""Standalone CLI for Hybrid Brigade (`hybrid-brigade run | serve | rag-index | rag-search`)."""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import sys
from typing import Sequence

from . import __version__
from .compiler import guard_path_for_cloud
from .pipeline import HybridConfig, run_hybrid_pipeline
from .proxy import create_proxy_server
from .rag import HybridVectorStore
from .router import OpenAICompatClient, select_role_model


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _build_config_from_args(args: argparse.Namespace) -> HybridConfig:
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
    )


def _add_endpoint_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--local-url", help="Local llama.cpp / vLLM OpenAI-compatible URL (default: http://127.0.0.1:8080)")
    p.add_argument("--local-key", help="Optional Bearer key for remote local-GPU host (prefer HYBRID_LOCAL_API_KEY env var)")
    p.add_argument("--cloud-url", help="Cloud Frontier OpenAI-compatible URL (or HYBRID_CLOUD_URL)")
    p.add_argument("--cloud-key", help="Cloud Frontier API key (prefer HYBRID_CLOUD_API_KEY env var over argv)")
    p.add_argument("--cloud-draft-model", help="Stage 3 Frontier draft model ID")
    p.add_argument("--cloud-heal-model", help="Stage 5 Frontier micro-heal model ID")
    p.add_argument("--architect-model", help="Override local Stage 2 architect model ID")
    p.add_argument("--critic-model", help="Override local Stage 4 critic model ID")
    p.add_argument("--threshold-bytes", type=int, default=100_000, help="Size threshold separating Precision-First vs Local-First (default: 100000)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"Hybrid Brigade v{__version__} — Local-GPU + Frontier Inference Compiler")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Compile context files through the 5-stage Auto-Hybrid pipeline")
    _add_endpoint_args(p_run)
    p_run.add_argument("--prompt", required=True, help="Task instructions")
    p_run.add_argument("--force-local-plan", action="store_true", help="Force local GPU pre-compression even when <= threshold")
    p_run.add_argument("--no-heal", action="store_true", help="Skip Stage 5 micro-heal")
    p_run.add_argument("--keep-warm", action="store_true", help="Skip delta VRAM unload after run")
    p_run.add_argument("--out", help="Optional output Markdown path (creates .bak if overwriting)")
    p_run.add_argument("--metrics-out", help="Optional JSON telemetry output path")
    p_run.add_argument("files", nargs="*", help="Input context files")

    p_srv = sub.add_parser("serve", help="Start the OpenAI-compatible HTTP proxy (`POST /v1/chat/completions`)")
    _add_endpoint_args(p_srv)
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1; non-loopback requires HYBRID_PROXY_TOKEN)")
    p_srv.add_argument("--port", type=int, default=8787, help="Bind port (default: 8787)")
    p_srv.add_argument("--allowed-host", action="append", help="Optional allowed Host header value for wildcard binds (repeatable)")
    p_srv.add_argument("--force-local-plan", action="store_true")
    p_srv.add_argument("--no-heal", action="store_true")
    p_srv.add_argument("--keep-warm", action="store_true")

    p_ri = sub.add_parser("rag-index", help="Build/update an incremental SQLite local vector index")
    p_ri.add_argument("--db", required=True, help="SQLite database path")
    p_ri.add_argument("--local-url", default="http://127.0.0.1:8080")
    p_ri.add_argument("--local-key", default="")
    p_ri.add_argument("--model", help="Embeddings model ID (default: auto-resolved `bge-m3`)")
    p_ri.add_argument("--rebuild", action="store_true", help="Atomically rebuild index if embedding model changed")
    p_ri.add_argument("paths", nargs="+", help="Files or directories to index")

    p_rs = sub.add_parser("rag-search", help="Hybrid Dense + Lexical RRF search over local SQLite index")
    p_rs.add_argument("--db", required=True, help="SQLite database path")
    p_rs.add_argument("--query", required=True, help="Search query")
    p_rs.add_argument("--top-k", type=int, default=8)
    p_rs.add_argument("--local-url", default="http://127.0.0.1:8080")
    p_rs.add_argument("--local-key", default="")
    p_rs.add_argument("--model", help="Embeddings model ID")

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
                docs.append((fp, fp.read_text(encoding="utf-8", errors="replace")))
            res = run_hybrid_pipeline(args.prompt, docs, cfg)
            if args.out:
                dest = pathlib.Path(args.out)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.is_file():
                    shutil.copy2(dest, dest.with_suffix(dest.suffix + ".bak"))
                dest.write_text(res.content + "\n", encoding="utf-8", newline="\n")
                print(f"OK: Wrote {len(res.content)} chars ({res.routing_branch}) -> {dest}")
            else:
                print(res.content)
            if args.metrics_out:
                mp = pathlib.Path(args.metrics_out)
                mp.parent.mkdir(parents=True, exist_ok=True)
                mp.write_text(json.dumps(res.metrics, indent=2) + "\n", encoding="utf-8")
            if res.verification_status == "unverified":
                print("WARN: Deliverable returned UNVERIFIED (critic unavailable or patch unapplied); exit=5.", file=sys.stderr)
                return 5
            return 0

        if args.command == "serve":
            cfg = _build_config_from_args(args)
            srv = create_proxy_server(args.host, args.port, cfg, allowed_hosts=args.allowed_host)
            print(f"Hybrid Brigade v{__version__} OpenAI-compatible proxy listening on http://{args.host}:{args.port}/v1")
            try:
                srv.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                srv.server_close()
            return 0

        if args.command == "rag-index":
            client = OpenAICompatClient(args.local_url, api_key=args.local_key)
            mid = select_role_model("embeddings", client.model_ids(), explicit=args.model)
            store = HybridVectorStore(pathlib.Path(args.db))
            stats = store.index_paths([pathlib.Path(p) for p in args.paths], client, mid, rebuild=bool(args.rebuild))
            print(json.dumps(stats, indent=2))
            return 0

        if args.command == "rag-search":
            client = OpenAICompatClient(args.local_url, api_key=args.local_key)
            mid = select_role_model("embeddings", client.model_ids(), explicit=args.model)
            store = HybridVectorStore(pathlib.Path(args.db))
            hits = store.search(args.query, client, mid, top_k=args.top_k)
            for i, h in enumerate(hits, start=1):
                print(f"[{i}] {pathlib.Path(h.path).name}:{h.start_line}-{h.end_line} ({h.section}) dense={h.dense_score} lex={h.lexical_score}")
            return 0
    except PermissionError as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 4
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
