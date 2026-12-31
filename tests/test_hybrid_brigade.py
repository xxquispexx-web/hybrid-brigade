#!/usr/bin/env python3
"""Unit, proxy (streaming & security), RAG v4, cascading router, compiler, and generic leak-gate tests for `hybrid-brigade`."""
from __future__ import annotations

import codecs
import contextlib
import io
import json
import os
import pathlib
import re
import sqlite3
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from hybrid_brigade import (
    LOCAL_ONLY_MARKER,
    HybridVectorStore,
    PrivacyFirewallError,
    __version__,
    create_proxy_server,
)
from hybrid_brigade.cli import _atomic_write_text, _build_cloud_client, _build_config_from_args, build_parser
from hybrid_brigade.cli import main as cli_main
from hybrid_brigade.compiler import (
    compute_anchor_coverage_gaps,
    decode_text_bytes_safely,
    extract_gap_token_set,
    extract_verbatim_anchors,
    ground_critic_citations,
    guard_path_for_cloud,
    guard_text_for_cloud,
)
from hybrid_brigade.pipeline import HybridConfig, _budgeted_local_slices, dry_run_hybrid_pipeline, run_hybrid_pipeline
from hybrid_brigade.proxy import _extract_prompt_and_docs, _parse_host_header
from hybrid_brigade.rag import _compute_tied_ranks, _lexical_score, _tokenize_lexical
from hybrid_brigade.router import (
    CascadingCloudClient,
    OpenAICompatClient,
    UpstreamError,
    probe_endpoints_parallel,
    select_role_model,
    validate_cloud_url,
)


class _MockClient(OpenAICompatClient):
    def __init__(
        self,
        responses: list[str],
        models: list[str] | None = None,
        fail_chat: bool = False,
        fail_chat_status: int | None = None,
        fail_embed: bool = False,
        fail_unload: bool = False,
        pre_loaded: set[str] | None = None,
        label: str = "mock-client",
    ) -> None:
        super().__init__("http://mock.local", label=label)
        self._responses = list(responses)
        self._models = list(models) if models is not None else ["mock-architect", "mock-critic", "bge-m3"]
        self.fail_chat = fail_chat
        self.fail_chat_status = fail_chat_status
        self.fail_embed = fail_embed
        self.fail_unload = fail_unload
        self._pre_loaded = set(pre_loaded) if pre_loaded is not None else set()
        self.calls: list[tuple[str, str]] = []
        self.unloaded = False
        self.unloaded_only: list[str] | None = None
        self.unloaded_exclude: set[str] | None = None

    def model_ids(self, timeout: float = 4.0) -> list[str]:
        return list(self._models)

    def snapshot_loaded(self) -> set[str] | None:
        return set(self._pre_loaded)

    def unload_models(self, *, only_models=None, exclude=None):
        if self.fail_unload:
            raise RuntimeError("Simulated unload HTTP timeout")
        self.unloaded = True
        self.unloaded_only = list(only_models) if only_models is not None else None
        self.unloaded_exclude = set(exclude) if exclude is not None else None
        return [{"model": m, "status": 200} for m in (self.unloaded_only or [])]

    def chat(self, model, messages, **kwargs):
        if self.fail_chat_status is not None:
            raise UpstreamError(f"Simulated HTTP {self.fail_chat_status}", status_code=self.fail_chat_status)
        if self.fail_chat:
            raise RuntimeError("Simulated chat failure")
        # Capture the FULL message payload so tests can verify zero private chunk leakage!
        self.calls.append((model, str(messages[-1].get("content", ""))))
        text = self._responses.pop(0) if self._responses else "VERDICT: CLEAN"
        return text, model, {"_provider": self.label}

    def embeddings(self, model, texts, **kwargs):
        if self.fail_embed:
            raise UpstreamError("Simulated embedding backend outage", status_code=503)
        vecs = []
        for t in texts:
            low = t.lower()
            v = [
                1.0 if "quantum" in low else 0.05,
                1.0 if "billing" in low else 0.05,
                1.0 if "rollback" in low else 0.05,
                0.2,
            ]
            norm = sum(x * x for x in v) ** 0.5
            vecs.append([x / norm for x in v])
        return vecs


class TestHybridBrigade(unittest.TestCase):
    def test_version_and_exports(self) -> None:
        self.assertEqual(__version__, "1.1.0")
        self.assertTrue(issubclass(PrivacyFirewallError, PermissionError))
        self.assertIsNotNone(HybridVectorStore)
        self.assertIsNotNone(create_proxy_server)

    def test_zero_private_leaks_across_portfolio_repo(self) -> None:
        """Generic public leak gate across ALL repo files using repo-relative paths and non-leaking diagnostics."""
        generic_patterns = [
            ("RFC 6598 CGNAT IP", re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")),
            ("Local Drive/User path", re.compile(r"(?:[A-Za-z]:[/\\]{1,2}(?:My Drive|Users[/\\])|/(?:home|Users)/[A-Za-z0-9._-]+/)", re.IGNORECASE)),
            ("Non-example email", re.compile(r"\b[A-Za-z0-9._%+-]+@(?!example\.(?:org|com|net)\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
        ]
        ext_pat = os.environ.get("HYBRID_DENYLIST_REGEX", "").strip()
        if ext_pat:
            generic_patterns.append(("External denylist", re.compile(ext_pat, re.IGNORECASE)))

        skip_parts = frozenset({"__pycache__", ".git", ".venv", "venv", ".pytest_cache", "dist", "build"})
        scanned = 0
        for fp in REPO_ROOT.rglob("*"):
            if not fp.is_file():
                continue
            rel = fp.relative_to(REPO_ROOT)
            # Tool caches (.ruff_cache, .mypy_cache, ...) hold absolute local paths and are never committed.
            if any(part.startswith(".") and part != ".github" for part in rel.parts[:-1]):
                continue
            if any(part in skip_parts or part.endswith(".egg-info") for part in rel.parts):
                continue
            scanned += 1
            txt = fp.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(txt.splitlines(), start=1):
                for label, pat in generic_patterns:
                    m = pat.search(line)
                    # Do not echo matched text to avoid exposing external denylist terms in CI logs
                    self.assertIsNone(m, f"PRIVACY LEAK ({label}) detected in {rel}:{lineno}")
        self.assertGreaterEqual(scanned, 10, f"Leak gate scanned unexpectedly few files: {scanned}")

    def test_privacy_firewall_secrets_paths_utf32_utf16_and_local_only_marker(self) -> None:
        ssn = "-".join(("123", "45", "6789"))
        for sample in (
            "SSN: " + ssn,
            "AWS1=" + "AKIA" + "IOSFODNN7EXAMPLE",
            "AWS2=" + "ASIA" + "IOSFODNN7EXAMPLE",
            "GKEY=" + "AIza" + ("A" * 34) + "-",
            "GOAUTH=" + "GOCSPX-" + ("a" * 24),
            "STRIPE=" + "sk_live_" + ("9" * 24),
            "GH=" + "ghs_" + ("z" * 28),
            "HF=" + "hf_" + ("b" * 28),
            "NPM=" + "npm_" + ("c" * 28),
            "-----BEGIN " + "PGP PRIVATE KEY BLOCK-----\nabc",
            f"Header with {LOCAL_ONLY_MARKER} provenance",
            "text\x00hidden",
        ):
            with self.assertRaises(PrivacyFirewallError, msg=f"Firewall failed to block sample prefix {sample[:12]}"):
                guard_text_for_cloud(sample)

        for bad_path in (
            "secrets/plan.md",
            "keys/id_ed25519",
            "tls/server.key",
            "tls/cert.pfx",
            "config/.netrc",
            "repo/.git-credentials",
            ".kube/config",
        ):
            with self.assertRaises(PrivacyFirewallError, msg=f"Path firewall failed on {bad_path}"):
                guard_path_for_cloud(pathlib.Path(bad_path))

        # UTF-32-LE BOM, UTF-16LE BOM, and BOM-less UTF-16BE must all decode cleanly so secrets cannot evade regex
        decoded_u32 = decode_text_bytes_safely(codecs.BOM_UTF32_LE + f"SSN: {ssn}".encode("utf-32-le"), "u32.txt")
        self.assertIn(ssn, decoded_u32)
        with self.assertRaises(PrivacyFirewallError):
            guard_text_for_cloud(decoded_u32, "u32.txt")

        decoded_bom = decode_text_bytes_safely(f"SSN: {ssn}".encode("utf-16"), "bom.txt")
        self.assertIn(ssn, decoded_bom)
        with self.assertRaises(PrivacyFirewallError):
            guard_text_for_cloud(decoded_bom, "bom.txt")

        decoded_be = decode_text_bytes_safely(f"SSN: {ssn}".encode("utf-16-be"), "bomless_be.txt")
        self.assertIn(ssn, decoded_be)
        with self.assertRaises(PrivacyFirewallError):
            guard_text_for_cloud(decoded_be, "bomless_be.txt")

        with self.assertRaises(PrivacyFirewallError):
            decode_text_bytes_safely(b"abc\x00def", "binary.bin")

        loc = _MockClient([])
        cld = _MockClient(["should never run"])
        with self.assertRaises(PrivacyFirewallError):
            run_hybrid_pipeline(
                "Summarize",
                [(pathlib.Path("secrets/plan.md"), "Clean text inside secret dir")],
                HybridConfig(cloud_url="https://api.example.org/v1"),
                local_client=loc,
                cloud_client=cld,
            )
        self.assertEqual(cld.calls, [])

    def test_full_doc_buried_middle_id_and_grounder(self) -> None:
        pad = "".join(f"export function f{i}(x: number) {{ return x + {i}; }}\n" for i in range(700))
        ts_code = pad + "export const CRITICAL = 'POST-08'; // DO NOT skip validation\n" + pad
        self.assertGreater(len(ts_code), 65_000)

        anchors = extract_verbatim_anchors([(pathlib.Path("selftest.ts"), ts_code)])
        self.assertIn("POST-08", anchors)

        diff = compute_anchor_coverage_gaps("Generic summary.", [(pathlib.Path("selftest.ts"), ts_code)])
        self.assertIn("POST-08", diff)
        self.assertIn("DO NOT skip validation", diff)

        grounded = ground_critic_citations("Check `POST-08`, `selftest.ts`, and `ghost_file.yaml`.", [(pathlib.Path("selftest.ts"), ts_code)])
        self.assertIn("POST-08", grounded)
        self.assertIn("attached raw source file", grounded)
        self.assertIn("exact artifact not found", grounded)

    def test_anchor_budget_fairness_and_omitted_count(self) -> None:
        f1 = "\n".join(f"- Ticket `REL-{100 + i}` DO NOT bypass gate {i} " + ("x" * 220) for i in range(15))
        f2 = "- Ticket `SEC-999` NEVER disable audit logging.\n"
        anchors = extract_verbatim_anchors([(pathlib.Path("file1.md"), f1), (pathlib.Path("file2.md"), f2)], max_chars=1800)
        self.assertIn("file1.md", anchors)
        self.assertIn("file2.md", anchors)
        self.assertIn("SEC-999", anchors)
        self.assertIn("additional anchors omitted by budget", anchors)

    def test_router_retry_https_role_selection_cascade_and_parallel_probe(self) -> None:
        # Insecure plain http:// rejected for non-loopback cloud URLs; loopback allowed
        with self.assertRaises(ValueError):
            validate_cloud_url("http://api.example.org/v1")
        self.assertEqual(validate_cloud_url("https://api.example.org/v1/"), "https://api.example.org/v1")
        self.assertEqual(validate_cloud_url("http://127.0.0.1:9000/v1"), "http://127.0.0.1:9000/v1")

        # Chat role selection skips embedding models and prefers cross-family critic via `exclude`
        avail = ["bge-m3", "chat-alpha", "chat-beta"]
        arch = select_role_model("architect", avail)
        crit = select_role_model("critic", avail, exclude=(arch,))
        self.assertEqual(arch, "chat-alpha")
        self.assertEqual(crit, "chat-beta")

        seen_payloads: list[dict] = []

        class _R:
            def __init__(self, body: dict) -> None:
                self._b = json.dumps(body).encode("utf-8")

            def read(self) -> bytes:
                return self._b

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def _fake_open(req, timeout=120):
            payload = json.loads(req.data.decode("utf-8"))
            seen_payloads.append(payload)
            if len(seen_payloads) == 1:
                return _R({"choices": [{"finish_reason": "length", "message": {"content": "partial"}}]})
            return _R({"choices": [{"finish_reason": "stop", "message": {"content": "complete"}}]})

        client = OpenAICompatClient("https://api.example.org/v1", api_key="k")
        self.assertEqual(client.label, "api.example.org")
        with mock.patch("hybrid_brigade.router._NO_REDIRECT_OPENER.open", side_effect=_fake_open):
            out, _, _ = client.chat("gpt-4.1", [{"role": "user", "content": "hi"}], reasoning_effort=None)
        self.assertEqual(out, "complete")
        self.assertNotIn("reasoning_effort", seen_payloads[0])
        self.assertNotIn("reasoning_effort", seen_payloads[1])

        def _empty_then_ok(req, timeout=120):
            payload = json.loads(req.data.decode("utf-8"))
            if payload["model"] == "bad-model":
                return _R({"choices": []})
            return _R({"choices": [{"finish_reason": "stop", "message": {"content": "fallback ok"}}]})

        with mock.patch("hybrid_brigade.router._NO_REDIRECT_OPENER.open", side_effect=_empty_then_ok):
            out_fb, used_fb, _ = client.chat("bad-model", [{"role": "user", "content": "hi"}], fallback_models=["good-model"])
        self.assertEqual(out_fb, "fallback ok")
        self.assertEqual(used_fb, "good-model")

        with mock.patch(
            "hybrid_brigade.router._NO_REDIRECT_OPENER.open",
            return_value=_R({"data": [{"index": 0, "embedding": [0.1, float("nan"), 0.2]}]}),
        ):
            with self.assertRaises(UpstreamError):
                client.embeddings("bge-m3", ["hello"])

        tier1_429 = _MockClient([], fail_chat_status=429, label="tier-primary")
        tier2_503 = _MockClient([], fail_chat_status=503, label="tier-secondary")
        tier3_ok = _MockClient(["Cascade answer"], label="tier-tertiary")
        cascade = CascadingCloudClient([(tier1_429, None), (tier2_503, "alt-mid"), (tier3_ok, "final-mid")])
        txt, used_m, usage = cascade.chat("primary-mid", [{"role": "user", "content": "ping"}])
        self.assertEqual(txt, "Cascade answer")
        self.assertEqual(used_m, "final-mid")
        self.assertEqual(usage["_provider"], "tier-tertiary")
        self.assertEqual(usage["_cascade_tier"], 3)

        tier_400 = _MockClient([], fail_chat_status=400, label="bad-req")
        cascade_400 = CascadingCloudClient([(tier_400, None), (tier3_ok, None)])
        with self.assertRaises(UpstreamError) as ctx_400:
            cascade_400.chat("m", [{"role": "user", "content": "bad"}])
        self.assertEqual(ctx_400.exception.status_code, 400)

        c_a = _MockClient([], models=["m-a"], label="A")
        c_b = _MockClient([], models=[], label="B")
        c_c = _MockClient([], models=["m-c1", "m-c2"], label="C")
        probed = probe_endpoints_parallel([c_a, c_b, c_c], timeout=1.0)
        self.assertEqual([(c.label, mids) for c, mids in probed], [("A", ["m-a"]), ("B", []), ("C", ["m-c1", "m-c2"])])

    def test_cross_origin_fallback_never_forwards_primary_api_key(self) -> None:
        """Cross-origin fallback MUST reject missing dedicated env var and send only its own Bearer key."""
        parser = build_parser()
        # Cross-origin without dedicated ENV var -> refused at startup!
        args_bad = parser.parse_args([
            "run", "--cloud-url", "https://primary.example.org/v1", "--cloud-key", "primary-secret",
            "--cloud-fallback-url", "https://backup.example.org/v1|alt-model",
            "--prompt", "hi",
        ])
        cfg_bad = _build_config_from_args(args_bad)
        with self.assertRaises(ValueError):
            _build_cloud_client(args_bad, cfg_bad)

        # Cross-origin WITH dedicated ENV var -> primary and fallback keep distinct API keys!
        with mock.patch.dict(os.environ, {"BACKUP_TIER_KEY": "backup-only-secret"}, clear=False):
            args_ok = parser.parse_args([
                "run", "--cloud-url", "https://primary.example.org/v1", "--cloud-key", "primary-secret",
                "--cloud-fallback-url", "https://backup.example.org/v1|alt-model|BACKUP_TIER_KEY",
                "--cloud-fallback-url", "https://primary.example.org/v1|same-origin-model",
                "--prompt", "hi",
            ])
            cfg_ok = _build_config_from_args(args_ok)
            cascade = _build_cloud_client(args_ok, cfg_ok)
        self.assertIsInstance(cascade, CascadingCloudClient)
        assert isinstance(cascade, CascadingCloudClient)
        self.assertEqual(cascade.tiers[0][0]._headers()["Authorization"], "Bearer primary-secret")
        self.assertEqual(cascade.tiers[1][0]._headers()["Authorization"], "Bearer backup-only-secret")
        self.assertEqual(cascade.tiers[2][0]._headers()["Authorization"], "Bearer primary-secret")

    def test_full_source_auditing_75kb_file_and_no_sources_status(self) -> None:
        """A 75 KB file (<=100 KB total budget) is NOT sliced so audit coverage stays 100% and can return `clean`."""
        big_75k = "# Spec\n" + ("Line of specification context.\n" * 2400)
        self.assertGreater(len(big_75k), 65_000)
        self.assertLess(len(big_75k), 100_000)
        sliced, cov, full_cov = _budgeted_local_slices([(pathlib.Path("spec.md"), big_75k)], per_file_cap=60_000, total_budget=120_000)
        self.assertEqual(cov, 100.0)
        self.assertTrue(full_cov)
        self.assertEqual(sliced[0][1], big_75k)

        loc = _MockClient(responses=["VERDICT: CLEAN"], models=["arch-m", "crit-m"])
        cld = _MockClient(responses=["Complete accurate draft."])
        res = run_hybrid_pipeline(
            "Summarize spec.",
            [(pathlib.Path("spec.md"), big_75k)],
            HybridConfig(cloud_url="https://api.example.org/v1"),
            local_client=loc,
            cloud_client=cld,
        )
        self.assertEqual(res.verification_status, "clean")
        self.assertEqual(res.metrics["audit_coverage_pct"], 100.0)
        self.assertEqual(len(cld.calls), 1)  # Zero unnecessary Stage 5 heal!

        # No attached documents -> honest `no_sources` status (never falsely `clean`)
        loc_ns = _MockClient(responses=[], models=["arch-m", "crit-m"])
        cld_ns = _MockClient(responses=["Direct chat reply."])
        res_ns = run_hybrid_pipeline(
            "Answer general question.",
            [],
            HybridConfig(cloud_url="https://api.example.org/v1"),
            local_client=loc_ns,
            cloud_client=cld_ns,
        )
        self.assertEqual(res_ns.verification_status, "no_sources")
        self.assertEqual(res_ns.metrics["audit_coverage_pct"], 0.0)

    def test_hybrid_pipeline_precision_first_strict_verdict_heal_and_delta_unload(self) -> None:
        loc = _MockClient(
            responses=["Missed `REL-500` rollback.\nVERDICT: PATCH_REQUIRED"],
            pre_loaded={"sibling-warm-model"},
        )
        cld = _MockClient(responses=["Initial draft.", "Healed final draft with `REL-500` rollback."], label="cloud-primary")
        res = run_hybrid_pipeline(
            "Produce release checklist.",
            [(pathlib.Path("spec.md"), "Ticket `REL-500` requires rollback snapshot `snap-01`.")],
            HybridConfig(threshold_bytes=100_000, cloud_url="https://api.example.org/v1"),
            local_client=loc,
            cloud_client=cld,
        )
        self.assertEqual(res.routing_branch, "precision-first-direct")
        self.assertTrue(res.patch_required)
        self.assertEqual(res.verification_status, "healed")
        self.assertEqual(res.metrics["audit_coverage_pct"], 100.0)
        self.assertEqual(res.metrics["stage3_provider"], "cloud-primary")
        self.assertEqual(res.metrics["stage5_provider"], "cloud-primary")
        self.assertIn("REL-500", res.content)
        self.assertTrue(loc.unloaded)
        self.assertEqual(set(loc.unloaded_only or []), {"mock-architect", "mock-critic"})
        self.assertEqual(loc.unloaded_exclude, {"sibling-warm-model"})

    def test_pipeline_stage1_rag_always_cloud_bound_dry_run_and_best_effort_unload(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            pub_doc = root / "quantum_public.md"
            priv_doc = root / "quantum_private.md"
            pub_doc.write_text("# Public Quantum\nTicket `PQ-101` approved for release.\n", encoding="utf-8")
            priv_doc.write_text("# Private Quantum\nConfidential local-only notes `PQ-999`.\n", encoding="utf-8")

            db = root / "rag.sqlite3"
            embed_cli = _MockClient([], models=["muse-glimmer-1.5", "qwen4-35b-a3b", "bge-m3"])
            store = HybridVectorStore(db)
            store.index_paths([pub_doc], embed_cli, "bge-m3", prune_missing=False)
            store.index_paths([priv_doc], embed_cli, "bge-m3", local_only=True, prune_missing=False)

            cfg = HybridConfig(
                cloud_url="https://api.example.org/v1",
                rag_db_path=db,
                rag_query="quantum",
                rag_top_k=5,
            )

            dr_ok = dry_run_hybrid_pipeline("Summarize quantum release.", [], cfg, local_client=embed_cli)
            self.assertTrue(dr_ok.ok, f"Unexpected dry-run problems: {dr_ok.problems}")
            self.assertEqual(dr_ok.selected_embeddings, "bge-m3")
            self.assertEqual(dr_ok.rag_status["local_only_files"], 1)

            offline_loc = _MockClient([], models=[])
            dr_bad = dry_run_hybrid_pipeline("Summarize", [], cfg, local_client=offline_loc)
            self.assertFalse(dr_bad.ok)
            self.assertTrue(any("offline" in p.lower() for p in dr_bad.problems))

            # Even if enforce_privacy=False, Stage 1 RAG STILL enforces cloud_bound=True so sticky local_only docs never leak!
            cfg_no_priv = HybridConfig(
                cloud_url="https://api.example.org/v1",
                enforce_privacy=False,
                rag_db_path=db,
                rag_query="quantum",
                rag_top_k=5,
            )
            loc_run = _MockClient(
                responses=["VERDICT: CLEAN"],
                models=["muse-glimmer-1.5", "qwen4-35b-a3b", "bge-m3"],
                fail_unload=True,
            )
            cld_run = _MockClient(responses=["Public release mentions `PQ-101`."], label="tier-1")
            res = run_hybrid_pipeline("Summarize quantum release.", [], cfg_no_priv, local_client=loc_run, cloud_client=cld_run)
            self.assertEqual(res.verification_status, "clean")
            self.assertEqual(res.metrics["stage1_rag_hits"], 1)
            self.assertIn("vram_unload_error", res.metrics)
            # Full Stage 3 cloud prompt captured (not truncated!) -> verify PQ-101 present and PQ-999 absent
            self.assertEqual(len(cld_run.calls), 1)
            self.assertIn("PQ-101", cld_run.calls[0][1])
            self.assertNotIn("PQ-999", cld_run.calls[0][1])

    def test_heal_regression_guard_and_reverted_cli_exit_5(self) -> None:
        doc_zero = [(pathlib.Path("spec.md"), "Ticket `REL-500` DO NOT skip canary.")]
        all_pre, crit_pre = extract_gap_token_set("Include `REL-500` and DO NOT skip canary.", doc_zero)
        self.assertEqual(len(all_pre), 0)
        self.assertEqual(len(crit_pre), 0)

        # (a) Zero-gap draft -> heal drops REL-500 -> reverted + CLI exits 5
        loc1 = _MockClient(responses=["Formatting note.\nVERDICT: PATCH_REQUIRED"])
        cld1 = _MockClient(responses=["Include `REL-500` and DO NOT skip canary.", "Shortened summary without ID."])
        res1 = run_hybrid_pipeline(
            "Checklist", doc_zero, HybridConfig(cloud_url="https://api.example.org/v1"), local_client=loc1, cloud_client=cld1
        )
        self.assertEqual(res1.verification_status, "reverted")
        self.assertTrue(res1.metrics["heal_reverted"])
        self.assertIn("heal_error", res1.metrics)
        self.assertIn("REL-500", res1.content)

        # CLI must return exit 5 on `reverted` so automation knows patch was not applied!
        with tempfile.TemporaryDirectory() as td:
            src = pathlib.Path(td) / "spec.md"
            out = pathlib.Path(td) / "out.md"
            src.write_text("Ticket `REL-500`", encoding="utf-8")
            with mock.patch("hybrid_brigade.cli.run_hybrid_pipeline", return_value=res1):
                rc_rev = cli_main([
                    "run", "--cloud-url", "https://api.example.org/v1",
                    "--prompt", "Checklist", "--out", str(out), str(src),
                ])
            self.assertEqual(rc_rev, 5)

        # (b) Saturated draft -> heal drops extra critical ID -> reverted
        many = "\n".join(f"- Ticket `DEP-{100 + i}`" for i in range(40)) + "\n- Ticket `SEC-999` NEVER bypass RBAC.\n"
        doc_sat = [(pathlib.Path("big.md"), many)]
        loc2 = _MockClient(responses=["Add deps.\nVERDICT: PATCH_REQUIRED"])
        cld2 = _MockClient(responses=["Draft keeps `SEC-999` and NEVER bypass RBAC.", "Healed draft drops everything."])
        res2 = run_hybrid_pipeline(
            "Checklist", doc_sat, HybridConfig(cloud_url="https://api.example.org/v1"), local_client=loc2, cloud_client=cld2
        )
        self.assertEqual(res2.verification_status, "reverted")
        self.assertIn("SEC-999", res2.content)

        # (c) Empty refusal from heal -> reverted
        loc3 = _MockClient(responses=["Check.\nVERDICT: PATCH_REQUIRED"])
        cld3 = _MockClient(responses=["Valid Stage 3 draft with `REL-500`.", "   "])
        res3 = run_hybrid_pipeline(
            "Checklist", doc_zero, HybridConfig(cloud_url="https://api.example.org/v1"), local_client=loc3, cloud_client=cld3
        )
        self.assertEqual(res3.verification_status, "reverted")
        self.assertIn("Valid Stage 3 draft", res3.content)

    def test_rag_v4_whole_file_marker_sticky_dir_hash_transactional_rebuild_and_foreign_db(self) -> None:
        q_toks = _tokenize_lexical("go")
        self.assertGreater(_lexical_score("go", q_toks, "Build a Go service", "Runtime"), 0.0)
        self.assertEqual(_lexical_score("go", q_toks, "Google cloud telemetry", "Runtime"), 0.0)

        ranks = _compute_tied_ranks([(0, 0.5, 0.0), (1, 0.5, 0.0), (2, 0.2, 0.0)], 1)
        self.assertEqual((ranks[0], ranks[1], ranks[2]), (1, 1, 3))

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)

            # Foreign DB with generic `files` table (no meta.app='hybrid-brigade-rag') MUST be rejected untouched!
            foreign_db = root / "foreign.sqlite3"
            with contextlib.closing(sqlite3.connect(str(foreign_db))) as conn:
                conn.execute("CREATE TABLE files (id INTEGER PRIMARY KEY, name TEXT);")
                conn.execute("INSERT INTO files (name) VALUES ('important.doc');")
                conn.commit()
            with self.assertRaises(ValueError):
                HybridVectorStore(foreign_db)
            self.assertFalse(pathlib.Path(str(foreign_db) + "-wal").exists())
            with contextlib.closing(sqlite3.connect(str(foreign_db))) as conn:
                self.assertEqual(conn.execute("SELECT name FROM files").fetchone()[0], "important.doc")

            pub_dir = root / "pub"
            priv_dir = root / "priv_notes"
            copy_dir = root / "copied"
            pub_dir.mkdir()
            priv_dir.mkdir()
            copy_dir.mkdir()

            # Multi-chunk file with LOCAL_ONLY_MARKER ONLY in chunk 1, query target in chunk 3 -> ALL chunks tainted!
            marked_multi = pub_dir / "marked_multi.md"
            marked_multi.write_text(
                f"# Header {LOCAL_ONLY_MARKER}\n"
                + ("## Chunk 1 filler\n" + ("alpha " * 320) + "\n")
                + ("## Chunk 2 filler\n" + ("beta " * 320) + "\n")
                + "## Chunk 3 Target\nQuantum secret target PQ-MULTI-CHUNK-3.\n",
                encoding="utf-8",
            )
            f_pub = pub_dir / "crypto.md"
            f_pub.write_text("# Crypto\n## FIPS 203\nQuantum public ticket PQ-404.\n", encoding="utf-8")
            f_priv1 = priv_dir / "note1.md"
            f_priv1.write_text("# Private 1\nQuantum private dir memo 1.\n", encoding="utf-8")

            store = HybridVectorStore(root / "index.sqlite3")
            client = _MockClient([])

            # Index pub_dir WITHOUT --local-only: marked_multi MUST still be tainted across ALL chunks!
            store.index_paths([pub_dir], client, "bge-m3", local_only=False, prune_missing=False)
            hits_multi_cloud = store.search("quantum PQ-MULTI-CHUNK-3", client, "bge-m3", top_k=5, cloud_bound=True)
            self.assertTrue(all("marked_multi" not in h.path for h in hits_multi_cloud))
            hits_multi_local = store.search("quantum PQ-MULTI-CHUNK-3", client, "bge-m3", top_k=5, cloud_bound=False)
            self.assertTrue(any("marked_multi" in h.path and h.local_only for h in hits_multi_local))

            # Mark priv_dir sticky --local-only, then add a BRAND-NEW file to priv_dir AND copy f_priv1 to copy_dir
            store.index_paths([priv_dir], client, "bge-m3", local_only=True, prune_missing=False)
            f_priv2 = priv_dir / "note2_future.md"
            f_priv2.write_text("# Private 2\nQuantum future file added inside sticky dir.\n", encoding="utf-8")
            f_copied = copy_dir / "renamed_copy.md"
            f_copied.write_bytes(f_priv1.read_bytes())

            # Re-index WITHOUT --local-only: BOTH future dir file AND hash-identical copy stay local_only=1!
            store.index_paths([priv_dir, copy_dir], client, "bge-m3", local_only=False, prune_missing=False)
            cloud_hits = store.search("quantum private future memo", client, "bge-m3", top_k=10, cloud_bound=True)
            self.assertEqual([pathlib.Path(h.path).name for h in cloud_hits], ["crypto.md"])

            # Rebuild abort guard: failed embeddings or missing path MUST NOT wipe live DB!
            failing_client = _MockClient([], fail_embed=True)
            with self.assertRaises(RuntimeError):
                store.index_paths([pub_dir], failing_client, "other-embed-model", rebuild=True)
            with self.assertRaises(FileNotFoundError):
                store.index_paths([root / "does_not_exist"], client, "other-embed-model", rebuild=True)
            # Live index is 100% intact with original model!
            self.assertEqual(store.inspect()["embed_model"], "bge-m3")
            self.assertEqual(store.inspect()["files"], 5)

            # Successful transactional rebuild preserves sticky dirs/paths/hashes AND creates .bak!
            stats_reb = store.index_paths([pub_dir, priv_dir, copy_dir], client, "other-embed-model", rebuild=True)
            self.assertEqual(stats_reb["total_files"], 5)
            self.assertTrue((root / "index.sqlite3.bak").is_file())
            info = store.inspect()
            self.assertEqual(info["schema_version"], "4")
            self.assertEqual(info["embed_model"], "other-embed-model")
            self.assertEqual(info["local_only_files"], 4)
            hits_after_reb = store.search("quantum", client, "other-embed-model", top_k=10, cloud_bound=True)
            self.assertEqual([pathlib.Path(h.path).name for h in hits_after_reb], ["crypto.md"])

    def test_rag_residuals_pre_v4_cloud_refusal_and_existing_copy_hash_taint(self) -> None:
        """Regression tests for pre-v4 cloud-bound refusal and retroactive --local-only hash propagation."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            docs = root / "docs"
            moved = root / "moved"
            docs.mkdir()
            moved.mkdir()

            hr = docs / "hr.md"
            hr_copy = docs / "copy.md"
            pub = docs / "public.md"
            hr_bytes = b"# HR Record\nQuantum payroll discussion secret.\n"
            hr.write_bytes(hr_bytes)
            hr_copy.write_bytes(hr_bytes)
            pub.write_text("# Public\nQuantum roadmap note.\n", encoding="utf-8")

            db = root / "idx.sqlite3"
            store = HybridVectorStore(db)
            client = _MockClient([], models=["muse-glimmer-1.5", "qwen4-35b-a3b", "bge-m3"])

            # Scenario A: index docs/ (both hr.md and identical copy.md), then mark unchanged hr.md --local-only
            store.index_paths([docs], client, "bge-m3", local_only=False, prune_missing=False)
            store.index_paths([hr], client, "bge-m3", local_only=True, prune_missing=False)
            hits_a = store.search("quantum payroll", client, "bge-m3", top_k=10, cloud_bound=True)
            self.assertEqual([pathlib.Path(h.path).name for h in hits_a], ["public.md"])

            # Scenario B (isolated — no sibling copy): mark standalone solo.md --local-only, move & prune, re-index without flag
            solo = docs / "solo.md"
            solo_bytes = b"# Solo Secret\nQuantum isolated relocation memo.\n"
            solo.write_bytes(solo_bytes)
            store.index_paths([solo], client, "bge-m3", local_only=True, prune_missing=False)
            solo_moved = moved / "solo_relocated.md"
            solo_moved.write_bytes(solo_bytes)
            solo.unlink()
            store.index_paths([docs], client, "bge-m3", local_only=False, prune_missing=True)
            store.index_paths([solo_moved], client, "bge-m3", local_only=False, prune_missing=False)
            hits_b = store.search("quantum isolated relocation", client, "bge-m3", top_k=10, cloud_bound=True)
            self.assertEqual([pathlib.Path(h.path).name for h in hits_b], ["public.md"])

            # Scenario C: public file gains LOCAL_ONLY_MARKER and then embedding FAILS -> old chunks immediately tainted!
            pub.write_text(f"# Public {LOCAL_ONLY_MARKER}\nQuantum roadmap note updated.\n", encoding="utf-8")
            fail_cli = _MockClient([], fail_embed=True)
            st_fail = store.index_paths([pub], fail_cli, "bge-m3", local_only=False, prune_missing=False)
            self.assertEqual(len(st_fail["failed_files"]), 1)
            hits_c = store.search("quantum roadmap", client, "bge-m3", top_k=10, cloud_bound=True)
            self.assertEqual(hits_c, [])

            # Scenario D: aborted --rebuild MUST flush newly discovered privacy flags back to live DB (marker & --local-only)
            reb_dir = root / "reb_case"
            reb_dir.mkdir()
            f_mark = reb_dir / "will_mark.md"
            f_flag = reb_dir / "will_flag.md"
            f_mark.write_text("# Public Mark\nQuantum rebuild marker test.\n", encoding="utf-8")
            f_flag.write_text("# Public Flag\nQuantum rebuild flag test.\n", encoding="utf-8")
            reb_db = root / "reb.sqlite3"
            reb_store = HybridVectorStore(reb_db)
            reb_store.index_paths([reb_dir], client, "bge-m3", local_only=False, prune_missing=False)
            self.assertEqual(reb_store.inspect()["files"], 2)

            # D1: add LOCAL_ONLY_MARKER then abort rebuild on embedding outage -> live content intact, cloud_bound excludes f_mark
            f_mark.write_text(f"# Marked {LOCAL_ONLY_MARKER}\nQuantum rebuild marker test.\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "privacy flags saved"):
                reb_store.index_paths([f_mark], fail_cli, "other-embed", local_only=False, rebuild=True)
            self.assertEqual(reb_store.inspect()["files"], 2)
            self.assertEqual(reb_store.inspect()["embed_model"], "bge-m3")
            hits_d1 = reb_store.search("quantum rebuild marker", client, "bge-m3", top_k=10, cloud_bound=True)
            self.assertEqual([pathlib.Path(h.path).name for h in hits_d1], ["will_flag.md"])

            # D2: pass --local-only (no marker) then abort rebuild -> live content intact, cloud_bound now returns []
            with self.assertRaisesRegex(RuntimeError, "privacy flags saved"):
                reb_store.index_paths([f_flag], fail_cli, "other-embed", local_only=True, rebuild=True)
            self.assertEqual(reb_store.inspect()["files"], 2)
            self.assertEqual(reb_store.inspect()["embed_model"], "bge-m3")
            self.assertEqual(reb_store.search("quantum rebuild flag", client, "bge-m3", top_k=10, cloud_bound=True), [])

            # Pre-v4 refusal: downgrade DB schema to v3 and drop v4 sticky tables -> dry-run fails & pipeline refuses with 0 cloud calls!
            with contextlib.closing(sqlite3.connect(str(db))) as conn:
                conn.execute("UPDATE meta SET value = '3' WHERE key = 'schema_version';")
                conn.execute("DROP TABLE sticky_local_dirs;")
                conn.execute("DROP TABLE sticky_local_hashes;")
                conn.commit()

            cfg = HybridConfig(
                cloud_url="https://api.example.org/v1",
                rag_db_path=db,
                rag_query="quantum",
                rag_top_k=5,
            )
            dr = dry_run_hybrid_pipeline("Check", [], cfg, local_client=client)
            self.assertFalse(dr.ok)
            self.assertTrue(any("whole-file privacy scanning" in p for p in dr.problems))

            cld = _MockClient(["should never execute"])
            with self.assertRaisesRegex(ValueError, "whole-file privacy scanning"):
                run_hybrid_pipeline("Check", [], cfg, local_client=client, cloud_client=cld)
            self.assertEqual(cld.calls, [])

    def test_locked_output_file_preserves_tmp_and_exits_2_not_4(self) -> None:
        """Locked destination on Windows must preserve `.tmp` paid output and exit 2 (I/O error), never 4 (BLOCKED)."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            src = root / "in.md"
            dest = root / "locked.md"
            src.write_text("Clean input.", encoding="utf-8")

            with mock.patch("os.replace", side_effect=PermissionError("WinError 32: locked")), mock.patch("time.sleep"):
                with self.assertRaises(OSError) as ctx:
                    _atomic_write_text(dest, "Paid content\n")
            self.assertIn("preserved at:", str(ctx.exception))
            tmps = list(root.glob(".locked.md.*.tmp"))
            self.assertEqual(len(tmps), 1)
            self.assertEqual(tmps[0].read_text(encoding="utf-8"), "Paid content\n")

            # Through CLI main(): locked output exits 2 (ERROR), NOT 4 (BLOCKED)!
            res_ok = run_hybrid_pipeline(
                "Task",
                [(src, "Clean input.")],
                HybridConfig(cloud_url="https://api.example.org/v1"),
                local_client=_MockClient(["VERDICT: CLEAN"]),
                cloud_client=_MockClient(["Paid result"]),
            )
            with (
                mock.patch("hybrid_brigade.cli.run_hybrid_pipeline", return_value=res_ok),
                mock.patch("os.replace", side_effect=PermissionError("WinError 32: locked")),
                mock.patch("time.sleep"),
            ):
                rc = cli_main([
                    "run", "--cloud-url", "https://api.example.org/v1",
                    "--prompt", "Task", "--out", str(dest), str(src),
                ])
            self.assertEqual(rc, 2)

    def test_cli_doctor_rag_status_dry_run_and_failed_file_exit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            doc = root / "spec.md"
            doc.write_text("# Spec\nQuantum release note.\n", encoding="utf-8")
            db = root / "idx.sqlite3"

            bad_embed = _MockClient([], fail_embed=True)
            with mock.patch("hybrid_brigade.cli.OpenAICompatClient", return_value=bad_embed):
                rc_fail = cli_main(["rag-index", "--db", str(db), "--local-only", str(doc)])
            self.assertEqual(rc_fail, 1)

            ok_embed = _MockClient([])
            with mock.patch("hybrid_brigade.cli.OpenAICompatClient", return_value=ok_embed):
                rc_ok = cli_main(["rag-index", "--db", str(db), str(doc)])
            self.assertEqual(rc_ok, 0)

            buf_status = io.StringIO()
            with mock.patch("sys.stdout", buf_status):
                rc_st = cli_main(["rag-status", "--db", str(db)])
            self.assertEqual(rc_st, 0)
            st_json = json.loads(buf_status.getvalue())
            self.assertEqual(st_json["local_only_files"], 1)

            buf_search = io.StringIO()
            with mock.patch("hybrid_brigade.cli.OpenAICompatClient", return_value=ok_embed), mock.patch("sys.stdout", buf_search):
                rc_sr = cli_main(["rag-search", "--db", str(db), "--query", "quantum", "--cloud-bound"])
            self.assertEqual(rc_sr, 0)
            self.assertEqual(buf_search.getvalue().strip(), "")

            buf_doc = io.StringIO()
            with mock.patch("hybrid_brigade.cli.OpenAICompatClient", return_value=ok_embed), mock.patch("sys.stdout", buf_doc):
                rc_doc = cli_main(["doctor", "--db", str(db), "--cloud-url", "https://api.example.org/v1"])
            self.assertEqual(rc_doc, 0)
            doc_json = json.loads(buf_doc.getvalue())
            self.assertTrue(doc_json["ok"])
            self.assertTrue(doc_json["cloud_configured"])

            buf_dry = io.StringIO()
            with mock.patch("hybrid_brigade.pipeline.OpenAICompatClient", return_value=ok_embed), mock.patch("sys.stdout", buf_dry):
                rc_dry = cli_main([
                    "run", "--dry-run", "--cloud-url", "https://api.example.org/v1",
                    "--rag-db", str(db), "--rag-query", "quantum", "--prompt", "Check", str(doc),
                ])
            self.assertEqual(rc_dry, 0)
            self.assertTrue(json.loads(buf_dry.getvalue())["ok"])

    def test_multiturn_proxy_extraction_and_ipv6_host_parser(self) -> None:
        self.assertEqual(_parse_host_header("[::1]:8787"), "[::1]")
        self.assertEqual(_parse_host_header("api.example.org:8787"), "api.example.org")

        msgs = [
            {"role": "system", "content": "Be exact."},
            {"role": "assistant", "content": "A" * 4500},
            {"role": "user", "content": "U" * 4500},
        ]
        prompt, docs = _extract_prompt_and_docs(msgs)
        self.assertEqual(len(docs), 2)
        self.assertEqual(docs[0][0].name, "context_1_assistant.md")
        self.assertTrue(docs[0][1].startswith("[assistant]:"))
        self.assertEqual(docs[1][0].name, "user_context_2.md")
        self.assertIn("`user_context_2.md`", prompt)

    def test_proxy_streaming_security_wildcard_auth_and_verification_headers(self) -> None:
        with self.assertRaises(ValueError):
            create_proxy_server("0.0.0.0", 0, HybridConfig())

        loc_lan = _MockClient(responses=["VERDICT: CLEAN"])
        cld_lan = _MockClient(responses=["LAN reply."])
        srv_lan = create_proxy_server(
            "0.0.0.0", 0, HybridConfig(cloud_url="https://api.example.org/v1"),
            local_client=loc_lan, cloud_client=cld_lan, auth_token="secret-lan-tok",
            allowed_hosts=["api.internal.example"],
        )
        lan_port = srv_lan.server_address[1]
        t_lan = threading.Thread(target=srv_lan.serve_forever, daemon=True)
        t_lan.start()
        try:
            lan_ok = urllib.request.Request(
                f"http://127.0.0.1:{lan_port}/health",
                headers={"Host": f"api.internal.example:{lan_port}", "Authorization": "Bearer secret-lan-tok"},
                method="GET",
            )
            with urllib.request.urlopen(lan_ok, timeout=5) as r:
                self.assertEqual(r.status, 200)

            lan_bad_host = urllib.request.Request(
                f"http://127.0.0.1:{lan_port}/health",
                headers={"Host": f"evil.example:{lan_port}", "Authorization": "Bearer secret-lan-tok"},
                method="GET",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_h:
                urllib.request.urlopen(lan_bad_host, timeout=5)
            self.assertEqual(ctx_h.exception.code, 403)

            lan_bad_tok = urllib.request.Request(
                f"http://127.0.0.1:{lan_port}/health",
                headers={"Host": f"api.internal.example:{lan_port}", "Authorization": "Bearer wrong-tok"},
                method="GET",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_t:
                urllib.request.urlopen(lan_bad_tok, timeout=5)
            self.assertEqual(ctx_t.exception.code, 401)
        finally:
            srv_lan.shutdown()
            srv_lan.server_close()

        # Loopback server: 404 unknown model, 403 Origin, `no_sources` on doc-less prompt, `clean` with doc, SSE, upstream 401 -> 502
        loc = _MockClient(responses=["VERDICT: CLEAN"])
        cld = _MockClient(responses=["Doc-less reply.", "Verified doc reply.", "Streamed proxy reply."])
        srv = create_proxy_server(
            "127.0.0.1", 0, HybridConfig(cloud_url="https://api.example.org/v1"),
            local_client=loc, cloud_client=cld,
        )
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            bad_model_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({"model": "hybrid-typo", "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx404:
                urllib.request.urlopen(bad_model_req, timeout=5)
            self.assertEqual(ctx404.exception.code, 404)

            cors_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/health",
                headers={"Origin": "https://evil.example.org"},
                method="GET",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx403:
                urllib.request.urlopen(cors_req, timeout=5)
            self.assertEqual(ctx403.exception.code, 403)

            # Doc-less prompt -> `no_sources` (never falsely `clean`)
            nosrc_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({
                    "model": "hybrid-brigade-auto",
                    "messages": [{"role": "user", "content": "Summarize system health."}],
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(nosrc_req, timeout=5) as r:
                self.assertEqual(r.headers.get("X-Hybrid-Verification-Status"), "no_sources")
                comp0 = json.loads(r.read().decode("utf-8"))
            self.assertEqual(comp0["choices"][0]["message"]["content"], "Doc-less reply.")

            # Prompt with attached >4000-char source context -> audited -> `clean`
            doc_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({
                    "model": "hybrid-brigade-auto",
                    "messages": [
                        {"role": "user", "content": "SPEC: " + ("source details " * 320)},
                        {"role": "user", "content": "Summarize attached spec."},
                    ],
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(doc_req, timeout=5) as r:
                self.assertEqual(r.headers.get("X-Hybrid-Verification-Status"), "clean")
                comp1 = json.loads(r.read().decode("utf-8"))
            self.assertEqual(comp1["choices"][0]["message"]["content"], "Verified doc reply.")

            sse_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({
                    "model": "hybrid-brigade-auto",
                    "stream": True,
                    "messages": [{"role": "user", "content": "Stream answer."}],
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(sse_req, timeout=5) as r:
                self.assertIn("text/event-stream", r.headers.get("Content-Type", ""))
                self.assertEqual(r.headers.get("X-Hybrid-Verification-Status"), "no_sources")
                sse_body = r.read().decode("utf-8")
            self.assertIn("Streamed proxy reply.", sse_body)
            self.assertIn("data: [DONE]", sse_body)
        finally:
            srv.shutdown()
            srv.server_close()

        # Upstream 401 maps to 502 (never looks like proxy Bearer auth error)
        srv_up401 = create_proxy_server(
            "127.0.0.1", 0, HybridConfig(cloud_url="https://api.example.org/v1"),
            local_client=_MockClient([]), cloud_client=_MockClient([], fail_chat_status=401),
        )
        p401 = srv_up401.server_address[1]
        t401 = threading.Thread(target=srv_up401.serve_forever, daemon=True)
        t401.start()
        try:
            req401 = urllib.request.Request(
                f"http://127.0.0.1:{p401}/v1/chat/completions",
                data=json.dumps({"model": "hybrid-brigade-auto", "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx502:
                urllib.request.urlopen(req401, timeout=5)
            self.assertEqual(ctx502.exception.code, 502)
        finally:
            srv_up401.shutdown()
            srv_up401.server_close()

        # Critic failure -> `patch_required=True` + `verification_status="unverified"` -> CLI exits 5
        loc_fail = _MockClient([], fail_chat=True)
        cld2 = _MockClient(responses=["Paid draft saved cleanly."])
        res = run_hybrid_pipeline(
            "Draft plan",
            [(pathlib.Path("a.md"), "Some context")],
            HybridConfig(cloud_url="https://api.example.org/v1"),
            local_client=loc_fail,
            cloud_client=cld2,
        )
        self.assertEqual(res.content, "Paid draft saved cleanly.")
        self.assertTrue(res.patch_required)
        self.assertEqual(res.verification_status, "unverified")
        self.assertEqual(res.metrics["critic_status"], "unverified")

        with tempfile.TemporaryDirectory() as td:
            src = pathlib.Path(td) / "a.md"
            out = pathlib.Path(td) / "out.md"
            src.write_text("Some context", encoding="utf-8")
            with mock.patch("hybrid_brigade.cli.run_hybrid_pipeline", return_value=res):
                rc = cli_main([
                    "run", "--cloud-url", "https://api.example.org/v1",
                    "--prompt", "Draft plan", "--out", str(out), str(src),
                ])
            self.assertEqual(rc, 5)
            self.assertEqual(out.read_text(encoding="utf-8").strip(), "Paid draft saved cleanly.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
