#!/usr/bin/env python3
"""Unit, proxy (streaming & security), RAG, compiler, and generic leak-gate tests for `hybrid-brigade`."""
from __future__ import annotations

import json
import os
import pathlib
import re
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from hybrid_brigade import __version__
from hybrid_brigade.cli import main as cli_main
from hybrid_brigade.compiler import (
    compute_anchor_coverage_gaps,
    extract_gap_token_set,
    extract_verbatim_anchors,
    ground_critic_citations,
    guard_path_for_cloud,
    guard_text_for_cloud,
    slice_file_for_local,
)
from hybrid_brigade.pipeline import HybridConfig, run_hybrid_pipeline
from hybrid_brigade.proxy import _extract_prompt_and_docs, create_proxy_server
from hybrid_brigade.rag import HybridVectorStore
from hybrid_brigade.router import OpenAICompatClient


class _MockClient(OpenAICompatClient):
    def __init__(
        self,
        responses: list[str],
        models: list[str] | None = None,
        fail_chat: bool = False,
        pre_loaded: set[str] | None = None,
    ) -> None:
        super().__init__("http://mock.local")
        self._responses = list(responses)
        self._models = models or ["mock-architect", "mock-critic", "bge-m3"]
        self.fail_chat = fail_chat
        self._pre_loaded = set(pre_loaded) if pre_loaded is not None else set()
        self.calls: list[tuple[str, str]] = []
        self.unloaded = False
        self.unloaded_only: list[str] | None = None
        self.unloaded_exclude: set[str] | None = None

    def model_ids(self) -> list[str]:
        return list(self._models)

    def snapshot_loaded(self) -> set[str] | None:
        return set(self._pre_loaded)

    def unload_models(self, *, only_models=None, exclude=None):
        self.unloaded = True
        self.unloaded_only = list(only_models) if only_models is not None else None
        self.unloaded_exclude = set(exclude) if exclude is not None else None
        return []

    def chat(self, model, messages, **kwargs):
        if self.fail_chat:
            raise RuntimeError("Simulated critic failure")
        self.calls.append((model, str(messages[-1].get("content", ""))[:120]))
        text = self._responses.pop(0) if self._responses else "VERDICT: CLEAN"
        return text, model, {}

    def embeddings(self, model, texts, **kwargs):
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
    def test_version(self) -> None:
        self.assertEqual(__version__, "1.0.0")

    def test_zero_private_leaks_across_portfolio_repo(self) -> None:
        """Generic public leak gate across ALL files (including tests): blocks CGNAT IPs, local user paths, non-RFC2606 emails.

        CI or maintainers may optionally supply `HYBRID_DENYLIST_REGEX` externally without storing private terms in git.
        """
        generic_patterns = [
            ("RFC 6598 CGNAT IP", re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")),
            ("Local Windows Drive path", re.compile(r"[A-Za-z]:\\(?:My Drive|Users\\)", re.IGNORECASE)),
            ("Non-example email", re.compile(r"\b[A-Za-z0-9._%+-]+@(?!example\.(?:org|com|net)\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
        ]
        ext_pat = os.environ.get("HYBRID_DENYLIST_REGEX", "").strip()
        if ext_pat:
            generic_patterns.append(("External denylist", re.compile(ext_pat, re.IGNORECASE)))

        skip_parts = frozenset({"__pycache__", ".git", ".venv", "venv", ".pytest_cache", "dist", "build"})
        for fp in REPO_ROOT.rglob("*"):
            if not fp.is_file() or any(part in skip_parts or part.endswith(".egg-info") for part in fp.parts):
                continue
            txt = fp.read_text(encoding="utf-8", errors="replace")
            for label, pat in generic_patterns:
                m = pat.search(txt)
                self.assertIsNone(m, f"PRIVACY LEAK ({label}) in {fp.relative_to(REPO_ROOT)}: matched `{m.group(0) if m else ''}`")

    def test_privacy_firewall_blocks_paths_and_secrets_p0_1(self) -> None:
        with self.assertRaises(PermissionError):
            guard_text_for_cloud("SSN: " + "-".join(("123", "45", "6789")))
        with self.assertRaises(PermissionError):
            guard_text_for_cloud("AWS=" + "AKIA" + "IOSFODNN7EXAMPLE")
        with self.assertRaises(PermissionError):
            guard_text_for_cloud("-----BEGIN " + "PGP PRIVATE KEY BLOCK-----\nabc")
        with self.assertRaises(PermissionError):
            guard_path_for_cloud(pathlib.Path("secrets/plan.md"))

        loc = _MockClient([])
        cld = _MockClient(["should never run"])
        with self.assertRaises(PermissionError):
            run_hybrid_pipeline(
                "Summarize",
                [(pathlib.Path("secrets/plan.md"), "Clean text inside secret dir")],
                HybridConfig(cloud_url="https://api.example.org/v1"),
                local_client=loc,
                cloud_client=cld,
            )
        self.assertEqual(cld.calls, [])

    def test_full_doc_buried_middle_id_and_grounder_p0_2(self) -> None:
        pad = "".join(f"export function f{i}(x: number) {{ return x + {i}; }}\n" for i in range(700))
        ts_code = pad + "export const CRITICAL = 'POST-08'; // DO NOT skip validation\n" + pad
        self.assertGreater(len(ts_code), 65_000)

        anchors = extract_verbatim_anchors([(pathlib.Path("selftest.ts"), ts_code)])
        self.assertIn("POST-08", anchors)

        diff = compute_anchor_coverage_gaps("Generic summary.", [(pathlib.Path("selftest.ts"), ts_code)])
        self.assertIn("POST-08", diff)
        self.assertIn("DO NOT skip validation", diff)

        grounded = ground_critic_citations("Check `POST-08` and `ghost_file.yaml`.", [(pathlib.Path("selftest.ts"), ts_code)])
        self.assertIn("POST-08", grounded)
        self.assertIn("exact artifact not found", grounded)

    def test_anchor_budget_fairness_and_omitted_count_p1_7(self) -> None:
        """P1-7 regression: oversized anchors in File 1 must not starve File 2, and omitted items are counted."""
        f1 = "\n".join(f"- Ticket `REL-{100 + i}` DO NOT bypass gate {i} " + ("x" * 220) for i in range(15))
        f2 = "- Ticket `SEC-999` NEVER disable audit logging.\n"
        anchors = extract_verbatim_anchors([(pathlib.Path("file1.md"), f1), (pathlib.Path("file2.md"), f2)], max_chars=1800)
        self.assertIn("file1.md", anchors)
        self.assertIn("file2.md", anchors)
        self.assertIn("SEC-999", anchors)
        self.assertIn("additional anchors omitted by budget", anchors)

    def test_router_retry_preserves_none_reasoning_effort(self) -> None:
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
        with mock.patch("hybrid_brigade.router._NO_REDIRECT_OPENER.open", side_effect=_fake_open):
            out, _, _ = client.chat("gpt-4.1", [{"role": "user", "content": "hi"}], reasoning_effort=None)
        self.assertEqual(out, "complete")
        self.assertNotIn("reasoning_effort", seen_payloads[0])
        self.assertNotIn("reasoning_effort", seen_payloads[1])

    def test_hybrid_pipeline_precision_first_strict_verdict_heal_and_delta_unload_p1_4(self) -> None:
        loc = _MockClient(
            responses=["Missed `REL-500` rollback.\nVERDICT: PATCH_REQUIRED"],
            pre_loaded={"sibling-warm-model"},
        )
        cld = _MockClient(responses=["Initial draft.", "Healed final draft with `REL-500` rollback."])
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
        self.assertIn("REL-500", res.content)
        # P1-4: unload passes strictly `only_models` used this run and excludes pre-loaded sibling models
        self.assertTrue(loc.unloaded)
        self.assertEqual(loc.unloaded_only, ["mock-architect"])
        self.assertEqual(loc.unloaded_exclude, {"sibling-warm-model"})

    def test_heal_regression_guard_zero_gap_saturated_and_refusal_p1_1(self) -> None:
        """P1-1 regression: uncapped `extract_gap_token_set` reverts heals that drop anchors on zero-gap, saturated, or empty drafts."""
        # (a) Zero-gap draft -> heal drops REL-500 -> MUST revert!
        doc_zero = [(pathlib.Path("spec.md"), "Ticket `REL-500` DO NOT skip canary.")]
        all_pre, crit_pre = extract_gap_token_set("Include `REL-500` and DO NOT skip canary.", doc_zero)
        self.assertEqual(len(all_pre), 0)
        self.assertEqual(len(crit_pre), 0)

        loc1 = _MockClient(responses=["Formatting note.\nVERDICT: PATCH_REQUIRED"])
        cld1 = _MockClient(responses=["Include `REL-500` and DO NOT skip canary.", "Shortened summary without ID."])
        res1 = run_hybrid_pipeline(
            "Checklist", doc_zero, HybridConfig(cloud_url="https://api.example.org/v1"), local_client=loc1, cloud_client=cld1
        )
        self.assertEqual(res1.verification_status, "reverted")
        self.assertTrue(res1.metrics["heal_reverted"])
        self.assertIn("REL-500", res1.content)

        # (b) Saturated draft (many missing IDs) -> heal drops an extra critical ID `SEC-999` -> MUST revert!
        many = "\n".join(f"- Ticket `DEP-{100 + i}`" for i in range(40)) + "\n- Ticket `SEC-999` NEVER bypass RBAC.\n"
        doc_sat = [(pathlib.Path("big.md"), many)]
        loc2 = _MockClient(responses=["Add deps.\nVERDICT: PATCH_REQUIRED"])
        cld2 = _MockClient(responses=["Draft keeps `SEC-999` and NEVER bypass RBAC.", "Healed draft drops everything."])
        res2 = run_hybrid_pipeline(
            "Checklist", doc_sat, HybridConfig(cloud_url="https://api.example.org/v1"), local_client=loc2, cloud_client=cld2
        )
        self.assertEqual(res2.verification_status, "reverted")
        self.assertIn("SEC-999", res2.content)

        # (c) Empty refusal from heal -> MUST revert to Stage 3 draft!
        loc3 = _MockClient(responses=["Check.\nVERDICT: PATCH_REQUIRED"])
        cld3 = _MockClient(responses=["Valid Stage 3 draft with `REL-500`.", "   "])
        res3 = run_hybrid_pipeline(
            "Checklist", doc_zero, HybridConfig(cloud_url="https://api.example.org/v1"), local_client=loc3, cloud_client=cld3
        )
        self.assertEqual(res3.verification_status, "reverted")
        self.assertIn("Valid Stage 3 draft", res3.content)

    def test_hybrid_vector_store_rrf_non_destructive_rebuild_and_scoped_prune_p1_5(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            dir_a = root / "a"
            dir_b = root / "b"
            dir_a.mkdir()
            dir_b.mkdir()
            f1 = dir_a / "crypto.md"
            f2 = dir_a / "billing.md"
            f3 = dir_b / "other.md"
            f1.write_text("# Crypto\n## FIPS 203\nQuantum post-quantum ticket PQ-404.\n", encoding="utf-8")
            f2.write_text("# Billing\n## Invoices\nBilling test mode must stay enabled.\n", encoding="utf-8")
            f3.write_text("# Rollback\n## Snapshots\nRollback snapshot plan.\n", encoding="utf-8")

            store = HybridVectorStore(root / "index.sqlite3")
            client = _MockClient([])
            stats1 = store.index_paths([dir_a, dir_b], client, "bge-m3")
            self.assertEqual(stats1["indexed_files"], 3)
            stats2 = store.index_paths([dir_a, dir_b], client, "bge-m3")
            self.assertEqual(stats2["skipped_unchanged"], 3)
            hits = store.search("quantum PQ-404", client, "bge-m3", top_k=2)
            self.assertEqual(pathlib.Path(hits[0].path).name, "crypto.md")

            # Deleting f2 inside indexed root `dir_a` prunes f2, while `f3` in unrequested `dir_b` is untouched
            f2.unlink()
            stats3 = store.index_paths([dir_a], client, "bge-m3")
            self.assertEqual(stats3["pruned_deleted"], 1)
            self.assertEqual(stats3["total_files"], 2)

            # P1-5: model mismatch refuses destructive overwrite unless `rebuild=True`
            with self.assertRaises(ValueError):
                store.index_paths([dir_a], client, "other-embed-model")
            with self.assertRaises(ValueError):
                store.search("quantum", client, "other-embed-model")

            # P1-5: explicit `rebuild=True` succeeds atomically via temp DB swap
            stats_rebuilt = store.index_paths([dir_a], client, "other-embed-model", rebuild=True)
            self.assertEqual(stats_rebuilt["total_files"], 1)
            hits_new = store.search("quantum PQ-404", client, "other-embed-model", top_k=2)
            self.assertEqual(pathlib.Path(hits_new[0].path).name, "crypto.md")

    def test_multiturn_proxy_extraction_doc_naming_p1_6(self) -> None:
        """P1-6 regression: earlier large assistant turn + large final user turn preserve role labels & exact doc name."""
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

    def test_proxy_streaming_security_wildcard_auth_and_verification_headers_p1_2_p1_3(self) -> None:
        # Non-loopback bind without auth token MUST fail
        with self.assertRaises(ValueError):
            create_proxy_server("0.0.0.0", 0, HybridConfig())

        # P1-3: Non-loopback wildcard bind WITH Bearer token succeeds and accepts non-loopback Host + rejects bad/non-ASCII token cleanly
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
            # Allowed LAN Host + valid token -> 200
            lan_ok = urllib.request.Request(
                f"http://127.0.0.1:{lan_port}/health",
                headers={"Host": f"api.internal.example:{lan_port}", "Authorization": "Bearer secret-lan-tok"},
                method="GET",
            )
            with urllib.request.urlopen(lan_ok, timeout=5) as r:
                self.assertEqual(r.status, 200)

            # Disallowed Host -> 403
            lan_bad_host = urllib.request.Request(
                f"http://127.0.0.1:{lan_port}/health",
                headers={"Host": f"evil.example:{lan_port}", "Authorization": "Bearer secret-lan-tok"},
                method="GET",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_h:
                urllib.request.urlopen(lan_bad_host, timeout=5)
            self.assertEqual(ctx_h.exception.code, 403)

            # Missing/wrong token -> 401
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

        # Loopback server: 404 unknown model, 403 Origin, 200 JSON + X-Hybrid-Verification-Status, 200 SSE + header
        loc = _MockClient(responses=["VERDICT: CLEAN", "VERDICT: CLEAN"])
        cld = _MockClient(responses=["Proxy synthesized answer.", "Streamed proxy reply."])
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

            ok_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({
                    "model": "hybrid-brigade-auto",
                    "messages": [{"role": "user", "content": "Summarize system health."}],
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(ok_req, timeout=5) as r:
                self.assertEqual(r.headers.get("X-Hybrid-Verification-Status"), "clean")
                comp = json.loads(r.read().decode("utf-8"))
            self.assertEqual(comp["choices"][0]["message"]["content"], "Proxy synthesized answer.")
            self.assertEqual(comp["x_hybrid_metrics"]["verification_status"], "clean")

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
                self.assertEqual(r.headers.get("X-Hybrid-Verification-Status"), "clean")
                sse_body = r.read().decode("utf-8")
            self.assertIn("Streamed proxy reply.", sse_body)
            self.assertIn("data: [DONE]", sse_body)
        finally:
            srv.shutdown()
            srv.server_close()

        # P1-2: Critic failure sets `patch_required=True` + `verification_status="unverified"`, and CLI exits 5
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
