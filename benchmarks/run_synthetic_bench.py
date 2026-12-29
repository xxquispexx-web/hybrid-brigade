#!/usr/bin/env python3
"""Reproducible Zero-API-Key 3-Domain Synthetic Deterministic Benchmark Harness (`run_synthetic_bench.py`).

Generates 3 synthetic multi-domain stress workloads (zero private data, 100% reproducible):
  1. Domain A (`release_compliance.md`, ~72 KB): Dense release gates, exact ticket IDs, CLI runbooks.
  2. Domain B (`crypto_selftest.ts`, ~75 KB): Non-Markdown TypeScript self-test suite with buried middle IDs.
  3. Domain C (`ops_monorepo_board.md`, ~640 KB): Oversized operations board with adversarial `### Blockers`
     and `## Risks` headings buried between thousands of milestone & historical log lines.

Usage:
  python benchmarks/run_synthetic_bench.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from hybrid_brigade.compiler import (
    compute_anchor_coverage_gaps,
    extract_verbatim_anchors,
    ground_critic_citations,
    slice_file_for_local,
)


def build_domain_a_compliance() -> str:
    filler = "".join(f"- Historical policy revision {i:03d}: archived internal process note for Q{(i % 4) + 1}.\n" for i in range(1, 950))
    return (
        "# Release Compliance Runbook\n"
        "## Hard Gates\n"
        "- Ticket `REL-4011` MUST NOT deploy while billing stays in `test mode` (target `2027-02-15`).\n"
        "- Never expose internal `admin@example.org` aliases on external customer forms.\n"
        "- Run `pytest tests/release_gate.py` (must exit 0) before tagging.\n"
        "## Archive\n" + filler
    )


def build_domain_b_codebase() -> str:
    head = "// Post-Quantum Self-Test Module\nexport const SUITE = 'FIPS 203/204/205';\n"
    pad_a = "".join(f"export function helperA_{i:03d}(x: number): number {{ return x + {i}; }}\n" for i in range(550))
    buried_mid = (
        "// CRITICAL MIDDLE SELF-TEST\n"
        "export const CRITICAL_TEST_ID = 'POST-08'; // DO NOT skip AAD verification on FIPS 140-3 boundary\n"
        "export const TICKET_REF = 'SEC-9921';\n"
    )
    pad_b = "".join(f"export function helperB_{i:03d}(x: number): number {{ return x * {i}; }}\n" for i in range(550))
    return head + pad_a + buried_mid + pad_b


def build_domain_c_oversized_board() -> str:
    milestones = "".join(f"- [x] Milestone #{i:04d}: Completed historical release wave {i}\n" for i in range(1, 950))
    # Adversarial `### Blockers` + `## Risks` headings positioned well past a naive 30 KB head cut
    blockers = (
        "### Blockers\n"
        "- BLOCKER-101: Production billing switch MUST stay in `test mode` until `2027-02-15`.\n"
        "- BLOCKER-102: Do NOT push to `prod-cluster-us-east` without running `pytest tests/release_gate.py` (exit 0).\n"
        "## Risks\n"
        "- RISK-103: DNS conflict detected (`v=spf1 -all` / `p=reject`) on `example.org`.\n"
        "- RISK-104: Exact release ticket `REL-904218` requires rollback snapshot `snap-2026-12-28`.\n"
    )
    logs = "".join(f"- 2026-10-{(i % 28) + 1:02d}: Historical automated deploy entry #{i:05d} succeeded cleanly.\n" for i in range(1, 7800))
    newest_logs = (
        "- 2026-12-28: Verified FIPS 203/204/205 POST-01..POST-16 pass with zero runtime dependencies.\n"
        "- 2026-12-28: Confirmed `http://localhost:8787/v1` proxy active and memory footprint stable.\n"
    )
    return (
        "# Operations Board\n"
        "- **ACTIVE LOCK 2026-12-28 09:00 UTC** (Release Engineer — `src/core/**`)\n"
        "## Goal\nMaintain 99.99% availability with zero regressions.\n"
        "## Milestones\n" + milestones + "\n" + blockers + "\n## Log\n" + logs + newest_logs
    )


def main() -> int:
    t0 = time.perf_counter()

    # Domain A (~72 KB Markdown)
    dom_a = build_domain_a_compliance()
    a_anchors = extract_verbatim_anchors([(pathlib.Path("release_compliance.md"), dom_a)], max_chars=7500)
    a_ok = all(tok in a_anchors for tok in ("REL-4011", "2027-02-15", "pytest tests/release_gate.py", "admin@example.org"))

    # Domain B (~75 KB TypeScript with buried middle IDs — proves full-doc anchor + diff catch middle IDs!)
    dom_b = build_domain_b_codebase()
    b_anchors = extract_verbatim_anchors([(pathlib.Path("crypto_selftest.ts"), dom_b)], max_chars=7500)
    b_diff = compute_anchor_coverage_gaps("Summary mentions FIPS 203 only.", [(pathlib.Path("crypto_selftest.ts"), dom_b)])
    b_ok = ("POST-08" in b_anchors and "SEC-9921" in b_anchors and "POST-08" in b_diff and "SEC-9921" in b_diff)

    # Domain C (~640 KB oversized ops board)
    dom_c = build_domain_c_oversized_board()
    raw_c_bytes = len(dom_c.encode("utf-8"))
    blind_slice = dom_c[:30_000] + "\n...\n" + dom_c[-30_000:]
    smart_slice = slice_file_for_local(dom_c, cap=60_000, is_markdown=True)

    needles = [
        "BLOCKER-101",
        "2027-02-15",
        "pytest tests/release_gate.py",
        "v=spf1 -all",
        "REL-904218",
        "POST-01..POST-16",
        "ACTIVE LOCK 2026-12-28 09:00 UTC",
    ]
    blind_hits = sum(1 for n in needles if n in blind_slice)
    smart_hits = sum(1 for n in needles if n in smart_slice)
    c_anchors = extract_verbatim_anchors([(pathlib.Path("ops_monorepo_board.md"), dom_c)], max_chars=7500)
    anchor_hits = sum(1 for n in needles if n in c_anchors)

    incomplete_draft = "Release is ready. Remember BLOCKER-101 and `test mode`."
    diff = compute_anchor_coverage_gaps(incomplete_draft, [(pathlib.Path("ops_monorepo_board.md"), dom_c)])
    diff_caught = all(tok in diff for tok in ("2027-02-15", "REL-904218", "tests/release_gate.py"))

    critic_sample = "Check `tests/release_gate.py`, `POST-01..POST-16`, and hallucinated `ghost_config.yaml`."
    grounded = ground_critic_citations(critic_sample, [(pathlib.Path("ops_monorepo_board.md"), dom_c)])
    grounding_exact = (
        "tests/release_gate.py" in grounded
        and "POST-01..POST-16" in grounded
        and "exact artifact not found" in grounded
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    report = {
        "domain_a_bytes": len(dom_a.encode("utf-8")),
        "domain_a_full_anchor_pass": a_ok,
        "domain_b_bytes": len(dom_b.encode("utf-8")),
        "domain_b_buried_middle_id_pass": b_ok,
        "domain_c_bytes": raw_c_bytes,
        "domain_c_sliced_bytes": len(smart_slice.encode("utf-8")),
        "domain_c_compression_pct": round((1.0 - (len(smart_slice.encode("utf-8")) / raw_c_bytes)) * 100.0, 1),
        "domain_c_blind_recall": f"{blind_hits}/{len(needles)}",
        "domain_c_section_aware_recall": f"{smart_hits}/{len(needles)}",
        "domain_c_verbatim_anchor_recall": f"{anchor_hits}/{len(needles)}",
        "coverage_diff_caught_omissions": diff_caught,
        "full_file_grounder_caught_hallucination": grounding_exact,
        "elapsed_ms": elapsed_ms,
    }
    print(json.dumps(report, indent=2))
    assert a_ok, "Domain A compliance anchor check failed!"
    assert b_ok, "Domain B buried middle TypeScript ID check failed!"
    assert len(smart_slice) <= 60_000, "Section-Aware Slicer exceeded cap!"
    assert smart_hits == len(needles), f"Section-Aware Slicer missed blockers: {smart_hits}/{len(needles)}"
    assert smart_hits > blind_hits, "Section-Aware Slicer must beat blind slicing!"
    assert anchor_hits == len(needles), f"Verbatim Anchors missed items: {anchor_hits}/{len(needles)}"
    assert diff_caught, "Coverage Diff failed to detect missing draft omissions!"
    assert grounding_exact, "Evidence Grounder failed to separate verified vs hallucinated artifacts!"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
