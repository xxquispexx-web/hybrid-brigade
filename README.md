# Hybrid Brigade (`v1.1.0`) — Local-GPU + Frontier Inference Compiler & OpenAI Proxy

Hybrid Brigade is a **zero-mandatory-dependency Python library, CLI, vectorized SQLite Hybrid-RRF RAG engine, multi-provider cloud cascade router, and hardened OpenAI-compatible HTTP proxy** that pairs local GPU routers (`llama.cpp` / `vLLM`) with frontier cloud models using deterministic full-document verification stages.

---

## Architecture: 5-Stage Auto-Hybrid Inference Compiler + Local Vectorized RAG

```mermaid
flowchart LR
    IN["Raw Documents & Prompt"] --> FW["Best-Effort Privacy Firewall<br/>(UTF-32/16/NUL + Path + Secret/SSN + LOCAL_ONLY_MARKER)"]
    RAG[("Optional Stage 1 ($0 Local SQLite RAG)<br/>Vectorized BLAS + Boundary Lexical RRF<br/>Sticky Path/Dir/Hash local_only Filter")] --> FW
    FW --> GATE{"Payload Size > 100 KB?"}
    GATE -- "Yes (>100 KB Scale-First)" --> S2["Stage 2 ($0 Local GPU)<br/>Section-Aware Slicer + Full-Doc Anchors"]
    GATE -- "No (<=100 KB Precision-First)" --> S3["Stage 3 (Cascading Cloud Frontier)<br/>Direct Draft + Per-Origin Key Failover"]
    S2 --> S3
    S3 --> S35["Stage 3.5 ($0 Python)<br/>Full-Document Anchor Coverage Diff"]
    S35 --> S4["Stage 4 ($0 Local GPU)<br/>Cross-Family Ground-Truth Critic"]
    S4 --> CLEAN{"100% Coverage &<br/>Final Line VERDICT: CLEAN?"}
    CLEAN -- "Yes" --> OUT["Verified Deliverable"]
    CLEAN -- "No (PATCH_REQUIRED)" --> S45["Stage 4.5 ($0 Python)<br/>Full-File Unsliced Evidence Grounder"]
    S45 --> S5["Stage 5 (Frontier Surgical Micro-Heal)<br/>Uncapped Post-Heal Regression Guard"]
    S5 --> OUT
```

---

## What's New in `v1.1.0`

- **Vectorized Hybrid-RRF RAG v4 (`hybrid_brigade.rag`):**
  - Optional **NumPy BLAS GEMV** (`mat @ q_arr`, `pip install -e ".[rag]"`) fast-path with automatic pure-Python stdlib fallback.
  - **Tie-aware competition ranking**, stopword filtering, and **word/leading-boundary lexical matching** (prevents short tokens like `go` from falsely matching `google`).
  - **Whole-file content scanning before chunking** plus **monotonic sticky `local_only` provenance** across paths (`sticky_local_paths`), directory roots (`sticky_local_dirs`), and exact file hashes (`sticky_local_hashes`) — ensuring files containing secrets or `LOCAL_ONLY_MARKER` in chunk 1 can never leak chunk 3, and future files added to a `--local-only` directory or exact copies moved elsewhere stay excluded from cloud-bound RAG.
  - **Transactional `--rebuild`** builds into a temporary DB, aborts if any path is missing, any file fails, or 0 chunks are indexed, takes a `.bak` online SQLite snapshot, and atomically merges inside `BEGIN IMMEDIATE` without disrupting live WAL readers or losing concurrent sticky commits.
  - Strict foreign-database protection requiring `meta.app == 'hybrid-brigade-rag'` before modifying any non-empty SQLite file.
- **Multi-Provider Cloud Cascade & Parallel Discovery (`hybrid_brigade.router`):**
  - **`CascadingCloudClient`** automatically fails over across ordered HTTPS provider tiers on HTTP `408`/`429`/`5xx`/`529`/auth/transport errors while preserving `400` bad-request errors and refusing to forward primary API keys to different origins.
  - **`probe_endpoints_parallel()`** discovers multiple local/remote GPU routers concurrently.
  - Dedicated no-proxy, no-redirect opener (`ProxyHandler({}) + _NoRedirectHandler`), bounded transient retry on `502`/`503`/immediate (`<3s`) resets (never double-billing long reads), empty-choices & `content_filter` safety, and `math.isfinite` embedding validation.
- **Zero-Token Pre-Flight & Ops Tooling (`pipeline.py` & `cli.py`):**
  - **`dry_run_hybrid_pipeline()`** / `hybrid-brigade run --dry-run` validates privacy, HTTPS cloud configuration, local routers, RAG index health, and embedding model match while spending `0` tokens.
  - **`hybrid-brigade doctor`** and **`hybrid-brigade rag-status`** provide `$0` JSON readiness diagnostics.
  - **UTF-32 / UTF-16 / BOM-less / NUL-safe decoding** (`decode_text_bytes_safely`) + expanded secret/key scanner (AWS `AKIA`/`ASIA`, Stripe live keys, GitHub `gh*`/`github_pat_`, Google API/OAuth, Hugging Face, npm, Slack, JWT, PEM, SSN; note: SSN is the only PII pattern detected — this firewall is best-effort defense-in-depth, not full enterprise DLP).
  - **Full-source auditing** whenever combined documents fit `local_total_budget_chars` (`120,000` chars by default, with water-filling reallocation above budget), honest `no_sources` status when no documents are attached, and pre-registered best-effort delta VRAM cleanup.

---

## Internal Benchmark Summary (Unreproduced Internal Runs, `n = 1` per Domain)

The table below summarizes internal development evaluations (`n = 1` run per domain, blind 50-point human/LLM rubric across *Accuracy, Guardrails, Actionability, Rollbacks, Conciseness* + 58 deterministic binary assertions). To reproduce all 4 deterministic compiler & vectorized RAG stages locally with zero API keys, run `python benchmarks/run_synthetic_bench.py`.

| Internal Workload | Input Size & Branch | Single-Pass Cloud Baseline | Hybrid Compiler | Binary Fact Recall (Baseline -> Hybrid) | Spurious Pipeline Defects | Cloud Input Tokens Note |
|---|---|---:|---:|---:|---:|---|
| **Domain A (Dense Ops/Legal)** | `73.6 KB` (`<=100 KB` Precision-First) | `40 / 50` | **`45 / 50`** | `17/25` (`68.0%`) -> **`24/25` (`96.0%`)** | `0` | More input than un-audited single pass when Stage 5 heals; `-37%` vs baseline + cloud red-team pass |
| **Domain B (Systems Codebase)** | `75.4 KB` (`<=100 KB` Precision-First) | `40 / 50` | **`45 / 50`** | `10/15` (`66.7%`) -> **`11/15` (`73.3%`)** | `0` | `-32%` vs baseline + cloud red-team pass |
| **Domain C (Oversized Ops Log)** | `615 KB–1.30 MB` (`>100 KB` Scale-First) | Baseline exceeded size cap (failed) | **`43 / 50`** | `7/18` (`38.9%` truncated summary) -> **`15/18` (`83.3%`)** | `0` | **`-92.7%` to `-98.55%`** vs raw input size (`13.7x–69x`) |

### Core Design Principles
1. **`<=100 KB` Precision-First vs `>100 KB` Scale-First:** Compressing dense specs `<100 KB` through a 30B local model before a frontier draft introduces conflation drift. For `<=100 KB`, raw sources go straight to Frontier while the `$0` local GPU performs full-source auditing. Above `100 KB`, Section-Aware Slicing + Full-Document Verbatim Anchors cut cloud input by >90% while keeping buried blockers and exact IDs intact.
2. **Full-Document Deterministic Checks (`~20ms`, `$0`):** Both `extract_verbatim_anchors` and `compute_anchor_coverage_gaps` scan **100% of unsliced source text** (even non-Markdown `.ts`/`.py` files), and `ground_critic_citations` fact-checks every backticked critic artifact against full unsliced files before Stage 5 micro-heal.
3. **Fail-Closed Verification & Uncapped Regression Guard:** The critic parser checks strictly `^VERDICT: (CLEAN|PATCH_REQUIRED)$` on the final non-empty line, never marks a run `CLEAN` below `100%` audit coverage, exposes explicit `verification_status` (`clean` | `healed` | `reverted` | `unverified` | `no_sources` | `local-only`) via JSON & `X-Hybrid-Verification-Status` headers, and compares uncapped missing-token sets before/after Stage 5 — reverting to the Stage 3 draft if healing increases missing tokens or drops any critical ID/prohibition.
4. **Hardened Local Proxy & Delta VRAM Lifecycle:** The stdlib HTTP proxy enforces model allowlists (`404` on typos), buffered-after-compile OpenAI SSE streaming (`stream=True`), Host/Origin/Content-Type checks (IPv4 & IPv6), Bearer auth on non-loopback binds (`--allowed-host` supported), concurrency limiting (`429`), and best-effort delta VRAM cleanup targeting only models used by the current run (`serve` keeps models warm by default).

---

## Quickstart

### 1. Install (Zero Mandatory Dependencies; Optional `numpy` Fast-Path for RAG)
```bash
pip install -e .
# Optional BLAS vector-search acceleration:
pip install -e ".[rag]"
```

### 2. Run Reproducible Offline 4-Domain Benchmark & Test Suite (Zero API Keys)
```bash
python benchmarks/run_synthetic_bench.py
python -m unittest discover -s tests -v
```

### 3. CLI Usage & Exit Codes
Keep API keys in environment variables (never in `argv`). Optional model-role overrides: `HYBRID_MODEL_ARCHITECT`, `HYBRID_MODEL_CRITIC`, `HYBRID_MODEL_EMBEDDINGS`.

```bash
export HYBRID_CLOUD_URL="https://api.openai.com/v1"
export HYBRID_CLOUD_API_KEY="sk-..."
export BACKUP_CLOUD_API_KEY="sk-backup-..."

# 1) Probe local/remote routers in parallel + inspect RAG DB ($0)
hybrid-brigade doctor --local-url http://127.0.0.1:8080 --db ./rag.sqlite3

# 2) Build an incremental local RAG index (keep SQLite index out of public git; *.sqlite3* is gitignored)
hybrid-brigade rag-index --db ./rag.sqlite3 docs/
hybrid-brigade rag-index --db ./rag.sqlite3 --local-only private_notes/
hybrid-brigade rag-status --db ./rag.sqlite3
hybrid-brigade rag-search --db ./rag.sqlite3 --query "release gates" --cloud-bound

# 3) Pre-flight dry-run ($0 tokens) before running with Stage 1 RAG + cross-origin cloud failover
hybrid-brigade run --dry-run \
  --local-url http://127.0.0.1:8080 \
  --rag-db ./rag.sqlite3 --rag-query "release gates" \
  --cloud-fallback-url "https://backup.example.org/v1|gpt-4.1-mini|BACKUP_CLOUD_API_KEY" \
  --prompt "Audit architecture constraints and produce a release runbook." \
  docs/architecture.md src/service.py
```

**CLI Exit Codes:** `0` verified/success (`clean`, `healed`, or `no_sources`), `1` partial/health failure (`doctor`, `rag-status`, or `rag-index` with `failed_files`), `2` configuration/runtime/I/O error or failed `--dry-run`, `4` `PrivacyFirewallError` (`BLOCKED`), `5` deliverable saved/printed as `unverified` or `reverted` (critic unavailable or requested patch not applied).

### 4. OpenAI-Compatible Proxy Server (Supports Streaming, Failover & Non-Streaming)
```bash
export HYBRID_CLOUD_URL="https://api.openai.com/v1"
export HYBRID_CLOUD_API_KEY="sk-..."
# Required if binding non-loopback (e.g. 0.0.0.0):
# export HYBRID_PROXY_TOKEN="your-strong-random-token"

hybrid-brigade serve --host 127.0.0.1 --port 8787
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="local-proxy")
stream = client.chat.completions.create(
    model="hybrid-brigade-auto",  # or "hybrid-brigade-compress" / "hybrid-brigade-local"
    messages=[{"role": "user", "content": "Review the release gates."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="")
```

---

## License
MIT License — see [LICENSE](./LICENSE).
