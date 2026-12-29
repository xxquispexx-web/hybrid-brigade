# Hybrid Brigade — Local-GPU + Frontier Inference Compiler & OpenAI Proxy

Hybrid Brigade is a **zero-dependency Python library, CLI, SQLite Hybrid-RRF RAG store, and OpenAI-compatible HTTP proxy** that pairs a local GPU router (`llama.cpp` / `vLLM`) with frontier cloud models using deterministic full-document verification stages.

---

## Architecture: 5-Stage Size-Aware Inference Compiler

```mermaid
flowchart LR
    IN["Raw Documents & Prompt"] --> FW["Best-Effort Privacy Firewall<br/>(Path + Secret/PII Guard)"]
    FW --> GATE{"Payload Size > 100 KB?"}
    GATE -- "Yes (>100 KB Scale-First)" --> S2["Stage 2 ($0 Local GPU)<br/>Section-Aware Slicer + Full-Doc Anchors"]
    GATE -- "No (<=100 KB Precision-First)" --> S3["Stage 3 (Cloud Frontier)<br/>Direct Draft (Zero Local Summarization Drift)"]
    S2 --> S3
    S3 --> S35["Stage 3.5 ($0 Python)<br/>Full-Document Anchor Coverage Diff"]
    S35 --> S4["Stage 4 ($0 Local GPU)<br/>Cross-Family Ground-Truth Critic"]
    S4 --> CLEAN{"100% Coverage &<br/>Final Line VERDICT: CLEAN?"}
    CLEAN -- "Yes" --> OUT["Verified Deliverable"]
    CLEAN -- "No (PATCH_REQUIRED)" --> S45["Stage 4.5 ($0 Python)<br/>Full-File Unsliced Evidence Grounder"]
    S45 --> S5["Stage 5 (Frontier Surgical Micro-Heal)<br/>Post-Heal Regression Check"]
    S5 --> OUT
```

---

## Internal Benchmark Summary (Unreproduced Internal Runs, `n = 1` per Domain)

The table below summarizes internal development evaluations (`n = 1` run per domain, blind 50-point human/LLM rubric across *Accuracy, Guardrails, Actionability, Rollbacks, Conciseness* + 58 deterministic binary assertions). To reproduce the deterministic compiler stages locally with zero API keys, run `python benchmarks/run_synthetic_bench.py`.

| Internal Workload | Input Size & Branch | Single-Pass Cloud Baseline | Hybrid Compiler | Binary Fact Recall (Baseline -> Hybrid) | Spurious Pipeline Defects | Cloud Input Tokens Note |
|---|---|---:|---:|---:|---:|---|
| **Domain A (Dense Ops/Legal)** | `73.6 KB` (`<=100 KB` Precision-First) | `40 / 50` | **`45 / 50`** | `17/25` (`68.0%`) -> **`24/25` (`96.0%`)** | `0` | More input than un-audited single pass when Stage 5 heals; `-37%` vs baseline + cloud red-team pass |
| **Domain B (Systems Codebase)** | `75.4 KB` (`<=100 KB` Precision-First) | `40 / 50` | **`45 / 50`** | `10/15` (`66.7%`) -> **`11/15` (`73.3%`)** | `0` | `-32%` vs baseline + cloud red-team pass |
| **Domain C (Oversized Ops Log)** | `615 KB–1.30 MB` (`>100 KB` Scale-First) | Baseline exceeded size cap (failed) | **`43 / 50`** | `7/18` (`38.9%` truncated summary) -> **`15/18` (`83.3%`)** | `0` | **`-92.7%` to `-98.55%`** vs raw input size (`13.7x–69x`) |

### Core Design Principles
1. **`<=100 KB` Precision-First vs `>100 KB` Scale-First:** Compressing dense specs `<100 KB` through a 30B local model before a frontier draft introduces conflation drift. For `<=100 KB`, raw sources go straight to Frontier while the `$0` local GPU handles full-source auditing. Above `100 KB`, Section-Aware Slicing + Full-Document Verbatim Anchors cut cloud input by >90% while keeping buried blockers and exact IDs intact.
2. **Full-Document Deterministic Checks (`~40ms`, `$0`):** Both `extract_verbatim_anchors` and `compute_anchor_coverage_gaps` scan **100% of unsliced source text** (even non-Markdown `.ts`/`.py` files), and `ground_critic_citations` fact-checks every backticked critic artifact against full unsliced files before Stage 5 micro-heal.
3. **Fail-Closed Verification & Uncapped Regression Guard:** The critic parser checks strictly `^VERDICT: (CLEAN|PATCH_REQUIRED)$` on the final non-empty line, never marks a run `CLEAN` below `100%` audit coverage, exposes explicit `verification_status` (`clean` | `healed` | `reverted` | `unverified`) via JSON & `X-Hybrid-Verification-Status` headers, and compares uncapped missing-token sets before/after Stage 5 — reverting to the Stage 3 draft if healing increases missing tokens or drops any critical ID/prohibition.
4. **Hardened Local Proxy & Delta VRAM Lifecycle:** The stdlib HTTP proxy enforces model allowlists (`404` on typos), buffered-after-compile OpenAI SSE streaming (`stream=True`), Host/Origin/Content-Type checks, Bearer auth on non-loopback binds (`--allowed-host` supported), concurrency limiting (`429`), and delta VRAM cleanup targeting only models used by the current run (defaulting `serve` to `--keep-warm`).

---

## Quickstart

### 1. Install (Zero Mandatory Dependencies)
```bash
pip install -e .
```

### 2. Run Reproducible Offline 3-Domain Benchmark & Test Suite (Zero API Keys)
```bash
python benchmarks/run_synthetic_bench.py
python -m unittest discover -s tests -v
```

### 3. CLI Usage (Keep API Keys in Environment Variables, Never in `argv`)
```bash
export HYBRID_CLOUD_URL="https://api.openai.com/v1"
export HYBRID_CLOUD_API_KEY="sk-..."

hybrid-brigade run \
  --local-url http://127.0.0.1:8080 \
  --prompt "Audit architecture constraints and produce a release runbook." \
  docs/architecture.md src/service.py
```

### 4. OpenAI-Compatible Proxy Server (Supports Streaming & Non-Streaming)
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
