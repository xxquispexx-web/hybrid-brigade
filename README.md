# Hybrid Brigade

[![CI](https://github.com/xxquispexx-web/hybrid-brigade/actions/workflows/ci.yml/badge.svg)](https://github.com/xxquispexx-web/hybrid-brigade/actions/workflows/ci.yml)

Hybrid Brigade answers questions about large documents using a local model and a cloud model together. The local model shrinks big inputs and checks the answer. The cloud model writes it. That keeps most of a large file off the cloud bill.

It's a Python library, a command-line tool and an OpenAI-compatible server. It has no required dependencies.

## Try it

You need Python 3.10 or newer. The tests and benchmark run offline, with no API keys or GPU.

```bash
pip install -e .
python -m unittest discover -s tests
python benchmarks/run_synthetic_bench.py
```

## How it works

```mermaid
flowchart LR
    IN[Prompt and files] --> FW[Privacy check]
    FW --> SIZE{Over 100 KB?}
    SIZE -- yes --> CUT[Local model condenses]
    SIZE -- no --> DRAFT[Cloud model drafts]
    CUT --> DRAFT
    DRAFT --> CHECK[Coverage check and local critic]
    CHECK -- clean --> OUT[Answer]
    CHECK -- problems found --> FIX[Cloud model patches]
    FIX --> OUT
```

1. **Privacy check.** Files that look like they contain keys, tokens or Social Security numbers are blocked before anything is sent to the cloud.
2. **Condense, for large inputs only.** The local model works from selected sections. IDs, prohibitions and similar details are copied word for word from the full files, up to a size limit.
3. **Draft.** The cloud model writes the answer. You can list backup providers in case the first one fails.
4. **Check.** Plain Python looks for source details missing from the draft, then a local model reviews it. Where possible, that isn't the model that did the condensing.
5. **Patch.** If the review finds problems, the cloud model fixes them. A patch that loses source details is thrown away and the draft is kept.

Every result says how the check went: `clean`, `healed`, `reverted`, `unverified`, `no_sources` or `local-only`.

## Use it

You need an OpenAI-compatible local server, such as llama.cpp or vLLM, and a cloud API key.

```bash
export HYBRID_CLOUD_URL="https://api.openai.com/v1"
export HYBRID_CLOUD_API_KEY="sk-..."

# Check the setup without spending any tokens
hybrid-brigade doctor --local-url http://127.0.0.1:8080
hybrid-brigade run --dry-run --local-url http://127.0.0.1:8080 --prompt "Write a release runbook." docs/architecture.md

# Run it
hybrid-brigade run --local-url http://127.0.0.1:8080 --prompt "Write a release runbook." docs/architecture.md
```

Or start the server and use any OpenAI client:

```bash
hybrid-brigade serve --port 8787
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="local-proxy")
reply = client.chat.completions.create(
    model="hybrid-brigade-auto",
    messages=[{"role": "user", "content": "Review the release gates."}],
)
print(reply.choices[0].message.content)
```

<details>
<summary>Document search</summary>

You can index a folder and let `run` pull in the relevant parts. Search combines embeddings with keyword matching, and the index is a single SQLite file. Installing with `pip install -e ".[rag]"` adds NumPy for faster search.

```bash
hybrid-brigade rag-index --db ./rag.sqlite3 docs/
hybrid-brigade rag-index --db ./rag.sqlite3 --local-only private_notes/
hybrid-brigade rag-search --db ./rag.sqlite3 --query "release gates" --cloud-bound
```

Document search never returns `--local-only` files, or exact copies of them, for cloud requests. Files you pass to `run` directly are still sent.
</details>

<details>
<summary>Exit codes</summary>

| Code | Meaning |
|---|---|
| `0` | Success |
| `1` | A health check failed, or some files couldn't be indexed |
| `2` | Configuration, network or file error |
| `4` | Blocked by the privacy check |
| `5` | An answer was saved, but it's `unverified` or `reverted` |
</details>

## Results

These come from my own runs, **one per task**, scored out of 50 against a rubric by people and models who weren't told which system wrote the answer. Treat them as early signs, not proof. The task documents aren't in this repo, so you can't reproduce these scores.

| Task | Input | Cloud model alone | Hybrid Brigade | Facts kept (alone → hybrid) |
|---|---|---:|---:|---:|
| Operations and legal documents | 74 KB | 40 | **45** | 17 → **24** of 25 |
| Codebase review | 75 KB | 40 | **45** | 10 → **11** of 15 |
| Operations log | 615 KB to 1.3 MB | Too large to run | **43** | 7* → **15** of 18 |

\* From a truncated summary, because the full log didn't fit.

- **On the large log,** the cloud model received 92.7% to 98.55% fewer tokens than the full file contains.
- **Under 100 KB, it can cost more** than asking the cloud model once, because the checking and patching add calls. The benefit there is accuracy.

The included benchmark is reproducible. It uses made-up documents to test the condensing, checking and search code without calling a model.

## Limits

- The privacy check matches known patterns. Social Security numbers are the only personal data it detects, so it doesn't replace proper data-loss prevention.
- The final check is only as good as your local model.
- The server binds to your own machine by default. Exposing it to a network requires `HYBRID_PROXY_TOKEN`.

## License

[MIT](LICENSE)
