"""5-Stage Auto-Hybrid Local-GPU + Frontier Inference Compiler (`hybrid_brigade.pipeline`).

Hardened v1.1.0 Architecture:
  - Optional Stage 1 `$0` Local Vectorized Hybrid-RRF RAG retrieval ALWAYS enforcing `cloud_bound=True`.
  - Enforces BOTH path (`guard_path_for_cloud`) AND content (`guard_text_for_cloud`) privacy checks before cloud egress.
  - Zero-token `dry_run_hybrid_pipeline()` pre-flight validator (privacy, HTTPS cloud URL, router models, RAG index health).
  - Full-source auditing when combined documents fit `local_total_budget_chars` (water-filling reallocation above budget).
  - Scans full unsliced documents for Verbatim Anchors, Coverage Diff, and uncapped post-heal regression checking.
  - Explicit `verification_status` (`clean` | `healed` | `reverted` | `unverified` | `no_sources`) reported fail-closed.
  - Multi-provider `CascadingCloudClient` support with per-stage provider & model telemetry.
  - Pre-registered, best-effort delta VRAM cleanup unloading strictly `models_used_this_run - pre_loaded` (never masking results).
"""
from __future__ import annotations

import dataclasses
import pathlib
import re
import time
from typing import Any, Sequence

from .compiler import (
    compute_anchor_coverage_gaps,
    extract_gap_token_set,
    extract_verbatim_anchors,
    ground_critic_citations,
    guard_path_for_cloud,
    guard_text_for_cloud,
    slice_file_for_local,
)
from .rag import SCHEMA_VERSION as RAG_SCHEMA_VERSION, HybridVectorStore, format_rag_hits_markdown
from .router import CascadingCloudClient, OpenAICompatClient, UpstreamError, select_role_model, validate_cloud_url

_STRICT_VERDICT_RE = re.compile(r"^VERDICT:\s*(CLEAN|PATCH_REQUIRED)\s*$", re.IGNORECASE)
CloudClientLike = OpenAICompatClient | CascadingCloudClient


@dataclasses.dataclass
class HybridConfig:
    local_url: str = "http://127.0.0.1:8080"
    local_api_key: str = ""
    cloud_url: str = ""
    cloud_api_key: str = ""
    cloud_draft_model: str = "gpt-4.1-mini"
    cloud_heal_model: str = "gpt-4.1"
    local_architect_model: str | None = None
    local_critic_model: str | None = None
    threshold_bytes: int = 100_000
    local_per_file_cap: int = 60_000
    local_total_budget_chars: int = 120_000
    max_tokens: int = 6144
    force_local_plan: bool = False
    enable_heal: bool = True
    keep_warm: bool = False
    enforce_privacy: bool = True
    allow_insecure_cloud_http: bool = False
    rag_db_path: pathlib.Path | None = None
    rag_query: str | None = None
    rag_top_k: int = 6
    rag_embed_model: str | None = None


@dataclasses.dataclass
class HybridResult:
    content: str
    routing_branch: str
    draft_content: str
    critic_report: str
    patch_required: bool
    verification_status: str  # clean | healed | reverted | unverified | no_sources
    metrics: dict[str, Any]


@dataclasses.dataclass
class DryRunReport:
    ok: bool
    routing_branch: str
    raw_total_bytes: int
    document_count: int
    local_url: str
    local_models: list[str]
    selected_architect: str | None
    selected_critic: str | None
    selected_embeddings: str | None
    rag_status: dict[str, Any] | None
    problems: list[str]


def _parse_strict_verdict(critic_out: str) -> bool:
    lines = [ln.strip() for ln in (critic_out or "").splitlines() if ln.strip()]
    if not lines:
        return False
    m = _STRICT_VERDICT_RE.match(lines[-1])
    return bool(m and m.group(1).upper() == "CLEAN")


def _budgeted_local_slices(
    documents: Sequence[tuple[pathlib.Path, str]],
    per_file_cap: int,
    total_budget: int,
) -> tuple[list[tuple[pathlib.Path, str]], float, bool]:
    """Allocate full unsliced docs whenever combined length fits `total_budget`; otherwise water-fill fairly."""
    if not documents:
        return [], 0.0, False
    lengths = [len(txt) for _, txt in documents]
    raw_chars = sum(lengths)
    if raw_chars == 0:
        return list(documents), 100.0, True

    # Full-source auditing guarantee: never slice a document when the full batch fits inside `total_budget`!
    if raw_chars <= total_budget:
        return list(documents), 100.0, True

    # Water-filling redistribution so small files donate unused cap to larger files
    remaining_budget = total_budget
    remaining_indices = sorted(range(len(documents)), key=lambda i: lengths[i])
    caps: dict[int, int] = {}
    for pos, idx in enumerate(remaining_indices):
        left = len(remaining_indices) - pos
        fair = max(1000, remaining_budget // left)
        alloc = min(lengths[idx], min(per_file_cap, fair) if lengths[idx] > fair else lengths[idx])
        caps[idx] = max(1000, alloc) if lengths[idx] > 1000 else lengths[idx]
        remaining_budget = max(0, remaining_budget - caps[idx])

    out: list[tuple[pathlib.Path, str]] = []
    kept_chars = 0
    for idx, (p, txt) in enumerate(documents):
        sliced = slice_file_for_local(txt, cap=caps[idx], is_markdown=p.suffix.lower() == ".md")
        kept_chars += min(len(txt), len(sliced))
        out.append((p, sliced))
    full_cov = kept_chars >= raw_chars
    coverage = 100.0 if full_cov else min(99.9, round((kept_chars / max(1, raw_chars)) * 100.0, 1))
    return out, coverage, full_cov


def _stage_local_compress(
    prompt: str,
    documents: Sequence[tuple[pathlib.Path, str]],
    loc: OpenAICompatClient,
    arch_model: str,
    critic_model: str,
    config: HybridConfig,
) -> tuple[str, str, float, float]:
    t0 = time.perf_counter()
    sliced_pairs, slice_cov, _ = _budgeted_local_slices(documents, config.local_per_file_cap, config.local_total_budget_chars)
    anchors = extract_verbatim_anchors(documents, max_chars=7500)
    local_ctx = "\n\n".join(f"=== FILE: {p.name} ===\n{s}\n=== END FILE ===" for p, s in sliced_pairs)
    spec_body, used_arch, _ = loc.chat(
        arch_model,
        [
            {
                "role": "system",
                "content": (
                    "You are a precision Local Architect ($0 cloud). Compress the attached raw sources into a "
                    "structured brief preserving hard constraints, contradictions, commands, IDs, dates, and rollbacks."
                ),
            },
            {"role": "user", "content": f"TASK:\n{prompt}\n\nRAW SOURCES:\n{local_ctx}"},
        ],
        max_tokens=config.max_tokens,
        reasoning_effort="low",
        fallback_models=[critic_model] if critic_model != arch_model else (),
    )
    full_spec = f"{spec_body}\n\n---\n\n## Immutable Verbatim Anchors\n\n{anchors}" if anchors else spec_body
    return full_spec, used_arch, round(time.perf_counter() - t0, 2), slice_cov


def _stage_critic(
    prompt: str,
    draft_text: str,
    documents: Sequence[tuple[pathlib.Path, str]],
    loc: OpenAICompatClient,
    critic_model: str,
    arch_model: str,
    config: HybridConfig,
) -> tuple[str, str, float, float, bool]:
    t2 = time.perf_counter()
    coverage_diff = compute_anchor_coverage_gaps(draft_text, documents)
    sliced_pairs, audit_cov, full_cov = _budgeted_local_slices(documents, config.local_per_file_cap, config.local_total_budget_chars)
    raw_for_critic = "\n\n".join(f"=== RAW SOURCE: {p.name} ===\n{s}\n=== END ===" for p, s in sliced_pairs)
    critic_user = (
        f"TASK:\n{prompt}\n\n=== DRAFT ===\n{draft_text}\n=== END DRAFT ===\n\n"
        + (f"=== DETERMINISTIC FULL-DOCUMENT COVERAGE DIFF ===\n{coverage_diff}\n=== END DIFF ===\n\n" if coverage_diff else "")
        + raw_for_critic
    )
    critic_out, used_critic, _ = loc.chat(
        critic_model,
        [
            {
                "role": "system",
                "content": (
                    "You are an independent ground-truth critic ($0 cloud). Compare the DRAFT against "
                    "the attached RAW SOURCES and COVERAGE DIFF. List ONLY verified concrete omissions, "
                    "contradictions, dropped commands/IDs/gates, or missing rollbacks with verbatim source quotes. "
                    "Your FINAL line MUST be strictly `VERDICT: CLEAN` or `VERDICT: PATCH_REQUIRED`."
                ),
            },
            {"role": "user", "content": critic_user},
        ],
        max_tokens=8192,
        reasoning_effort="low",
        fallback_models=[arch_model] if arch_model != critic_model else (),
    )
    return critic_out, used_critic, round(time.perf_counter() - t2, 2), audit_cov, full_cov


def _stage_heal(
    prompt: str,
    draft_text: str,
    critic_out: str,
    documents: Sequence[tuple[pathlib.Path, str]],
    cld: CloudClientLike,
    config: HybridConfig,
) -> tuple[str, int, float, bool, str, str, str | None]:
    """Surgical micro-heal with uncapped token-set regression guard (protects zero-gap, saturated & refusal cases)."""
    t3 = time.perf_counter()
    pre_all, pre_crit = extract_gap_token_set(draft_text, documents)
    grounding = ground_critic_citations(critic_out, documents)
    heal_user = (
        f"ORIGINAL TASK:\n{prompt}\n\n=== DRAFT ===\n{draft_text}\n=== END DRAFT ===\n\n"
        f"=== INDEPENDENT CRITIC PATCH LIST ===\n{critic_out}\n=== END CRITIC ===\n\n"
        + (f"{grounding}\n\n" if grounding else "")
        + "Verify every critic citation against the verbatim grounding excerpts. Reject or fix any mis-cited "
        "critic claims silently (zero provenance footnotes). Merge all verified omissions into the complete, "
        "clean final Markdown deliverable."
    )
    default_provider = str(getattr(cld, "label", "cloud"))
    try:
        healed, used_model, usage = cld.chat(
            config.cloud_heal_model,
            [
                {"role": "system", "content": "Perform a surgical verification & merge pass. Output ONLY the clean final deliverable."},
                {"role": "user", "content": heal_user},
            ],
            max_tokens=config.max_tokens,
            reasoning_effort=None,
        )
        provider = str((usage or {}).get("_provider") or default_provider)
    except Exception:
        return draft_text, len(heal_user.encode("utf-8")), round(time.perf_counter() - t3, 2), True, config.cloud_heal_model, default_provider, "heal_upstream_error"

    if not healed.strip():
        return draft_text, len(heal_user.encode("utf-8")), round(time.perf_counter() - t3, 2), True, used_model, provider, "heal_empty_output"

    post_all, post_crit = extract_gap_token_set(healed, documents)
    if len(post_all) > len(pre_all) or bool(post_crit - pre_crit):
        return draft_text, len(heal_user.encode("utf-8")), round(time.perf_counter() - t3, 2), True, used_model, provider, "heal_regression_reverted"
    return healed, len(heal_user.encode("utf-8")), round(time.perf_counter() - t3, 2), False, used_model, provider, None


def dry_run_hybrid_pipeline(
    prompt: str,
    documents: Sequence[tuple[pathlib.Path, str]],
    config: HybridConfig,
    *,
    local_client: OpenAICompatClient | None = None,
    cloud_client: CloudClientLike | None = None,
) -> DryRunReport:
    """Zero-token pre-flight validator checking privacy firewall, cloud HTTPS/auth, local models, and RAG index health."""
    if config.enforce_privacy:
        guard_text_for_cloud(prompt, "prompt")
        for p, txt in documents:
            guard_path_for_cloud(p)
            guard_text_for_cloud(txt, p.name)

    problems: list[str] = []
    if cloud_client is None:
        if not config.cloud_url:
            problems.append("`cloud_url` (or explicit `cloud_client`) is not configured.")
        else:
            try:
                validate_cloud_url(config.cloud_url, allow_insecure_http=config.allow_insecure_cloud_http)
            except ValueError as exc:
                problems.append(str(exc))

    loc = local_client or OpenAICompatClient(config.local_url, api_key=config.local_api_key)
    try:
        avail_local = loc.model_ids()
    except Exception as exc:
        avail_local = []
        problems.append(f"Local router probe error at {config.local_url}: {exc}")

    if not avail_local:
        problems.append(f"Local router at {config.local_url} is offline or returned 0 models.")

    selected_arch: str | None = None
    selected_critic: str | None = None
    selected_embed: str | None = None
    if avail_local:
        try:
            selected_arch = select_role_model("architect", avail_local, explicit=config.local_architect_model)
            if config.local_architect_model and config.local_architect_model not in avail_local:
                problems.append(f"Requested architect model '{config.local_architect_model}' is not available on router.")
        except Exception as exc:
            problems.append(f"Architect model resolution failed: {exc}")
        try:
            selected_critic = select_role_model(
                "critic",
                avail_local,
                explicit=config.local_critic_model,
                exclude=(selected_arch,) if selected_arch else (),
            )
            if config.local_critic_model and config.local_critic_model not in avail_local:
                problems.append(f"Requested critic model '{config.local_critic_model}' is not available on router.")
        except Exception as exc:
            problems.append(f"Critic model resolution failed: {exc}")

    rag_status: dict[str, Any] | None = None
    if config.rag_query and not config.rag_db_path:
        problems.append("`rag_query` was provided without `rag_db_path`.")
    elif config.rag_db_path is not None:
        store = HybridVectorStore(config.rag_db_path, read_only=True)
        rag_status = store.inspect()
        if not rag_status.get("exists"):
            problems.append(f"RAG database not found: {config.rag_db_path}")
        elif rag_status.get("error"):
            problems.append(f"RAG database unreadable ({config.rag_db_path}): {rag_status['error']}")
        elif rag_status.get("schema_version") != RAG_SCHEMA_VERSION:
            problems.append(
                f"RAG database schema v{rag_status.get('schema_version')} is incompatible with required "
                f"v{RAG_SCHEMA_VERSION} whole-file privacy scanning; re-run rag-index before cloud-bound search."
            )
        elif int(rag_status.get("chunks") or 0) <= 0:
            problems.append(f"RAG database at {config.rag_db_path} has 0 indexed chunks.")
        if avail_local:
            stored_embed = rag_status.get("embed_model") if rag_status else None
            try:
                selected_embed = select_role_model(
                    "embeddings",
                    avail_local,
                    explicit=config.rag_embed_model or stored_embed,
                    strict_role=True,
                )
                if stored_embed and selected_embed != stored_embed:
                    problems.append(
                        f"RAG index expects embedding model '{stored_embed}', but selected '{selected_embed}'."
                    )
                elif selected_embed not in avail_local:
                    problems.append(f"Required RAG embedding model '{selected_embed}' is not loaded on local router.")
            except Exception as exc:
                problems.append(f"RAG embeddings model resolution failed: {exc}")

    doc_bytes = sum(len(txt.encode("utf-8")) for _, txt in documents)
    total_raw_bytes = doc_bytes + len(prompt.encode("utf-8"))
    has_docs = bool(documents) or bool(config.rag_query)
    actually_compress = has_docs and ((total_raw_bytes > config.threshold_bytes) or config.force_local_plan)
    branch = (
        "local-first-compress"
        if actually_compress
        else ("precision-first-direct" if has_docs else "direct-prompt-only")
    )

    return DryRunReport(
        ok=not problems,
        routing_branch=branch,
        raw_total_bytes=total_raw_bytes,
        document_count=len(documents),
        local_url=config.local_url,
        local_models=list(avail_local),
        selected_architect=selected_arch,
        selected_critic=selected_critic,
        selected_embeddings=selected_embed,
        rag_status=rag_status,
        problems=problems,
    )


def run_hybrid_pipeline(
    prompt: str,
    documents: Sequence[tuple[pathlib.Path, str]],
    config: HybridConfig,
    *,
    local_client: OpenAICompatClient | None = None,
    cloud_client: CloudClientLike | None = None,
) -> HybridResult:
    """Run the 5-stage Auto-Hybrid Inference Compiler over `(path, text)` inputs (with optional Stage 1 local RAG)."""
    if config.enforce_privacy:
        guard_text_for_cloud(prompt, "prompt")
        for p, txt in documents:
            guard_path_for_cloud(p)
            guard_text_for_cloud(txt, p.name)

    loc = local_client or OpenAICompatClient(config.local_url, api_key=config.local_api_key)
    if cloud_client is not None:
        cld: CloudClientLike = cloud_client
    elif config.cloud_url:
        safe_cloud_url = validate_cloud_url(config.cloud_url, allow_insecure_http=config.allow_insecure_cloud_http)
        cld = OpenAICompatClient(safe_cloud_url, api_key=config.cloud_api_key)
    else:
        raise ValueError("`cloud_url` (or explicit `cloud_client`) must be configured for hybrid cloud execution.")

    avail_local = loc.model_ids()
    if not avail_local and local_client is None:
        raise UpstreamError(f"Local router at {config.local_url} is offline or returned 0 models.", status_code=503)

    arch_model = select_role_model("architect", avail_local, explicit=config.local_architect_model)
    critic_model = select_role_model(
        "critic",
        avail_local,
        explicit=config.local_critic_model,
        exclude=(arch_model,),
    )

    working_docs: list[tuple[pathlib.Path, str]] = list(documents)
    pre_loaded = loc.snapshot_loaded()
    models_used_this_run: set[str] = set()
    verification_status = "unverified"

    metrics: dict[str, Any] = {
        "local_architect": arch_model,
        "local_critic": critic_model,
        "cross_family_critic": arch_model != critic_model,
        "cloud_draft_model": config.cloud_draft_model,
        "cloud_heal_model": config.cloud_heal_model,
        "critic_status": "ok",
        "heal_reverted": False,
        "stage1_rag_sec": 0.0,
        "stage1_rag_hits": 0,
    }

    try:
        # Optional Stage 1: $0 Local Vectorized Hybrid-RRF RAG — ALWAYS `cloud_bound=True` because hits feed cloud!
        if config.rag_query:
            if config.rag_db_path is None:
                raise ValueError("`rag_db_path` must be set when `rag_query` is provided.")
            t_rag = time.perf_counter()
            store = HybridVectorStore(config.rag_db_path, read_only=True)
            rag_info = store.inspect()
            if not rag_info.get("exists"):
                raise FileNotFoundError(f"RAG database not found: {config.rag_db_path}")
            if rag_info.get("error"):
                raise ValueError(f"RAG database unreadable ({config.rag_db_path}): {rag_info['error']}")
            embed_model = select_role_model(
                "embeddings",
                avail_local,
                explicit=config.rag_embed_model or rag_info.get("embed_model"),
                strict_role=True,
            )
            models_used_this_run.add(embed_model)
            hits = store.search(
                config.rag_query,
                loc,
                embed_model,
                top_k=config.rag_top_k,
                cloud_bound=True,
            )
            metrics["stage1_rag_sec"] = round(time.perf_counter() - t_rag, 3)
            metrics["stage1_rag_hits"] = len(hits)
            metrics["stage1_embed_model"] = embed_model
            if hits:
                rag_md = format_rag_hits_markdown(config.rag_query, hits)
                if config.enforce_privacy:
                    guard_text_for_cloud(rag_md, "rag_context.md")
                working_docs.append((pathlib.Path("rag_context.md"), rag_md))

        doc_bytes = sum(len(txt.encode("utf-8")) for _, txt in working_docs)
        prompt_bytes = len(prompt.encode("utf-8"))
        total_raw_bytes = doc_bytes + prompt_bytes
        actually_compress = bool(working_docs) and ((total_raw_bytes > config.threshold_bytes) or config.force_local_plan)
        branch = (
            "local-first-compress"
            if actually_compress
            else ("precision-first-direct" if working_docs else "direct-prompt-only")
        )
        metrics["routing_branch"] = branch
        metrics["raw_total_bytes"] = total_raw_bytes

        default_cloud_provider = str(getattr(cld, "label", "cloud"))

        if actually_compress:
            models_used_this_run.add(arch_model)
            if critic_model != arch_model:
                models_used_this_run.add(critic_model)
            full_spec, used_arch, s2_sec, slice_cov = _stage_local_compress(
                prompt, working_docs, loc, arch_model, critic_model, config
            )
            models_used_this_run.add(used_arch)
            metrics["stage2_local_sec"] = s2_sec
            metrics["stage2_model"] = used_arch
            metrics["stage2_spec_bytes"] = len(full_spec.encode("utf-8"))
            metrics["stage2_slice_coverage_pct"] = slice_cov

            t1 = time.perf_counter()
            s3_user = f"{prompt}\n\nGROUND-TRUTH COMPRESSED SPEC & VERBATIM ANCHORS:\n{full_spec}"
            draft_text, used_s3_model, s3_usage = cld.chat(
                config.cloud_draft_model,
                [
                    {"role": "system", "content": "Produce a crisp, accurate, field-ready Markdown deliverable citing exact anchors verbatim."},
                    {"role": "user", "content": s3_user},
                ],
                max_tokens=config.max_tokens,
                reasoning_effort=None,
            )
            metrics["stage3_cloud_sec"] = round(time.perf_counter() - t1, 2)
            metrics["stage3_cloud_in_bytes"] = len(s3_user.encode("utf-8"))
            metrics["stage3_model_used"] = used_s3_model
            metrics["stage3_provider"] = str((s3_usage or {}).get("_provider") or default_cloud_provider)
        else:
            metrics["stage2_local_sec"] = 0.0
            metrics["stage2_spec_bytes"] = 0
            t1 = time.perf_counter()
            raw_bundle = "\n\n".join(f"=== FILE: {p.name} ===\n{txt}\n=== END FILE ===" for p, txt in working_docs)
            s3_user = f"{prompt}\n\nATTACHED SOURCES:\n{raw_bundle}" if raw_bundle else prompt
            draft_text, used_s3_model, s3_usage = cld.chat(
                config.cloud_draft_model,
                [
                    {"role": "system", "content": "Produce a crisp, exact, field-ready Markdown deliverable directly from the attached sources."},
                    {"role": "user", "content": s3_user},
                ],
                max_tokens=config.max_tokens,
                reasoning_effort=None,
            )
            metrics["stage3_cloud_sec"] = round(time.perf_counter() - t1, 2)
            metrics["stage3_cloud_in_bytes"] = len(s3_user.encode("utf-8"))
            metrics["stage3_model_used"] = used_s3_model
            metrics["stage3_provider"] = str((s3_usage or {}).get("_provider") or default_cloud_provider)

        # Stage 3.5 + 4: Report `no_sources` honestly when there are no source documents to verify against
        if not working_docs:
            critic_out = "No source documents attached; ground-truth source audit skipped."
            metrics["critic_status"] = "skipped_no_sources"
            metrics["stage4_local_critic_sec"] = 0.0
            metrics["audit_coverage_pct"] = 0.0
            metrics["stage4_patch_required"] = False
            metrics["stage5_cloud_heal_sec"] = 0.0
            metrics["stage5_cloud_in_bytes"] = 0
            needs_patch = False
            final_text = draft_text
            verification_status = "no_sources"
        else:
            models_used_this_run.add(critic_model)
            if arch_model != critic_model:
                models_used_this_run.add(arch_model)
            try:
                critic_out, used_critic, s4_sec, audit_cov, full_cov = _stage_critic(
                    prompt, draft_text, working_docs, loc, critic_model, arch_model, config
                )
                models_used_this_run.add(used_critic)
                metrics["stage4_local_critic_sec"] = s4_sec
                metrics["stage4_critic_model"] = used_critic
                metrics["audit_coverage_pct"] = audit_cov
                is_clean = _parse_strict_verdict(critic_out) and full_cov
                needs_patch = not is_clean
            except Exception:
                critic_out = "Critic unavailable; returning Stage 3 draft marked `unverified`."
                metrics["critic_status"] = "unverified"
                metrics["stage4_local_critic_sec"] = 0.0
                metrics["audit_coverage_pct"] = 0.0
                needs_patch = True
                verification_status = "unverified"

            metrics["stage4_patch_required"] = needs_patch

            if metrics["critic_status"] != "ok":
                final_text = draft_text
                metrics["stage5_cloud_heal_sec"] = 0.0
                metrics["stage5_cloud_in_bytes"] = 0
            elif needs_patch and config.enable_heal:
                final_text, heal_in_bytes, s5_sec, reverted, used_s5_model, s5_provider, heal_err = _stage_heal(
                    prompt, draft_text, critic_out, working_docs, cld, config
                )
                metrics["stage5_cloud_heal_sec"] = s5_sec
                metrics["stage5_cloud_in_bytes"] = heal_in_bytes
                metrics["stage5_model_used"] = used_s5_model
                metrics["stage5_provider"] = s5_provider
                metrics["heal_reverted"] = reverted
                if heal_err:
                    metrics["heal_error"] = heal_err
                verification_status = "reverted" if reverted else "healed"
            elif needs_patch:
                final_text = draft_text
                metrics["stage5_cloud_heal_sec"] = 0.0
                metrics["stage5_cloud_in_bytes"] = 0
                verification_status = "unverified"
            else:
                final_text = draft_text
                metrics["stage5_cloud_heal_sec"] = 0.0
                metrics["stage5_cloud_in_bytes"] = 0
                verification_status = "clean"
    finally:
        # Best-effort delta VRAM cleanup: never raise or mask the paid HybridResult
        if not config.keep_warm and pre_loaded is not None and models_used_this_run:
            try:
                metrics["vram_unload"] = loc.unload_models(
                    only_models=sorted(models_used_this_run), exclude=pre_loaded
                )
            except Exception as exc:
                metrics["vram_unload_error"] = str(exc)

    metrics["verification_status"] = verification_status
    total_cloud_bytes = metrics["stage3_cloud_in_bytes"] + metrics["stage5_cloud_in_bytes"]
    metrics["total_cloud_in_bytes"] = total_cloud_bytes
    metrics["est_total_cloud_tokens"] = round(total_cloud_bytes / 4.0)
    if total_raw_bytes > 0:
        metrics["cloud_input_reduction_vs_raw_pct"] = round((1.0 - (total_cloud_bytes / total_raw_bytes)) * 100.0, 1)

    return HybridResult(
        content=final_text,
        routing_branch=branch,
        draft_content=draft_text,
        critic_report=critic_out,
        patch_required=needs_patch,
        verification_status=verification_status,
        metrics=metrics,
    )
