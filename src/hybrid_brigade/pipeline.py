"""5-Stage Auto-Hybrid Local-GPU + Frontier Inference Compiler (`hybrid_brigade.pipeline`).

Hardened Architecture:
  - Enforces BOTH path (`guard_path_for_cloud`) AND content (`guard_text_for_cloud`) privacy checks before cloud egress.
  - Scans full unsliced documents for Verbatim Anchors, Coverage Diff, and uncapped post-heal regression checking
    (`extract_gap_token_set` — catches regressions even on zero-gap drafts, saturated drafts, or refusals!).
  - Explicit `verification_status` (`clean` | `healed` | `reverted` | `unverified`) reported fail-closed.
  - Delta VRAM cleanup unloads strictly `models_used_this_run - pre_loaded` (and skips on failed snapshot).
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
from .router import OpenAICompatClient, UpstreamError, select_role_model

_STRICT_VERDICT_RE = re.compile(r"^VERDICT:\s*(CLEAN|PATCH_REQUIRED)\s*$", re.IGNORECASE)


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


@dataclasses.dataclass
class HybridResult:
    content: str
    routing_branch: str
    draft_content: str
    critic_report: str
    patch_required: bool
    verification_status: str  # clean | healed | reverted | unverified
    metrics: dict[str, Any]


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
) -> tuple[list[tuple[pathlib.Path, str]], float]:
    if not documents:
        return [], 100.0
    fair_cap = min(per_file_cap, max(1000, total_budget // len(documents)))
    out: list[tuple[pathlib.Path, str]] = []
    raw_chars = 0
    kept_chars = 0
    for p, txt in documents:
        raw_chars += len(txt)
        sliced = slice_file_for_local(txt, cap=fair_cap, is_markdown=p.suffix.lower() == ".md")
        kept_chars += min(len(txt), len(sliced))
        out.append((p, sliced))
    coverage = round((kept_chars / max(1, raw_chars)) * 100.0, 1) if raw_chars else 100.0
    return out, min(100.0, coverage)


def _stage_local_compress(
    prompt: str,
    documents: Sequence[tuple[pathlib.Path, str]],
    loc: OpenAICompatClient,
    arch_model: str,
    critic_model: str,
    config: HybridConfig,
) -> tuple[str, str, float, float]:
    t0 = time.perf_counter()
    sliced_pairs, slice_cov = _budgeted_local_slices(documents, config.local_per_file_cap, config.local_total_budget_chars)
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
) -> tuple[str, str, float, float]:
    t2 = time.perf_counter()
    coverage_diff = compute_anchor_coverage_gaps(draft_text, documents)
    sliced_pairs, audit_cov = _budgeted_local_slices(documents, config.local_per_file_cap, config.local_total_budget_chars)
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
    return critic_out, used_critic, round(time.perf_counter() - t2, 2), audit_cov


def _stage_heal(
    prompt: str,
    draft_text: str,
    critic_out: str,
    documents: Sequence[tuple[pathlib.Path, str]],
    cld: OpenAICompatClient,
    config: HybridConfig,
) -> tuple[str, int, float, bool]:
    """Surgical micro-heal with uncapped token-set regression guard (P1-1: protects zero-gap, saturated & refusal cases)."""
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
    try:
        healed, _, _ = cld.chat(
            config.cloud_heal_model,
            [
                {"role": "system", "content": "Perform a surgical verification & merge pass. Output ONLY the clean final deliverable."},
                {"role": "user", "content": heal_user},
            ],
            max_tokens=config.max_tokens,
            reasoning_effort=None,
        )
    except Exception:
        return draft_text, len(heal_user.encode("utf-8")), round(time.perf_counter() - t3, 2), True

    if not healed.strip():
        return draft_text, len(heal_user.encode("utf-8")), round(time.perf_counter() - t3, 2), True

    post_all, post_crit = extract_gap_token_set(healed, documents)
    # Revert immediately if heal increases total missing tokens OR introduces ANY new missing critical ID/prohibition!
    if len(post_all) > len(pre_all) or bool(post_crit - pre_crit):
        return draft_text, len(heal_user.encode("utf-8")), round(time.perf_counter() - t3, 2), True
    return healed, len(heal_user.encode("utf-8")), round(time.perf_counter() - t3, 2), False


def run_hybrid_pipeline(
    prompt: str,
    documents: Sequence[tuple[pathlib.Path, str]],
    config: HybridConfig,
    *,
    local_client: OpenAICompatClient | None = None,
    cloud_client: OpenAICompatClient | None = None,
) -> HybridResult:
    """Run the 5-stage Auto-Hybrid Inference Compiler over `(path, text)` inputs."""
    if config.enforce_privacy:
        guard_text_for_cloud(prompt, "prompt")
        for p, txt in documents:
            guard_path_for_cloud(p)
            guard_text_for_cloud(txt, p.name)

    loc = local_client or OpenAICompatClient(config.local_url, api_key=config.local_api_key)
    if cloud_client is not None:
        cld = cloud_client
    elif config.cloud_url:
        cld = OpenAICompatClient(config.cloud_url, api_key=config.cloud_api_key)
    else:
        raise ValueError("`cloud_url` (or explicit `cloud_client`) must be configured for hybrid cloud execution.")

    avail_local = loc.model_ids()
    if not avail_local and local_client is None:
        raise UpstreamError(f"Local router at {config.local_url} is offline or returned 0 models.", status_code=503)

    arch_model = select_role_model("architect", avail_local, explicit=config.local_architect_model)
    critic_model = select_role_model("critic", avail_local, explicit=config.local_critic_model)

    doc_bytes = sum(len(txt.encode("utf-8")) for _, txt in documents)
    prompt_bytes = len(prompt.encode("utf-8"))
    total_raw_bytes = doc_bytes + prompt_bytes
    actually_compress = bool(documents) and ((total_raw_bytes > config.threshold_bytes) or config.force_local_plan)
    branch = (
        "local-first-compress"
        if actually_compress
        else ("precision-first-direct" if documents else "direct-prompt-only")
    )

    metrics: dict[str, Any] = {
        "routing_branch": branch,
        "raw_total_bytes": total_raw_bytes,
        "local_architect": arch_model,
        "local_critic": critic_model,
        "cross_family_critic": arch_model != critic_model,
        "cloud_draft_model": config.cloud_draft_model,
        "cloud_heal_model": config.cloud_heal_model,
        "critic_status": "ok",
        "heal_reverted": False,
    }

    pre_loaded = loc.snapshot_loaded()
    models_used_this_run: set[str] = set()
    verification_status = "unverified"
    try:
        if actually_compress:
            full_spec, used_arch, s2_sec, slice_cov = _stage_local_compress(
                prompt, documents, loc, arch_model, critic_model, config
            )
            models_used_this_run.add(used_arch)
            metrics["stage2_local_sec"] = s2_sec
            metrics["stage2_model"] = used_arch
            metrics["stage2_spec_bytes"] = len(full_spec.encode("utf-8"))
            metrics["stage2_slice_coverage_pct"] = slice_cov

            t1 = time.perf_counter()
            s3_user = f"{prompt}\n\nGROUND-TRUTH COMPRESSED SPEC & VERBATIM ANCHORS:\n{full_spec}"
            draft_text, _, _ = cld.chat(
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
        else:
            metrics["stage2_local_sec"] = 0.0
            metrics["stage2_spec_bytes"] = 0
            t1 = time.perf_counter()
            raw_bundle = "\n\n".join(f"=== FILE: {p.name} ===\n{txt}\n=== END FILE ===" for p, txt in documents)
            s3_user = f"{prompt}\n\nATTACHED SOURCES:\n{raw_bundle}" if raw_bundle else prompt
            draft_text, _, _ = cld.chat(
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

        # Stage 3.5 + 4: Fail-closed `verification_status` when critic fails
        try:
            critic_out, used_critic, s4_sec, audit_cov = _stage_critic(
                prompt, draft_text, documents, loc, critic_model, arch_model, config
            )
            models_used_this_run.add(used_critic)
            metrics["stage4_local_critic_sec"] = s4_sec
            metrics["stage4_critic_model"] = used_critic
            metrics["audit_coverage_pct"] = audit_cov
            is_clean = _parse_strict_verdict(critic_out) and (audit_cov >= 100.0)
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
            final_text, heal_in_bytes, s5_sec, reverted = _stage_heal(
                prompt, draft_text, critic_out, documents, cld, config
            )
            metrics["stage5_cloud_heal_sec"] = s5_sec
            metrics["stage5_cloud_in_bytes"] = heal_in_bytes
            metrics["heal_reverted"] = reverted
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
        # P1-4 fix: unload strictly models used by THIS run that were not pre-loaded
        if not config.keep_warm and pre_loaded is not None and models_used_this_run:
            loc.unload_models(only_models=list(models_used_this_run), exclude=pre_loaded)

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
