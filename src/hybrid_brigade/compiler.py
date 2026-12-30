"""Deterministic Zero-Loss Context Compilers & Best-Effort Privacy Firewall (`hybrid_brigade.compiler`).

Pure Python stdlib (~20ms, $0 cloud tokens) components that prevent lossy summarization drift
and eliminate cross-model citation hallucinations:
  1. `slice_file_for_local`:         Section-Aware Markdown slicer preserving head, active priority sections
                                     (allocated fairly within budget), and tail — strictly bounded by `cap`.
  2. `extract_verbatim_anchors`:     Full-document deterministic extractor pinning IDs, URLs, CLI commands,
                                     dates, and release gates (prioritizing high-signal items before raw logs).
  3. `compute_anchor_coverage_gaps`: Full-document deterministic diff with reserved priority budget for
                                     prohibitions & compliance rules.
  4. `ground_critic_citations`:      Full-file unsliced verifier for every technical citation raised by local critic.
  5. `guard_path_for_cloud` / `guard_text_for_cloud`: Best-effort defense-in-depth secret & SSN firewall.
"""
from __future__ import annotations

import codecs
import pathlib
import re
from typing import Sequence

LOCAL_ONLY_MARKER = "HYBRID-" + "LOCAL-ONLY"


class PrivacyFirewallError(PermissionError):
    """Raised when the best-effort privacy firewall blocks sensitive content, NUL bytes, or paths."""


SENSITIVE_CONTENT_PATTERNS = [
    ("SSN-like pattern", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("Private key block", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----")),
    ("AWS Access Key ID", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("Google API key", re.compile(r"(?<![0-9A-Za-z_-])AIza[0-9A-Za-z_-]{35}(?![0-9A-Za-z_-])")),
    ("Google OAuth secret", re.compile(r"(?<![0-9A-Za-z_-])GOCSPX-[0-9A-Za-z_-]{20,}(?![0-9A-Za-z_-])")),
    ("Stripe live key", re.compile(r"(?<![0-9A-Za-z_-])(?:sk|rk)_live_[0-9A-Za-z]{16,}(?![0-9A-Za-z_-])")),
    (
        "API/OAuth/Git/Package token",
        re.compile(
            r"(?<![0-9A-Za-z_-])(?:sk-[A-Za-z0-9_-]{24,}|gh[pousr]_[A-Za-z0-9]{25,}|"
            r"github_pat_[A-Za-z0-9_]{30,}|glpat-[A-Za-z0-9_-]{20,}|"
            r"hf_[A-Za-z0-9]{25,}|npm_[A-Za-z0-9]{25,}|"
            r"xox[baprs]-[A-Za-z0-9-]{20,})(?![0-9A-Za-z_-])"
        ),
    ),
    ("JWT token", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
]

FORBIDDEN_PATH_RE = re.compile(
    r"(?:^|[\\/])(?:\.env(?:\.[^\\/]*)?|[^\\/]+\.env|secrets|[^\\/]*secret[^\\/]*\.(?:json|ya?ml)|"
    r"[^\\/]*credentials[^\\/]*\.json|\.aws[\\/]credentials|\.kube[\\/]config|\.git-credentials|"
    r"\.netrc|\.npmrc|id_(?:rsa|ed25519|ecdsa)(?:\.pub)?|[^\\/]+\.(?:pem|key|pfx|p12)|"
    r"private|legal)(?:[\\/]|$)",
    re.IGNORECASE,
)

# Ignore macOS system temp prefixes (`/private/tmp`, `/private/var/folders`) when checking `private` segment
_MACOS_SAFE_TMP_RE = re.compile(r"^/private/(?:tmp|var/folders)/", re.IGNORECASE)

_PRIORITY_MD_HEADING_RE = re.compile(
    r"^#{2,3}\s+.*(?:goal|locked|next step|blocker|risk|active|hard gate|current|open|pending|guardrail|status|constraint|requirement)",
    re.IGNORECASE,
)

_ANCHOR_ID_RE = re.compile(
    r"(?:(?:ID|Doc|Sheet|Folder|Draft|Template|Ticket|Issue|URL|https?://)[^\n]{0,40}\b[A-Za-z0-9_-]{20,}\b"
    r"|\b[A-Z]{2,8}-\d{2,6}(?:\.\.[A-Z]{0,8}-?\d{2,6})?\b|\b[A-Z]+\d+:[A-Z]+\d+\b)"
)

_ANCHOR_GATE_RE = re.compile(
    r"(?:BLOCKER|ACTIVE LOCK|Hard Gate|Pre-Release|DO NOT |NEVER |MUST NOT |HOLD |"
    r"20(?:2[6-9]|3\d)-\d{2}-\d{2}|\"[^\"]{4,60}\"\s*(?:->|to)\s*\"[^\"]{4,60}\"|"
    r"\bexit\s+[0-9]\b|\.env\b|SPF|DMARC|v=spf1|p=reject|\btest mode\b|\blive mode\b|localhost:|"
    r"FIPS\s*140|FIPS\s*20[345]|CNSA\s*2\.0|CVE-20\d{2}-\d{4,})",
    re.IGNORECASE,
)

_DATED_LOG_LINE_RE = re.compile(r"^\s*-\s+20\d{2}-\d{2}-\d{2}\s*:")
_MAX_SCAN_LINE_LEN = 4000


def clip_line(line: str, limit: int = 420) -> str:
    if len(line) <= limit:
        return line
    cut = line[: limit - 3].rsplit(" ", 1)[0]
    return (cut if len(cut) > limit // 2 else line[: limit - 3]) + "..."


def decode_text_bytes_safely(raw: bytes, source_label: str = "input") -> str:
    """BOM-aware safe text decoding (UTF-32, UTF-16LE/BE incl. BOM-less UTF-16, UTF-8) so secrets cannot hide behind NUL bytes."""
    # Check 4-byte UTF-32 BOMs BEFORE 2-byte UTF-16 BOMs (UTF-32-LE starts with \xff\xfe\x00\x00!)
    if raw.startswith(codecs.BOM_UTF32_LE) or raw.startswith(codecs.BOM_UTF32_BE):
        text = raw.decode("utf-32", errors="replace")
    elif raw.startswith(codecs.BOM_UTF16_LE) or raw.startswith(codecs.BOM_UTF16_BE):
        text = raw.decode("utf-16", errors="replace")
    elif raw.startswith(codecs.BOM_UTF8):
        text = raw.decode("utf-8-sig", errors="replace")
    else:
        sample = raw[:2048]
        if len(sample) >= 4 and (sample.count(0) > len(sample) * 0.25):
            even_nuls = sum(1 for i in range(0, len(sample), 2) if sample[i] == 0)
            odd_nuls = sum(1 for i in range(1, len(sample), 2) if sample[i] == 0)
            enc = "utf-16-be" if even_nuls > odd_nuls else "utf-16-le"
            try:
                text = raw.decode(enc, errors="strict")
            except UnicodeDecodeError:
                text = raw.decode("utf-8", errors="replace")
        else:
            text = raw.decode("utf-8", errors="replace")
    if "\x00" in text:
        raise PrivacyFirewallError(
            f"Privacy firewall blocked binary/NUL bytes remaining after decoding `{source_label}`."
        )
    return text


def guard_path_for_cloud(path: pathlib.Path) -> None:
    """Best-effort path firewall blocking secrets/keys/private/legal paths from cloud egress."""
    resolved = str(path.resolve())
    check_str = _MACOS_SAFE_TMP_RE.sub("/tmp/", resolved)
    if FORBIDDEN_PATH_RE.search(check_str):
        raise PrivacyFirewallError(f"Privacy firewall blocked sensitive path from cloud routing: {path.name}")


def guard_text_for_cloud(text: str, source_label: str = "input") -> None:
    """Best-effort content firewall blocking NUL bytes, `LOCAL_ONLY_MARKER`, SSNs, and API/key secrets from cloud egress."""
    if "\x00" in text:
        raise PrivacyFirewallError(f"Privacy firewall blocked NUL byte detected in {source_label}.")
    if LOCAL_ONLY_MARKER in text:
        raise PrivacyFirewallError(f"Privacy firewall blocked `{LOCAL_ONLY_MARKER}` provenance marker in {source_label}.")
    for label, pattern in SENSITIVE_CONTENT_PATTERNS:
        if pattern.search(text):
            raise PrivacyFirewallError(f"Privacy firewall blocked {label} detected in {source_label}.")


def slice_file_for_local(text: str, cap: int = 60_000, is_markdown: bool = True) -> str:
    """Section-Aware Slicer for oversized (>cap) files, strictly bounded to `<= cap` chars.

    Preserves top preamble, priority sections (`##`/`###` matching blockers/risks/constraints/goals)
    allocated fairly across sections within budget, and newest tail.
    """
    if len(text) <= cap:
        return text
    marker_reserve = 260
    usable = max(400, cap - marker_reserve)

    if not is_markdown or not re.search(r"(?m)^#{2,3}\s+", text):
        head_len = usable // 2
        tail_len = usable - head_len
        omitted_kb = max(1, (len(text) - usable) // 1024)
        return (
            text[:head_len].rstrip()
            + f"\n\n[...MIDDLE {omitted_kb} KB OMITTED; HEAD + TAIL PRESERVED...]\n\n"
            + text[-tail_len:].lstrip()
        )

    lines = text.splitlines(keepends=True)
    sections: list[tuple[str, str]] = []
    cur_heading = "__TOP__"
    cur_buf: list[str] = []
    for ln in lines:
        if re.match(r"^#{2,3}\s+", ln):
            sections.append((cur_heading, "".join(cur_buf)))
            cur_heading = ln.strip()
            cur_buf = [ln]
        else:
            cur_buf.append(ln)
    if cur_buf:
        sections.append((cur_heading, "".join(cur_buf)))

    top_budget = min(14_000, usable // 4)
    priority_budget = min(26_000, int(usable * 0.45))

    top_part = text[:top_budget].rstrip()
    prio_candidates = [
        (h, b.strip())
        for h, b in sections
        if h != "__TOP__"
        and _PRIORITY_MD_HEADING_RE.match(h)
        and b.strip()
        and not (b.strip()[:100] in top_part and b.strip()[-80:] in top_part)
    ]
    prio_candidates.sort(key=lambda hb: 0 if re.search(r"blocker|risk|next step|hard gate", hb[0], re.I) else 1)

    picked_priority: list[str] = []
    used_prio = 0
    dropped_headings: list[str] = []
    trunc_suffix = "\n[...section trimmed to budget...]"
    if prio_candidates:
        fair_share = max(600, priority_budget // len(prio_candidates))
        for heading, chunk in prio_candidates:
            remaining = priority_budget - used_prio
            if remaining < 200:
                dropped_headings.append(heading)
                continue
            allow = min(remaining, max(fair_share, len(chunk) if len(chunk) <= remaining else fair_share))
            if len(chunk) > allow:
                cut_lim = max(120, allow - len(trunc_suffix))
                cut = chunk[:cut_lim].rsplit("\n", 1)[0].rstrip()
                chunk = (cut if cut else chunk[:cut_lim]) + trunc_suffix
            picked_priority.append(chunk)
            used_prio += len(chunk) + 2

    prio_block = "\n\n".join(picked_priority)
    if dropped_headings:
        prio_block += f"\n\n[...Priority sections omitted by budget: {', '.join(dropped_headings[:6])}...]"

    tail_budget = max(200, usable - len(top_part) - len(prio_block))
    tail_part = text[-tail_budget:].lstrip() if tail_budget < len(text) else ""
    omitted_kb = max(1, (len(text) - len(top_part) - len(prio_block) - len(tail_part)) // 1024)

    pieces = [top_part]
    if prio_block:
        pieces.append(f"[...ACTIVE PRIORITY SECTIONS PRESERVED...]\n\n{prio_block}")
    if tail_part:
        pieces.append(f"[...MIDDLE ~{omitted_kb} KB ARCHIVE OMITTED; NEWEST TAIL PRESERVED...]\n\n{tail_part}")
    out = "\n\n".join(pieces)
    return out[:cap] if len(out) > cap else out


def extract_verbatim_anchors(file_texts: Sequence[tuple[pathlib.Path, str]], max_chars: int = 7500) -> str:
    """Full-document deterministic verbatim extractor pinning gates, IDs, CLI commands, and dates.

    Two-tier priority ensures high-signal blockers/IDs/commands are NEVER crowded out by verbose dated log lines.
    """
    sections: list[str] = []
    used = 0
    seen_lines: set[str] = set()

    for path, raw_text in file_texts:
        lines = raw_text.splitlines()
        high_prio: list[str] = []
        low_prio: list[str] = []
        in_fence = False
        fence_buf: list[str] = []
        fence_header = ""
        in_gate_section = False

        def _flush_fence() -> None:
            nonlocal fence_buf
            if not fence_buf:
                return
            clipped_lines = [clip_line(ln, 240) for ln in (fence_buf if len(fence_buf) <= 14 else (fence_buf[:12] + ["... (fence trimmed)", "```"]))]
            block = ((clip_line(fence_header, 200) + "\n") if fence_header else "") + "\n".join(clipped_lines)
            key = block.strip()
            if key not in seen_lines:
                seen_lines.add(key)
                high_prio.append(block)
            fence_buf = []

        for idx, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith("```"):
                if not in_fence:
                    in_fence = True
                    fence_buf = [line]
                    fence_header = next((lines[j].strip() for j in range(idx - 1, max(-1, idx - 4), -1) if lines[j].strip()), "")
                else:
                    fence_buf.append(line)
                    in_fence = False
                    _flush_fence()
                continue
            if in_fence:
                fence_buf.append(line)
                continue
            if re.match(r"^#{2,3}\s+", stripped):
                low_h = stripped.lower()
                in_gate_section = any(k in low_h for k in ("pre-release", "hard gate", "blocker", "locked decision", "constraint", "risk"))
                if in_gate_section and stripped not in seen_lines:
                    seen_lines.add(stripped)
                    high_prio.append(stripped)
                continue
            if not stripped:
                continue

            scan_str = stripped[:_MAX_SCAN_LINE_LEN]
            is_id_match = bool(_ANCHOR_ID_RE.search(scan_str))
            is_gate_match = in_gate_section or bool(_ANCHOR_GATE_RE.search(scan_str))
            is_cli_inline = bool(re.search(r"`(?:npm run |python |git |npx |cargo |pytest |docker |kubectl )", scan_str))
            if is_id_match or is_gate_match or is_cli_inline:
                is_active_lock = "ACTIVE LOCK" in scan_str.upper() or ("LOCK 20" in scan_str and "ACTIVE" in scan_str and "RELEASED" not in scan_str)
                clipped = clip_line(stripped, 520 if is_active_lock else 300)
                if clipped not in seen_lines:
                    seen_lines.add(clipped)
                    if is_active_lock:
                        high_prio.insert(0, clipped)
                    elif _DATED_LOG_LINE_RE.match(line) and not is_id_match and not is_cli_inline:
                        low_prio.append(clipped)
                    else:
                        high_prio.append(clipped)

        if in_fence and fence_buf:
            _flush_fence()

        picked = high_prio + low_prio[-10:]
        if not picked:
            continue
        files_left = max(1, len(file_texts) - len(sections))
        file_budget = max(800, (max_chars - used) // files_left)
        block_header = f"### Anchors from `{path.name}`\n"
        block_lines = [block_header]
        f_used = len(block_header)
        omitted = 0
        for item in picked:
            entry = item + "\n"
            if (f_used + len(entry) > file_budget) or (used + f_used + len(entry) > max_chars):
                omitted += 1
                continue
            block_lines.append(entry)
            f_used += len(entry)
        if omitted:
            note = f"*(+{omitted} additional anchors omitted by budget)*\n"
            if used + f_used + len(note) <= max_chars:
                block_lines.append(note)
                f_used += len(note)
        if len(block_lines) > 1:
            used += f_used
            sections.append("".join(block_lines))
        if used >= max_chars:
            break

    return "\n".join(sections).strip()


def _token_present(token: str, draft_low: str) -> bool:
    tl = token.strip().lower()
    if not tl:
        return True
    if re.fullmatch(r"[a-z0-9_-]+", tl):
        return bool(re.search(rf"(?<![a-z0-9_-]){re.escape(tl)}(?![a-z0-9_-])", draft_low))
    return tl in draft_low


def extract_gap_token_set(
    draft_text: str,
    raw_texts: Sequence[tuple[pathlib.Path, str]],
) -> tuple[set[str], set[str]]:
    """Uncapped full-document gap sets `(all_missing, critical_missing)` for exact post-heal regression detection."""
    draft_low = draft_text.lower()
    all_missing: set[str] = set()
    critical_missing: set[str] = set()

    re_file = re.compile(r"\b(?:[\w-]+/){0,8}[\w<>.-]{1,120}\.(?:md|html|tsx|ts|jsx|js|py|sh|ps1|json|yaml|yml|toml|sql|rs|go)\b")
    re_cli = re.compile(r"(?:npm run [\w:-]+|pytest\s+[\w./-]+|cargo\s+(?:test|build|check)\b|exit(?:\s+code)?\s+[0-9]\b)", re.IGNORECASE)
    re_url_id = re.compile(r"(?:https?://[^\s)`\">]+|http://localhost:\d+(?:/[^\s)`\">]*)?|\b[A-Z]{2,8}-\d{2,6}\b)")
    re_date = re.compile(r"\b(?:20(?:2[6-9]|3\d)-\d{2}-\d{2}|30[- ]day(?:s)?)\b", re.IGNORECASE)
    re_prohib = re.compile(r"\b(?:do not|don't|never|must not|prohibited)\s+[^.;\n]{4,75}", re.IGNORECASE)

    for _path, raw in raw_texts:
        for line in raw.splitlines():
            st = line.strip()[:_MAX_SCAN_LINE_LEN]
            if not st:
                continue
            m_p = re_prohib.search(st)
            if m_p:
                tok = m_p.group(0).strip().lower()
                if not _token_present(tok, draft_low):
                    all_missing.add(tok)
                    critical_missing.add(tok)
            for m in re_cli.findall(st):
                tok = m.strip().lower()
                if not _token_present(tok, draft_low):
                    all_missing.add(tok)
                    critical_missing.add(tok)
            for m in re_url_id.findall(st):
                tok = m.strip().lower()
                if not _token_present(tok, draft_low):
                    all_missing.add(tok)
                    critical_missing.add(tok)
            if not _DATED_LOG_LINE_RE.match(line):
                for m in re_date.findall(st):
                    tok = m.strip().lower()
                    if not _token_present(tok, draft_low):
                        all_missing.add(tok)
            for m in re_file.findall(st):
                if m.startswith("http") or len(m) < 5:
                    continue
                tok = m.strip().lower()
                if not _token_present(tok, draft_low):
                    all_missing.add(tok)
    return all_missing, critical_missing


def compute_anchor_coverage_gaps(
    draft_text: str,
    raw_texts: Sequence[tuple[pathlib.Path, str]],
    max_chars: int = 3800,
) -> str:
    """Full-document Deterministic Coverage Diff (scans 100% of raw sources, never sliced).

    Prohibitions & compliance rules are placed FIRST with reserved budget so they can never be starved.
    """
    draft_low = draft_text.lower()
    buckets: dict[str, list[str]] = {
        "Missing Prohibitions / Compliance Lines": [],
        "Missing CLI Commands / Exit Codes": [],
        "Missing URLs / IDs / Localhost": [],
        "Missing Explicit Dates / TTLs": [],
        "Missing Filenames / Configs": [],
    }
    seen: set[str] = set()

    def _add(bucket: str, token: str, ctx: str = "") -> None:
        key = token.strip().lower()
        if not key or key in seen or _token_present(key, draft_low):
            return
        seen.add(key)
        entry = f"`{token.strip()}`" + (f" — {clip_line(ctx.strip(), 140)}" if ctx else "")
        buckets[bucket].append(entry)

    re_file = re.compile(r"\b(?:[\w-]+/){0,8}[\w<>.-]{1,120}\.(?:md|html|tsx|ts|jsx|js|py|sh|ps1|json|yaml|yml|toml|sql|rs|go)\b")
    re_cli = re.compile(r"(?:npm run [\w:-]+|pytest\s+[\w./-]+|cargo\s+(?:test|build|check)\b|exit(?:\s+code)?\s+[0-9]\b)", re.IGNORECASE)
    re_url_id = re.compile(r"(?:https?://[^\s)`\">]+|http://localhost:\d+(?:/[^\s)`\">]*)?|\b[A-Z]{2,8}-\d{2,6}\b)")
    re_date = re.compile(r"\b(?:20(?:2[6-9]|3\d)-\d{2}-\d{2}|30[- ]day(?:s)?)\b", re.IGNORECASE)
    re_prohib = re.compile(r"\b(?:do not|don't|never|must not|prohibited)\s+[^.;\n]{4,75}", re.IGNORECASE)

    for path, raw in raw_texts:
        src_name = path.name
        for line in raw.splitlines():
            st = line.strip()[:_MAX_SCAN_LINE_LEN]
            if not st:
                continue
            m_p = re_prohib.search(st)
            if m_p:
                _add("Missing Prohibitions / Compliance Lines", m_p.group(0), f"{src_name}: {st}")
            for m in re_cli.findall(st):
                _add("Missing CLI Commands / Exit Codes", m, f"{src_name}: {st}")
            for m in re_url_id.findall(st):
                _add("Missing URLs / IDs / Localhost", m, f"in {src_name}")
            if not _DATED_LOG_LINE_RE.match(line):
                for m in re_date.findall(st):
                    _add("Missing Explicit Dates / TTLs", m, f"{src_name}: {st}")
            for m in re_file.findall(st):
                if m.startswith("http") or len(m) < 5:
                    continue
                _add("Missing Filenames / Configs", m, f"in {src_name}")

    out_lines: list[str] = []
    used = 0
    per_bucket_cap = max_chars // max(1, len(buckets))
    for bname, items in buckets.items():
        if not items:
            continue
        hdr = f"### {bname}\n"
        if used + len(hdr) > max_chars:
            break
        out_lines.append(hdr)
        used += len(hdr)
        b_used = len(hdr)
        shown = 0
        for it in items[:10]:
            ln = f"- {it}\n"
            if used + len(ln) > max_chars or b_used + len(ln) > per_bucket_cap + 250:
                break
            out_lines.append(ln)
            used += len(ln)
            b_used += len(ln)
            shown += 1
        rem = len(items) - shown
        if rem > 0:
            note = f"- *(+{rem} more omitted)*\n"
            if used + len(note) <= max_chars:
                out_lines.append(note)
                used += len(note)
    return "".join(out_lines).strip()


def ground_critic_citations(
    critic_text: str,
    raw_texts: Sequence[tuple[pathlib.Path, str]],
    max_chars: int = 6500,
) -> str:
    """Full-File Unsliced Verbatim Evidence Grounder for Stage 4 critic citations."""
    raw_tokens = re.findall(r"`([^`\n]{4,100})`", critic_text)
    candidates: list[str] = []
    seen_tok: set[str] = set()
    for tok in raw_tokens:
        t = re.sub(r"\s+", " ", tok.strip().replace('\\"', '"'))
        tl = t.lower()
        if tl in seen_tok or len(t) < 5:
            continue
        if any(
            ch in t
            for ch in (".md", ".ts", ".tsx", ".py", ".rs", ".go", ".json", ".yaml", ".sql", ".env", "npm run", "pytest", "localhost:", "/", "\\", "exit ", "POST-", "CVE-", "REL-", "BLOCKER-")
        ):
            seen_tok.add(tl)
            candidates.append(t)

    if not candidates:
        return ""

    indexed_lines: list[tuple[str, str, str]] = []
    for path, raw in raw_texts:
        for ln in raw.splitlines():
            s = ln.strip()
            if s:
                indexed_lines.append((path.name, s, re.sub(r"\s+", " ", s.lower())))

    source_names_low = {p.name.lower() for p, _ in raw_texts}
    out: list[str] = ["# Verbatim Raw-Source Grounding for Critic Citations (Full-File Search)\n"]
    used = len(out[0])
    for tok in candidates[:45]:
        tl = tok.lower()
        matches: list[str] = []
        for fname, line, low_line in indexed_lines:
            if tl in low_line:
                matches.append(f"  - [{fname}] {clip_line(line, 240)}")
                if len(matches) >= 2:
                    break
        if not matches and pathlib.Path(tok).name.lower() in source_names_low:
            matches.append(f"  - [{pathlib.Path(tok).name}] (attached raw source file)")
        if not matches:
            core = tok.split()[-1].strip("\"'`")
            if len(core) >= 6 and core.lower() != tl:
                cl = core.lower()
                for fname, line, low_line in indexed_lines:
                    if cl in low_line:
                        matches.append(f"  - [{fname}] {clip_line(line, 240)}")
                        if len(matches) >= 2:
                            break
        if matches:
            block = f"- **`{tok}`**:\n" + "\n".join(matches) + "\n"
        else:
            is_strict_artifact = bool(re.search(r"(?:\.(?:md|ts|tsx|py|json|yaml|sql|rs|go|env)\b|\b[A-Za-z0-9_-]{28,}\b)", tok))
            if not is_strict_artifact:
                continue
            block = f"- **`{tok}`**: *(exact artifact not found in full raw files — verify or omit silently)*\n"
        if used + len(block) > max_chars:
            break
        out.append(block)
        used += len(block)
    return "".join(out).strip() if len(out) > 1 else ""
