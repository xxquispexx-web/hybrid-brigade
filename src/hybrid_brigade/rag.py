"""Zero-Dependency SQLite Hybrid Dense + Lexical RRF Vector Store (`hybrid_brigade.rag`).

Production-hardened design (Schema v4):
  - Optional NumPy BLAS GEMV fast-path (`mat @ q_arr`) with automatic pure-Python stdlib fallback.
  - Tie-aware competition ranking + stopword filtering + word/leading-boundary lexical matching.
  - Whole-file content privacy scanning BEFORE chunking (`guard_text_for_cloud`), so files containing
    `LOCAL_ONLY_MARKER`, SSNs, or multi-chunk private keys automatically become sticky `local_only=1` across ALL chunks.
  - Persistent sticky privacy across files (`sticky_local_paths`), directory roots (`sticky_local_dirs`), AND
    exact content hashes (`sticky_local_hashes`), merged atomically inside `BEGIN IMMEDIATE` transactions.
  - Safe transactional `--rebuild`: builds in a temp DB, aborts on missing paths / failed files / 0 chunks,
    snapshots a `.bak` online backup of the live DB, and merges via `ATTACH` + `BEGIN IMMEDIATE` so live WAL
    readers are never disrupted and concurrent sticky commits are never lost.
  - Strict foreign-database guard requiring `meta.app == 'hybrid-brigade-rag'` before modifying any non-empty DB.
"""
from __future__ import annotations

import array
import contextlib
import dataclasses
import hashlib
import os
import pathlib
import re
import sqlite3
from typing import Any, Iterator, Sequence

from .compiler import PrivacyFirewallError, decode_text_bytes_safely, guard_path_for_cloud, guard_text_for_cloud
from .router import OpenAICompatClient

SCHEMA_VERSION = "4"
_APP_ID = "hybrid-brigade-rag"
INDEXABLE_EXTS = frozenset({
    ".md", ".txt", ".py", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go",
    ".sh", ".json", ".yaml", ".yml", ".toml", ".sql", ".html", ".css",
})
SKIP_DIRS = frozenset({
    ".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build",
    "private", "legal", "secrets",
})
_CODE_SPLIT_RE = re.compile(r"^(?:def |async def |class |export (?:async )?function |export class |function |pub (?:async )?fn |fn |func )")
_LEX_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "has", "have", "had", "not", "but", "you", "your", "can", "will", "all",
    "use", "into", "onto", "our", "out", "any", "how", "what", "when", "where",
    "who", "why", "its", "per", "via", "also", "only", "more", "than", "then",
    "is", "of", "to", "in", "on", "at", "by", "or", "an", "as", "be", "do",
    "if", "it", "no", "so", "up", "we",
})


class _ConcurrentModelChangeError(RuntimeError):
    """Raised if another writer changes `embed_model` mid-index."""


@dataclasses.dataclass
class DocChunk:
    path: str
    section: str
    start_line: int
    end_line: int
    text: str


@dataclasses.dataclass
class SearchHit:
    path: str
    section: str
    start_line: int
    end_line: int
    text: str
    dense_score: float
    lexical_score: float
    rrf_score: float
    local_only: bool = False


def _is_under_any_dir(target: pathlib.Path, dir_roots: Sequence[pathlib.Path]) -> bool:
    for root in dir_roots:
        try:
            target.relative_to(root)
            return True
        except ValueError:
            if target == root:
                return True
    return False


def _backup_sqlite_file(src_path: pathlib.Path, dst_path: pathlib.Path) -> None:
    """Create a WAL-consistent snapshot of a SQLite database using the native online backup API."""
    if not src_path.is_file():
        return
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists():
        dst_path.unlink()
    with contextlib.closing(sqlite3.connect(str(src_path), timeout=30.0)) as src_conn:
        with contextlib.closing(sqlite3.connect(str(dst_path), timeout=30.0)) as dst_conn:
            src_conn.backup(dst_conn)


def chunk_document(path: pathlib.Path, text: str, max_chars: int = 1800, overlap_lines: int = 3) -> list[DocChunk]:
    lines = text.splitlines()
    if not lines:
        return []
    is_md = path.suffix.lower() == ".md"
    chunks: list[DocChunk] = []
    cur_section = path.name
    buf: list[tuple[int, str]] = []
    buf_chars = 0

    def _flush() -> None:
        nonlocal buf, buf_chars
        if not buf:
            return
        body = "\n".join(ln for _, ln in buf).strip()
        if body:
            chunks.append(DocChunk(str(path), cur_section, buf[0][0], buf[-1][0], body))
        if overlap_lines > 0 and len(buf) > overlap_lines:
            buf = buf[-overlap_lines:]
            buf_chars = sum(len(ln) + 1 for _, ln in buf)
        else:
            buf = []
            buf_chars = 0

    pieces = (
        (n, ln[i : i + max_chars])
        for n, ln in enumerate(lines, start=1)
        for i in range(0, max(1, len(ln)), max_chars)
    )
    for lineno, raw_line in pieces:
        stripped = raw_line.strip()
        is_boundary = False
        if is_md and stripped.startswith(("# ", "## ", "### ")):
            is_boundary = True
            if buf and buf_chars > 200:
                _flush()
                buf, buf_chars = [], 0
            cur_section = stripped.lstrip("#").strip()[:120] or path.name
        elif not is_md and _CODE_SPLIT_RE.match(raw_line):
            is_boundary = True
            if buf and buf_chars > 300:
                _flush()
                buf, buf_chars = [], 0
            cur_section = stripped[:100]

        if not is_boundary and buf and (buf_chars + len(raw_line) + 1 > max_chars):
            _flush()
        buf.append((lineno, raw_line))
        buf_chars += len(raw_line) + 1

    if buf:
        body = "\n".join(ln for _, ln in buf).strip()
        if body:
            chunks.append(DocChunk(str(path), cur_section, buf[0][0], buf[-1][0], body))
    return chunks


def _tokenize_lexical(text: str) -> list[str]:
    toks: list[str] = []
    for raw in re.findall(r"[a-z0-9_./:-]{2,}", text.lower()):
        cleaned = raw.rstrip(".:/-")
        if len(cleaned) >= 2 and cleaned not in _LEX_STOPWORDS:
            toks.append(cleaned)
    return toks


def _lexical_score(query: str, query_tokens: Sequence[str], chunk_text: str, section: str) -> float:
    low = (section + "\n" + chunk_text).lower()
    score = 0.0
    q_clean = query.strip().lower()
    if len(q_clean) >= 4 and q_clean in low:
        score += 4.0
    uniq_tokens = set(query_tokens)
    if not uniq_tokens:
        return score
    hits = 0
    for tok in uniq_tokens:
        if len(tok) <= 3 and tok.isalpha():
            matched = bool(re.search(rf"\b{re.escape(tok)}\b", low))
        else:
            matched = bool(re.search(rf"(?<![a-z0-9_]){re.escape(tok)}", low))
        if matched:
            weight = 2.2 if (any(c.isdigit() for c in tok) or "/" in tok or "." in tok or "-" in tok) else 1.0
            score += weight
            hits += 1
    return score + (hits / max(1, len(uniq_tokens)))


def _compute_tied_ranks(scored: Sequence[tuple[int, float, float]], col: int) -> dict[int, int]:
    """Tie-aware competition ranking so equal scores never break arbitrarily by SQLite insertion order."""
    out: dict[int, int] = {}
    prev: float | None = None
    rank = 0
    for pos, row in enumerate(sorted(scored, key=lambda x: x[col], reverse=True), start=1):
        val = round(float(row[col]), 6)
        if prev is None or val != prev:
            rank = pos
            prev = val
        out[row[0]] = rank
    return out


def format_rag_hits_markdown(query: str, hits: Sequence[SearchHit], max_chars: int = 10_000) -> str:
    """Format top-K RAG hits cleanly with exact file:line citations (bounded <= max_chars)."""
    if not hits:
        return f"## Local RAG Context (query=`{query}`)\n\n*(0 matching chunks)*"
    parts = [f"## Local RAG Context (Hybrid RRF, query=`{query}`, top={len(hits)})\n"]
    used = len(parts[0])
    for i, h in enumerate(hits, start=1):
        fname = pathlib.Path(h.path).name
        hdr = (
            f"### Hit {i}: `{fname}` L{h.start_line}-L{h.end_line} — `{h.section}` "
            f"(dense={h.dense_score:.3f}, lex={h.lexical_score:.2f})\n"
        )
        rem = max_chars - used - len(hdr) - 16
        if rem < 200 and i > 1:
            break
        snippet = h.text if len(h.text) <= max(200, rem) else (h.text[: max(200, rem) - 24].rstrip() + "\n...[chunk trimmed]")
        block = f"{hdr}{snippet}\n"
        parts.append(block)
        used += len(block)
        if used >= max_chars:
            break
    return "\n".join(parts).strip()


class HybridVectorStore:
    """Incremental SHA-256 SQLite vector index with vectorized Hybrid Dense + Lexical RRF retrieval & sticky `local_only` provenance."""

    def __init__(self, db_path: pathlib.Path, *, read_only: bool = False) -> None:
        self.db_path = db_path
        if not read_only:
            self._ensure_schema()

    def _ensure_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        need_backup_ver: str | None = None
        with self._connect() as conn:
            conn.execute("PRAGMA busy_timeout=30000;")
            existing_tables = {
                r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            if existing_tables:
                if "meta" not in existing_tables:
                    raise ValueError(
                        f"Refusing to modify non-Hybrid-Brigade SQLite database at `{self.db_path}` (missing `meta` table)."
                    )
                try:
                    app_row = conn.execute("SELECT value FROM meta WHERE key = 'app'").fetchone()
                    ver_row = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
                except sqlite3.Error as exc:
                    raise ValueError(
                        f"Refusing to modify non-Hybrid-Brigade SQLite database at `{self.db_path}`: {exc}"
                    ) from exc
                if not app_row or app_row[0] != _APP_ID:
                    raise ValueError(
                        f"Refusing to modify non-Hybrid-Brigade SQLite database at `{self.db_path}` (unexpected `meta.app`)."
                    )
                cur_ver = ver_row[0] if ver_row else None
                if cur_ver is not None and str(cur_ver).isdigit() and int(cur_ver) > int(SCHEMA_VERSION):
                    raise ValueError(
                        f"Database `{self.db_path}` uses newer schema v{cur_ver} (supported <= v{SCHEMA_VERSION}). Upgrade hybrid-brigade."
                    )
                if cur_ver != SCHEMA_VERSION:
                    need_backup_ver = cur_ver or "legacy"

        if need_backup_ver is not None:
            _backup_sqlite_file(self.db_path, self.db_path.with_name(f"{self.db_path.name}.pre-v{SCHEMA_VERSION}.bak"))

        with self._connect() as conn:
            conn.execute("PRAGMA busy_timeout=30000;")
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
            conn.execute("CREATE TABLE IF NOT EXISTS sticky_local_paths (path TEXT PRIMARY KEY);")
            conn.execute("CREATE TABLE IF NOT EXISTS sticky_local_dirs (dir_path TEXT PRIMARY KEY);")
            conn.execute("CREATE TABLE IF NOT EXISTS sticky_local_hashes (sha256 TEXT PRIMARY KEY);")

            cur_ver_row = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
            cur_ver = cur_ver_row[0] if cur_ver_row else None
            if cur_ver != SCHEMA_VERSION:
                # Preserve existing sticky local_only provenance before migrating schema tables
                has_files = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='files'"
                ).fetchone()
                if has_files:
                    cols = {r[1] for r in conn.execute("PRAGMA table_info(files)").fetchall()}
                    if "local_only" in cols:
                        conn.execute("INSERT OR IGNORE INTO sticky_local_paths (path) SELECT path FROM files WHERE local_only = 1;")
                        if "sha256" in cols:
                            conn.execute("INSERT OR IGNORE INTO sticky_local_hashes (sha256) SELECT sha256 FROM files WHERE local_only = 1;")
                conn.execute("DROP TABLE IF EXISTS chunks;")
                conn.execute("DROP TABLE IF EXISTS files;")
                conn.execute("DELETE FROM meta;")
                conn.execute("INSERT INTO meta (key, value) VALUES ('schema_version', ?);", (SCHEMA_VERSION,))
                conn.execute("INSERT INTO meta (key, value) VALUES ('app', ?);", (_APP_ID,))

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS files (
                    path TEXT PRIMARY KEY,
                    sha256 TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    local_only INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    path TEXT NOT NULL,
                    section TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vec BLOB NOT NULL,
                    local_only INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path);")

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @contextlib.contextmanager
    def _connect_readonly(self) -> Iterator[sqlite3.Connection]:
        resolved = self.db_path.resolve()
        try:
            uri = resolved.as_uri() + "?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=15.0)
        except (ValueError, sqlite3.Error):
            conn = sqlite3.connect(str(resolved), timeout=15.0)
            conn.execute("PRAGMA query_only=ON;")
        try:
            yield conn
        finally:
            conn.close()

    @staticmethod
    def _pack(vec: Sequence[float]) -> bytes:
        return array.array("f", vec).tobytes()

    @staticmethod
    def _unpack(blob: bytes) -> array.array:
        arr = array.array("f")
        arr.frombytes(blob)
        return arr

    def _get_meta(self, conn: sqlite3.Connection) -> dict[str, str]:
        return {k: v for k, v in conn.execute("SELECT key, value FROM meta").fetchall()}

    def inspect(self) -> dict[str, Any]:
        """Read-only inspection of the vector index (`$0`, zero router calls)."""
        if not self.db_path.is_file():
            return {
                "exists": False,
                "db_path": str(self.db_path),
                "size_kb": 0.0,
                "files": 0,
                "chunks": 0,
                "local_only_files": 0,
                "local_only_chunks": 0,
                "sticky_dirs": 0,
                "embed_model": None,
                "dim": None,
                "schema_version": None,
            }
        try:
            with self._connect_readonly() as conn:
                meta = self._get_meta(conn)
                files_n = int(conn.execute("SELECT COUNT(*) FROM files").fetchone()[0])
                chunks_n = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
                lo_files = int(conn.execute("SELECT COUNT(*) FROM files WHERE local_only = 1").fetchone()[0])
                lo_chunks = int(conn.execute("SELECT COUNT(*) FROM chunks WHERE local_only = 1").fetchone()[0])
                has_dirs = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sticky_local_dirs'"
                ).fetchone()
                s_dirs = int(conn.execute("SELECT COUNT(*) FROM sticky_local_dirs").fetchone()[0]) if has_dirs else 0
            return {
                "exists": True,
                "db_path": str(self.db_path),
                "size_kb": round(self.db_path.stat().st_size / 1024.0, 1),
                "files": files_n,
                "chunks": chunks_n,
                "local_only_files": lo_files,
                "local_only_chunks": lo_chunks,
                "sticky_dirs": s_dirs,
                "embed_model": meta.get("embed_model"),
                "dim": int(meta["dim"]) if meta.get("dim") and str(meta["dim"]).isdigit() else None,
                "schema_version": meta.get("schema_version"),
            }
        except Exception as exc:
            return {
                "exists": True,
                "db_path": str(self.db_path),
                "error": str(exc),
                "size_kb": round(self.db_path.stat().st_size / 1024.0, 1),
                "files": 0,
                "chunks": 0,
                "local_only_files": 0,
                "local_only_chunks": 0,
                "sticky_dirs": 0,
                "embed_model": None,
                "dim": None,
                "schema_version": None,
            }

    def _merge_rebuilt_db(self, tmp_db: pathlib.Path) -> dict[str, int]:
        """Atomically merge rebuilt temp DB into the live WAL DB without disrupting readers or losing concurrent sticky flags."""
        _backup_sqlite_file(self.db_path, self.db_path.with_name(f"{self.db_path.name}.bak"))
        with contextlib.closing(sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)) as conn:
            conn.execute("PRAGMA busy_timeout=30000;")
            conn.execute("ATTACH DATABASE ? AS rebuild_src;", (str(tmp_db),))
            try:
                conn.execute("BEGIN IMMEDIATE;")
                try:
                    # Merge all sticky provenance from BOTH live DB (including concurrent commits) and rebuilt DB
                    conn.execute("INSERT OR IGNORE INTO sticky_local_paths (path) SELECT path FROM rebuild_src.sticky_local_paths;")
                    conn.execute("INSERT OR IGNORE INTO sticky_local_paths (path) SELECT path FROM files WHERE local_only = 1;")
                    conn.execute("INSERT OR IGNORE INTO sticky_local_dirs (dir_path) SELECT dir_path FROM rebuild_src.sticky_local_dirs;")
                    conn.execute("INSERT OR IGNORE INTO sticky_local_hashes (sha256) SELECT sha256 FROM rebuild_src.sticky_local_hashes;")
                    conn.execute("INSERT OR IGNORE INTO sticky_local_hashes (sha256) SELECT sha256 FROM files WHERE local_only = 1;")

                    sticky_dirs = [pathlib.Path(r[0]) for r in conn.execute("SELECT dir_path FROM sticky_local_dirs").fetchall()]

                    conn.execute("DELETE FROM chunks;")
                    conn.execute("DELETE FROM files;")
                    conn.execute("DELETE FROM meta;")
                    conn.execute("INSERT INTO meta (key, value) SELECT key, value FROM rebuild_src.meta;")
                    conn.execute(
                        """
                        INSERT INTO files (path, sha256, chunk_count, local_only)
                        SELECT path, sha256, chunk_count,
                               CASE WHEN local_only = 1
                                         OR path IN (SELECT path FROM sticky_local_paths)
                                         OR sha256 IN (SELECT sha256 FROM sticky_local_hashes)
                                    THEN 1 ELSE 0 END
                        FROM rebuild_src.files;
                        """
                    )
                    if sticky_dirs:
                        for fpath, fsha in conn.execute("SELECT path, sha256 FROM files WHERE local_only = 0").fetchall():
                            if _is_under_any_dir(pathlib.Path(fpath), sticky_dirs):
                                conn.execute("UPDATE files SET local_only = 1 WHERE path = ?", (fpath,))
                                conn.execute("INSERT OR IGNORE INTO sticky_local_paths (path) VALUES (?)", (fpath,))
                                conn.execute("INSERT OR IGNORE INTO sticky_local_hashes (sha256) VALUES (?)", (fsha,))

                    conn.execute(
                        """
                        INSERT INTO chunks (path, section, start_line, end_line, text, dim, vec, local_only)
                        SELECT c.path, c.section, c.start_line, c.end_line, c.text, c.dim, c.vec,
                               MAX(c.local_only, COALESCE((SELECT f.local_only FROM files f WHERE f.path = c.path), 0))
                        FROM rebuild_src.chunks c;
                        """
                    )
                    total_files = int(conn.execute("SELECT COUNT(*) FROM files").fetchone()[0])
                    total_chunks = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
                    conn.execute("COMMIT;")
                except Exception:
                    conn.execute("ROLLBACK;")
                    raise
            finally:
                conn.execute("DETACH DATABASE rebuild_src;")
        return {"total_files": total_files, "total_chunks": total_chunks}

    def index_paths(
        self,
        paths: Sequence[pathlib.Path],
        client: OpenAICompatClient,
        embed_model: str,
        *,
        enforce_privacy: bool = True,
        local_only: bool = False,
        prune_missing: bool = True,
        rebuild: bool = False,
    ) -> dict[str, Any]:
        missing_targets = [str(p) for p in paths if not p.exists()]
        if missing_targets and rebuild:
            raise FileNotFoundError(f"Rebuild aborted; missing input path(s): {', '.join(missing_targets)}")

        files: list[pathlib.Path] = []
        seen_paths: set[str] = set()
        existing_roots: list[pathlib.Path] = []
        local_only_dirs_to_add: list[str] = []
        for target in paths:
            if target.exists():
                resolved_target = target.resolve()
                existing_roots.append(resolved_target)
                if local_only and target.is_dir():
                    local_only_dirs_to_add.append(str(resolved_target))
            if target.is_file():
                key = str(target.resolve())
                if key not in seen_paths:
                    seen_paths.add(key)
                    files.append(target)
            elif target.is_dir():
                for root, dirs, fnames in os.walk(target):
                    dirs[:] = [d for d in sorted(dirs) if d not in SKIP_DIRS and not d.startswith(".")]
                    for fn in sorted(fnames):
                        p = pathlib.Path(root) / fn
                        if p.suffix.lower() in INDEXABLE_EXTS:
                            key = str(p.resolve())
                            if key not in seen_paths:
                                seen_paths.add(key)
                                files.append(p)

        with self._connect() as conn:
            meta = self._get_meta(conn)
            prev_model = meta.get("embed_model")
            prior_sticky_paths = {r[0] for r in conn.execute("SELECT path FROM sticky_local_paths").fetchall()}
            prior_sticky_paths.update(r[0] for r in conn.execute("SELECT path FROM files WHERE local_only = 1").fetchall())
            prior_sticky_dirs = {r[0] for r in conn.execute("SELECT dir_path FROM sticky_local_dirs").fetchall()}
            prior_sticky_hashes = {r[0] for r in conn.execute("SELECT sha256 FROM sticky_local_hashes").fetchall()}
            prior_sticky_hashes.update(r[0] for r in conn.execute("SELECT sha256 FROM files WHERE local_only = 1").fetchall())
            if prev_model and prev_model != embed_model and not rebuild:
                raise ValueError(
                    f"Existing index uses embedding model '{prev_model}', not '{embed_model}'. "
                    "Pass `rebuild=True` (`--rebuild`) to rebuild cleanly without risking data loss."
                )

        if rebuild:
            if not files:
                raise ValueError("Rebuild aborted: 0 indexable files found in provided paths.")
            tmp_db = self.db_path.with_name(f".{self.db_path.name}.{os.getpid()}.rebuild.tmp")
            try:
                tmp_store = HybridVectorStore(tmp_db)
                with tmp_store._connect() as tconn:
                    if prior_sticky_paths:
                        tconn.executemany(
                            "INSERT OR IGNORE INTO sticky_local_paths (path) VALUES (?)",
                            [(sp,) for sp in prior_sticky_paths],
                        )
                    if prior_sticky_dirs or local_only_dirs_to_add:
                        tconn.executemany(
                            "INSERT OR IGNORE INTO sticky_local_dirs (dir_path) VALUES (?)",
                            [(sd,) for sd in (prior_sticky_dirs | set(local_only_dirs_to_add))],
                        )
                    if prior_sticky_hashes:
                        tconn.executemany(
                            "INSERT OR IGNORE INTO sticky_local_hashes (sha256) VALUES (?)",
                            [(sh,) for sh in prior_sticky_hashes],
                        )
                stats = tmp_store.index_paths(
                    paths,
                    client,
                    embed_model,
                    enforce_privacy=enforce_privacy,
                    local_only=local_only,
                    prune_missing=False,
                    rebuild=False,
                )
                # Always persist any newly discovered sticky privacy flags into the live DB even if rebuild aborts!
                sticky_tables = (
                    ("sticky_local_paths", "path"),
                    ("sticky_local_dirs", "dir_path"),
                    ("sticky_local_hashes", "sha256"),
                )
                with tmp_store._connect() as tconn:
                    discovered = {t: tconn.execute(f"SELECT {c} FROM {t}").fetchall() for t, c in sticky_tables}
                with self._connect() as conn:
                    conn.execute("BEGIN IMMEDIATE;")
                    for t, c in sticky_tables:
                        if discovered[t]:
                            conn.executemany(f"INSERT OR IGNORE INTO {t} ({c}) VALUES (?)", discovered[t])
                if stats.get("failed_files"):
                    raise RuntimeError(
                        f"Rebuild aborted: {len(stats['failed_files'])} file(s) failed ({stats['failed_files'][0]}); "
                        "live index content untouched; privacy flags saved."
                    )
                if int(stats.get("total_chunks") or 0) <= 0:
                    raise RuntimeError("Rebuild aborted: 0 chunks indexed; live index content untouched; privacy flags saved.")
                with tmp_store._connect() as tconn:
                    tconn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                    tconn.execute("PRAGMA journal_mode=DELETE;")
                merged = self._merge_rebuilt_db(tmp_db)
                stats["total_files"] = merged["total_files"]
                stats["total_chunks"] = merged["total_chunks"]
                return stats
            finally:
                for p_clean in (tmp_db, pathlib.Path(str(tmp_db) + "-wal"), pathlib.Path(str(tmp_db) + "-shm")):
                    if p_clean.exists():
                        try:
                            p_clean.unlink()
                        except OSError:
                            pass

        # Persist sticky provenance BEFORE embedding so failed runs can never downgrade privacy
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('embed_model', ?)", (embed_model,))
            sticky_local = {r[0] for r in conn.execute("SELECT path FROM sticky_local_paths").fetchall()}
            sticky_local.update(r[0] for r in conn.execute("SELECT path FROM files WHERE local_only = 1").fetchall())
            sticky_dirs_set = {r[0] for r in conn.execute("SELECT dir_path FROM sticky_local_dirs").fetchall()}
            sticky_hashes = {r[0] for r in conn.execute("SELECT sha256 FROM sticky_local_hashes").fetchall()}
            sticky_hashes.update(r[0] for r in conn.execute("SELECT sha256 FROM files WHERE local_only = 1").fetchall())

            for d_str in local_only_dirs_to_add:
                sticky_dirs_set.add(d_str)
                conn.execute("INSERT OR IGNORE INTO sticky_local_dirs (dir_path) VALUES (?)", (d_str,))

            sticky_dir_paths = [pathlib.Path(d) for d in sticky_dirs_set]
            if local_only:
                sticky_local.update(str(f.resolve()) for f in files)
            for f in files:
                rf = f.resolve()
                if _is_under_any_dir(rf, sticky_dir_paths):
                    sticky_local.add(str(rf))

            for sp in sticky_local:
                conn.execute("INSERT OR IGNORE INTO sticky_local_paths (path) VALUES (?)", (sp,))
            if local_only and files:
                for f in files:
                    fk = str(f.resolve())
                    conn.execute("UPDATE files SET local_only = 1 WHERE path = ?", (fk,))
                    conn.execute("UPDATE chunks SET local_only = 1 WHERE path = ?", (fk,))
            existing = {r[0]: (r[1], int(r[2])) for r in conn.execute("SELECT path, sha256, local_only FROM files").fetchall()}

        indexed = 0
        skipped = 0
        skipped_missing = list(missing_targets)
        skipped_forbidden: list[str] = []
        new_chunks = 0
        pruned = 0
        failed_files: list[str] = []

        for fp in files:
            try:
                rf = fp.resolve()
                key = str(rf)
                prev = existing.get(key)
                file_local_only = (
                    1
                    if (
                        local_only
                        or key in sticky_local
                        or (prev and prev[1] == 1)
                        or _is_under_any_dir(rf, sticky_dir_paths)
                    )
                    else 0
                )
                if enforce_privacy and file_local_only == 0:
                    try:
                        guard_path_for_cloud(rf)
                    except PrivacyFirewallError:
                        if not local_only:
                            skipped_forbidden.append(fp.name)
                            continue
                        file_local_only = 1

                raw = fp.read_bytes()
                sha = hashlib.sha256(raw).hexdigest()
                if sha in sticky_hashes:
                    file_local_only = 1

                try:
                    text = decode_text_bytes_safely(raw, str(fp))
                except PrivacyFirewallError:
                    file_local_only = 1
                    text = raw.decode("utf-8", errors="replace").replace("\x00", "")

                # Whole-file privacy scan BEFORE chunking so multi-chunk secrets / LOCAL_ONLY_MARKER taint ALL chunks!
                if file_local_only == 0:
                    try:
                        guard_text_for_cloud(text, fp.name)
                    except PrivacyFirewallError:
                        file_local_only = 1

                if file_local_only == 1:
                    sticky_local.add(key)
                    sticky_hashes.add(sha)
                    with self._connect() as conn:
                        conn.execute("BEGIN IMMEDIATE;")
                        conn.execute("INSERT OR IGNORE INTO sticky_local_paths (path) VALUES (?)", (key,))
                        conn.execute("INSERT OR IGNORE INTO sticky_local_hashes (sha256) VALUES (?)", (sha,))
                        conn.execute("UPDATE files SET local_only = 1 WHERE path = ?", (key,))
                        conn.execute("UPDATE chunks SET local_only = 1 WHERE path = ?", (key,))

                if prev == (sha, file_local_only):
                    skipped += 1
                    continue

                chunks = chunk_document(rf, text)
                if not chunks:
                    with self._connect() as conn:
                        conn.execute("BEGIN IMMEDIATE;")
                        if file_local_only == 1:
                            conn.execute("INSERT OR IGNORE INTO sticky_local_paths (path) VALUES (?)", (key,))
                            conn.execute("INSERT OR IGNORE INTO sticky_local_hashes (sha256) VALUES (?)", (sha,))
                        conn.execute("DELETE FROM chunks WHERE path = ?", (key,))
                        conn.execute("DELETE FROM files WHERE path = ?", (key,))
                    continue

                vecs = client.embeddings(embed_model, [f"[{fp.name} > {c.section}]\n{c.text}" for c in chunks])
                if len(vecs) != len(chunks):
                    raise RuntimeError(f"Embedding count mismatch for {fp.name}: {len(vecs)} != {len(chunks)}")

                dim = len(vecs[0])
                with self._connect() as conn:
                    conn.execute("BEGIN IMMEDIATE;")
                    cur_m = conn.execute("SELECT value FROM meta WHERE key = 'embed_model'").fetchone()
                    if not cur_m or cur_m[0] != embed_model:
                        raise _ConcurrentModelChangeError("Embedding model changed concurrently; re-run rag-index.")
                    if (
                        conn.execute("SELECT 1 FROM sticky_local_paths WHERE path = ?", (key,)).fetchone()
                        or conn.execute("SELECT 1 FROM sticky_local_hashes WHERE sha256 = ?", (sha,)).fetchone()
                    ):
                        file_local_only = 1
                    else:
                        live_dirs = [pathlib.Path(r[0]) for r in conn.execute("SELECT dir_path FROM sticky_local_dirs").fetchall()]
                        if _is_under_any_dir(rf, live_dirs):
                            file_local_only = 1
                    if file_local_only == 1:
                        conn.execute("INSERT OR IGNORE INTO sticky_local_paths (path) VALUES (?)", (key,))
                        conn.execute("INSERT OR IGNORE INTO sticky_local_hashes (sha256) VALUES (?)", (sha,))
                    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('dim', ?)", (str(dim),))
                    conn.execute("DELETE FROM chunks WHERE path = ?", (key,))
                    conn.executemany(
                        "INSERT INTO chunks (path, section, start_line, end_line, text, dim, vec, local_only) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        [
                            (key, c.section, c.start_line, c.end_line, c.text, len(v), self._pack(v), file_local_only)
                            for c, v in zip(chunks, vecs)
                        ],
                    )
                    conn.execute(
                        "INSERT OR REPLACE INTO files (path, sha256, chunk_count, local_only) VALUES (?, ?, ?, ?)",
                        (key, sha, len(chunks), file_local_only),
                    )
                indexed += 1
                new_chunks += len(chunks)
            except _ConcurrentModelChangeError:
                raise
            except Exception as exc:
                failed_files.append(f"{fp.name}: {exc}")

        with self._connect() as conn:
            if prune_missing and existing_roots:
                stored_paths = [r[0] for r in conn.execute("SELECT path FROM files").fetchall()]
                for sp in stored_paths:
                    sp_path = pathlib.Path(sp)
                    if _is_under_any_dir(sp_path, existing_roots) and not sp_path.is_file():
                        conn.execute("DELETE FROM chunks WHERE path = ?", (sp,))
                        conn.execute("DELETE FROM files WHERE path = ?", (sp,))
                        pruned += 1
            total_files = int(conn.execute("SELECT COUNT(*) FROM files").fetchone()[0])
            total_chunks = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

        return {
            "indexed_files": indexed,
            "skipped_unchanged": skipped,
            "skipped_missing": skipped_missing,
            "skipped_forbidden": skipped_forbidden,
            "pruned_deleted": pruned,
            "failed_files": failed_files,
            "new_chunks": new_chunks,
            "total_files": total_files,
            "total_chunks": total_chunks,
        }

    def search(
        self,
        query: str,
        client: OpenAICompatClient,
        embed_model: str,
        top_k: int = 8,
        *,
        cloud_bound: bool = False,
    ) -> list[SearchHit]:
        if not self.db_path.is_file():
            raise FileNotFoundError(f"Vector index not found: {self.db_path}")
        with self._connect_readonly() as conn:
            meta = self._get_meta(conn)
            stored_model = meta.get("embed_model")
            if stored_model and stored_model != embed_model:
                raise ValueError(
                    f"Index was built with model '{stored_model}', cannot query with '{embed_model}' — re-run rag-index."
                )
        q_vec = client.embeddings(embed_model, [query], batch_size=1)[0]
        return self.search_with_vector(query, q_vec, top_k=top_k, cloud_bound=cloud_bound)

    def search_with_vector(
        self,
        query: str,
        q_vec: Sequence[float],
        top_k: int = 8,
        *,
        cloud_bound: bool = False,
    ) -> list[SearchHit]:
        if not self.db_path.is_file():
            return []
        with self._connect_readonly() as conn:
            if cloud_bound:
                ver = self._get_meta(conn).get("schema_version")
                if ver != SCHEMA_VERSION:
                    raise ValueError(
                        f"Index schema v{ver} is incompatible with required v{SCHEMA_VERSION} whole-file privacy scanning; "
                        "re-run rag-index before cloud-bound search."
                    )
            has_dirs = bool(
                conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='sticky_local_dirs'").fetchone()
            )
            has_hashes = bool(
                conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='sticky_local_hashes'").fetchone()
            )
            sticky_dirs = [pathlib.Path(r[0]) for r in conn.execute("SELECT dir_path FROM sticky_local_dirs").fetchall()] if has_dirs else []
            if has_hashes:
                rows = conn.execute(
                    "SELECT c.path, c.section, c.start_line, c.end_line, c.text, c.dim, c.vec, "
                    "MAX(c.local_only, "
                    "    EXISTS(SELECT 1 FROM sticky_local_paths s WHERE s.path = c.path), "
                    "    EXISTS(SELECT 1 FROM files f JOIN sticky_local_hashes h ON f.sha256 = h.sha256 WHERE f.path = c.path)) "
                    "FROM chunks c"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT c.path, c.section, c.start_line, c.end_line, c.text, c.dim, c.vec, "
                    "MAX(c.local_only, EXISTS(SELECT 1 FROM sticky_local_paths s WHERE s.path = c.path)) "
                    "FROM chunks c"
                ).fetchall()

        if cloud_bound:
            path_allowed_cache: dict[str, bool] = {}
            filtered = []
            for r in rows:
                if int(r[7]) != 0:
                    continue
                p_str = r[0]
                allowed = path_allowed_cache.get(p_str)
                if allowed is None:
                    p_obj = pathlib.Path(p_str)
                    if sticky_dirs and _is_under_any_dir(p_obj, sticky_dirs):
                        allowed = False
                    else:
                        try:
                            guard_path_for_cloud(p_obj)
                            allowed = True
                        except PrivacyFirewallError:
                            allowed = False
                    path_allowed_cache[p_str] = allowed
                if allowed:
                    filtered.append(r)
            rows = filtered

        if not rows:
            return []

        q_tokens = _tokenize_lexical(query)
        q_dim = len(q_vec)
        expected_nbytes = q_dim * 4

        try:
            import numpy as np

            q_arr = np.asarray(q_vec, dtype=np.float32)
            valid_indices: list[int] = []
            valid_blobs: list[bytes] = []
            for idx, (_p, _sec, _sl, _el, _txt, dim, blob, _lo) in enumerate(rows):
                if dim == q_dim and len(blob) == expected_nbytes:
                    valid_indices.append(idx)
                    valid_blobs.append(blob)
            scored: list[tuple[int, float, float]] = []
            if valid_blobs:
                mat = np.frombuffer(b"".join(valid_blobs), dtype=np.float32).reshape(len(valid_blobs), q_dim)
                dense_scores = mat @ q_arr
                for pos, idx in enumerate(valid_indices):
                    _, section, _, _, text, _, _, _ = rows[idx]
                    lex = _lexical_score(query, q_tokens, text, section)
                    scored.append((idx, float(dense_scores[pos]), lex))
        except ImportError:
            scored = []
            for idx, (_, section, _, _, text, dim, blob, _lo) in enumerate(rows):
                if dim != q_dim or len(blob) != expected_nbytes:
                    continue
                v_arr = self._unpack(blob)
                dense = sum(a * b for a, b in zip(q_vec, v_arr))
                lex = _lexical_score(query, q_tokens, text, section)
                scored.append((idx, dense, lex))

        if not scored:
            raise ValueError(f"Index `{self.db_path}` has 0 vectors matching query dimension {q_dim}; re-run rag-index.")

        dense_ranks = _compute_tied_ranks(scored, 1)
        lex_ranks = _compute_tied_ranks(scored, 2)

        hits: list[SearchHit] = []
        for i, dense, lex in scored:
            rrf = (1.0 / (60.0 + dense_ranks[i])) + (0.65 / (60.0 + lex_ranks[i]) if lex > 0 else 0.0)
            path, section, sline, eline, text, _, _, lo_flag = rows[i]
            hits.append(
                SearchHit(path, section, sline, eline, text, round(dense, 4), round(lex, 3), round(rrf, 6), local_only=bool(lo_flag))
            )
        hits.sort(key=lambda h: h.rrf_score, reverse=True)
        return hits[: max(1, top_k)]
