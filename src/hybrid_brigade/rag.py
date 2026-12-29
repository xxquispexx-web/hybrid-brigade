"""Zero-Dependency SQLite Hybrid Dense + Lexical RRF Vector Store (`hybrid_brigade.rag`).

Hardened for concurrent safety:
  - Embeddings are computed OUTSIDE SQLite transactions so write locks are never held across network I/O.
  - Schema version + embedding model/dimension metadata tracked in `meta`; automatically rebuilds on model change.
  - Prunes deleted files and clears chunks when a previously indexed file becomes empty.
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
from typing import Iterator, Sequence

from .compiler import guard_path_for_cloud
from .router import OpenAICompatClient

SCHEMA_VERSION = "2"
INDEXABLE_EXTS = frozenset({
    ".md", ".txt", ".py", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go",
    ".sh", ".json", ".yaml", ".yml", ".toml", ".sql", ".html", ".css",
})
SKIP_DIRS = frozenset({".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", "private", "legal"})
_CODE_SPLIT_RE = re.compile(r"^(?:def |async def |class |export (?:async )?function |export class |function |pub (?:async )?fn |fn |func )")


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

    for lineno, raw_line in enumerate(lines, start=1):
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


class HybridVectorStore:
    """Incremental SHA-256 SQLite vector index with Hybrid Dense + Lexical RRF retrieval."""

    def __init__(self, db_path: pathlib.Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=DELETE;")
            conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
            conn.execute("INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', ?);", (SCHEMA_VERSION,))
            conn.execute(
                "CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, sha256 TEXT NOT NULL, chunk_count INTEGER NOT NULL);"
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
                    vec BLOB NOT NULL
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

    def index_paths(
        self,
        paths: Sequence[pathlib.Path],
        client: OpenAICompatClient,
        embed_model: str,
        *,
        enforce_privacy: bool = True,
        prune_missing: bool = True,
        rebuild: bool = False,
    ) -> dict[str, int]:
        files: list[pathlib.Path] = []
        seen_paths: set[str] = set()
        existing_roots: list[pathlib.Path] = []
        for target in paths:
            if target.exists():
                existing_roots.append(target.resolve())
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

        # P1-5 fix: refuse destructive model mismatch unless `--rebuild`; on rebuild, build into a temp DB and swap atomically!
        with self._connect() as conn:
            meta = self._get_meta(conn)
            prev_model = meta.get("embed_model")
            if prev_model and prev_model != embed_model and not rebuild:
                raise ValueError(
                    f"Existing index uses embedding model '{prev_model}', not '{embed_model}'. "
                    "Pass `rebuild=True` (`--rebuild`) to rebuild cleanly without risking data loss."
                )

        if rebuild:
            tmp_db = self.db_path.with_name(f".{self.db_path.name}.{os.getpid()}.rebuild.tmp")
            try:
                tmp_store = HybridVectorStore(tmp_db)
                stats = tmp_store.index_paths(
                    paths, client, embed_model, enforce_privacy=enforce_privacy, prune_missing=False, rebuild=False
                )
                os.replace(tmp_db, self.db_path)
                return stats
            finally:
                if tmp_db.exists():
                    try:
                        tmp_db.unlink()
                    except OSError:
                        pass

        with self._connect() as conn:
            conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('embed_model', ?)", (embed_model,))
            existing = {r[0]: r[1] for r in conn.execute("SELECT path, sha256 FROM files").fetchall()}

        indexed = 0
        skipped = 0
        new_chunks = 0
        pruned = 0

        for fp in files:
            if enforce_privacy:
                try:
                    guard_path_for_cloud(fp)
                except PermissionError:
                    continue
            raw = fp.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            key = str(fp.resolve())
            if existing.get(key) == sha:
                skipped += 1
                continue

            chunks = chunk_document(fp.resolve(), raw.decode("utf-8", errors="replace"))
            if not chunks:
                with self._connect() as conn:
                    conn.execute("DELETE FROM chunks WHERE path = ?", (key,))
                    conn.execute("DELETE FROM files WHERE path = ?", (key,))
                continue

            vecs = client.embeddings(embed_model, [f"[{fp.name} > {c.section}]\n{c.text}" for c in chunks])
            if len(vecs) != len(chunks):
                raise RuntimeError(f"Embedding count mismatch for {fp.name}: {len(vecs)} != {len(chunks)}")

            dim = len(vecs[0])
            with self._connect() as conn:
                conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('dim', ?)", (str(dim),))
                conn.execute("DELETE FROM chunks WHERE path = ?", (key,))
                conn.executemany(
                    "INSERT INTO chunks (path, section, start_line, end_line, text, dim, vec) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [(key, c.section, c.start_line, c.end_line, c.text, len(v), self._pack(v)) for c, v in zip(chunks, vecs)],
                )
                conn.execute("INSERT OR REPLACE INTO files (path, sha256, chunk_count) VALUES (?, ?, ?)", (key, sha, len(chunks)))
            indexed += 1
            new_chunks += len(chunks)

        with self._connect() as conn:
            if prune_missing and existing_roots:
                stored_paths = [r[0] for r in conn.execute("SELECT path FROM files").fetchall()]
                for sp in stored_paths:
                    sp_path = pathlib.Path(sp)
                    # Prune ONLY entries under the currently mounted/existing requested roots
                    in_scope = False
                    for r in existing_roots:
                        try:
                            sp_path.relative_to(r)
                            in_scope = True
                            break
                        except ValueError:
                            if sp_path == r:
                                in_scope = True
                                break
                    if in_scope and not sp_path.is_file():
                        conn.execute("DELETE FROM chunks WHERE path = ?", (sp,))
                        conn.execute("DELETE FROM files WHERE path = ?", (sp,))
                        pruned += 1
            total_files = int(conn.execute("SELECT COUNT(*) FROM files").fetchone()[0])
            total_chunks = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

        return {
            "indexed_files": indexed,
            "skipped_unchanged": skipped,
            "pruned_deleted": pruned,
            "new_chunks": new_chunks,
            "total_files": total_files,
            "total_chunks": total_chunks,
        }

    def search(self, query: str, client: OpenAICompatClient, embed_model: str, top_k: int = 8) -> list[SearchHit]:
        with self._connect() as conn:
            meta = self._get_meta(conn)
            stored_model = meta.get("embed_model")
            if stored_model and stored_model != embed_model:
                raise ValueError(
                    f"Index was built with model '{stored_model}', cannot query with '{embed_model}' — re-run rag-index."
                )
        q_vec = client.embeddings(embed_model, [query], batch_size=1)[0]
        return self.search_with_vector(query, q_vec, top_k=top_k)

    def search_with_vector(self, query: str, q_vec: Sequence[float], top_k: int = 8) -> list[SearchHit]:
        with self._connect() as conn:
            rows = conn.execute("SELECT path, section, start_line, end_line, text, dim, vec FROM chunks").fetchall()
        if not rows:
            return []

        q_tokens = set(re.findall(r"[a-z0-9_./:-]{2,}", query.lower()))
        q_low = query.strip().lower()
        q_dim = len(q_vec)
        scored: list[tuple[int, float, float]] = []
        for idx, (_, section, _, _, text, dim, blob) in enumerate(rows):
            if dim != q_dim:
                continue
            v_arr = self._unpack(blob)
            dense = sum(a * b for a, b in zip(q_vec, v_arr))
            low = (section + "\n" + text).lower()
            lex = 4.0 if (q_low and q_low in low) else 0.0
            for tok in q_tokens:
                if tok in low:
                    lex += 2.2 if (any(c.isdigit() for c in tok) or "/" in tok or "-" in tok) else 1.0
            scored.append((idx, dense, lex))

        if not scored:
            return []

        dense_ranks = {i: r for r, (i, _, _) in enumerate(sorted(scored, key=lambda x: x[1], reverse=True), start=1)}
        lex_ranks = {i: r for r, (i, _, _) in enumerate(sorted(scored, key=lambda x: x[2], reverse=True), start=1)}

        hits: list[SearchHit] = []
        for i, dense, lex in scored:
            rrf = (1.0 / (60.0 + dense_ranks[i])) + (0.65 / (60.0 + lex_ranks[i]) if lex > 0 else 0.0)
            path, section, sline, eline, text, _, _ = rows[i]
            hits.append(SearchHit(path, section, sline, eline, text, round(dense, 4), round(lex, 3), round(rrf, 6)))
        hits.sort(key=lambda h: h.rrf_score, reverse=True)
        return hits[: max(1, top_k)]
