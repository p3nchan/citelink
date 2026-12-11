"""H1a pool index and retriever.

Hex-encoded tokens, BM25 over the complete match set, ordering by (score
rounded to 6 decimals desc, record_id asc), depth 40, title-first interleave.
The FTS5 index is the production engine; ``reference_ranking`` is the
pure-Python oracle.
"""

from __future__ import annotations

import hashlib
import heapq
import math
import os
import sqlite3
import tempfile
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from .fieldeq import author_query, hex_token, record_tokens, title_query

K1, B, K_DEFAULT, DEPTH = 1.2, 0.75, 20, 40
IDF_FLOOR = 1e-6
_ROW_COLUMNS = ("record_id", "title_zh", "title_en", "author", "year", "school", "dept")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _fts5_source_id(connection: sqlite3.Connection) -> str:
    return connection.execute("SELECT fts5_source_id()").fetchone()[0]


def _doc_text(row: Mapping) -> str:
    return " ".join(hex_token(t) for t in record_tokens(row))


def build_pool_index_from_rows(rows: Iterable[Mapping], out_sqlite) -> dict:
    """Write a pool index for ``rows`` (rowid = row["rid"] if present, else 1, 2,...)."""

    out = Path(out_sqlite)
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(dir=out.parent, prefix=f".{out.name}.", suffix=".tmp")
    os.close(descriptor)
    temporary = Path(temporary_name)
    temporary.unlink()
    started = time.monotonic()
    try:
        connection = sqlite3.connect(temporary)
        try:
            connection.executescript(
                "CREATE VIRTUAL TABLE docs USING fts5(toks, record_id UNINDEXED, tokenize='unicode61');"
                "CREATE TABLE meta(k TEXT PRIMARY KEY, v TEXT);"
            )
            n_docs = n_tokens = n_empty = 0
            with connection:
                for position, row in enumerate(rows, 1):
                    text = _doc_text(row)
                    rowid = row.get("rid", position)
                    connection.execute(
                        "INSERT INTO docs(rowid, toks, record_id) VALUES (?, ?, ?)",
                        (rowid, text, row["record_id"]),
                    )
                    n_docs += 1
                    count = len(text.split()) if text else 0
                    n_tokens += count
                    n_empty += count == 0
                connection.execute("INSERT INTO docs(docs) VALUES ('optimize')")
                info = {
                    "n_docs": n_docs,
                    "n_tokens": n_tokens,
                    "n_empty_docs": n_empty,
                    "avgdl": n_tokens / n_docs if n_docs else 0.0,
                    "sqlite_version": sqlite3.sqlite_version,
                    "fts5_source_id": _fts5_source_id(connection),
                    "k1": K1,
                    "b": B,
                    "token_encoding": "t + utf8 hex",
                }
                connection.executemany(
                    "INSERT INTO meta(k, v) VALUES (?, ?)", [(k, str(v)) for k, v in info.items()]
                )
        finally:
            connection.close()
        os.replace(temporary, out)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise
    info["seconds"] = round(time.monotonic() - started, 3)
    info["bytes"] = out.stat().st_size
    info["sha256"] = _sha256(out)
    return info


def build_pool_index(ndltd_sqlite, out_sqlite) -> dict:
    """Build the pool index from the frozen NDLTD sqlite (read-only), rowid = rid."""

    source = sqlite3.connect(f"file:{Path(ndltd_sqlite).resolve()}?mode=ro", uri=True)
    source.row_factory = sqlite3.Row
    try:
        cursor = source.execute(f"SELECT rid, {', '.join(_ROW_COLUMNS)} FROM records ORDER BY rid")
        info = build_pool_index_from_rows((dict(row) for row in cursor), out_sqlite)
    finally:
        source.close()
    info["source_sha256"] = _sha256(Path(ndltd_sqlite))
    return info


def _order(scored: Iterable[tuple[str, float]], depth: int) -> list[tuple[str, float]]:
    """Positivity on the raw score, then (round 6 desc, record_id asc), cut to depth."""

    kept = ((rid, round(raw, 6)) for rid, raw in scored if raw > 0)
    return heapq.nsmallest(depth, kept, key=lambda item: (-item[1], item[0]))


class PoolIndex:
    def __init__(self, path) -> None:
        self.path = Path(path)
        self.connection = sqlite3.connect(f"file:{self.path.resolve()}?mode=ro", uri=True)

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "PoolIndex":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def versions(self) -> dict:
        return {
            "sqlite_version": sqlite3.sqlite_version,
            "fts5_source_id": _fts5_source_id(self.connection),
        }

    def df(self, token: str) -> int:
        """Number of documents containing the plain ``token``."""

        return self.connection.execute(
            "SELECT count(*) FROM docs WHERE docs MATCH ?", (f'"{hex_token(token)}"',)
        ).fetchone()[0]

    def ranking(self, query_tokens, depth=DEPTH) -> list[tuple[str, float]]:
        encoded = sorted({hex_token(t) for t in query_tokens})
        if not encoded:
            return []
        query = " OR ".join(f'"{t}"' for t in encoded)
        cursor = self.connection.execute(
            "SELECT record_id, -bm25(docs) FROM docs WHERE docs MATCH ?", (query,)
        )
        return _order(cursor, depth)

    def pool(self, values, k=K_DEFAULT, depth=DEPTH) -> list[str]:
        r_title = [rid for rid, _ in self.ranking(title_query(values), depth)]
        r_author = [rid for rid, _ in self.ranking(author_query(values), depth)]
        return interleave(r_title, r_author, k)


def interleave(r_title, r_author, k) -> list[str]:
    """Title-first round-robin by rank position, skipping taken IDs, cut to k."""

    out: list[str] = []
    seen: set[str] = set()
    for i in range(max(len(r_title), len(r_author))):
        for ranking in (r_title, r_author):
            if i < len(ranking) and ranking[i] not in seen:
                if len(out) >= k:
                    return out
                seen.add(ranking[i])
                out.append(ranking[i])
    return out[:k]


def _idf(n_docs: int, df: int) -> float:
    value = math.log((n_docs - df + 0.5) / (df + 0.5))
    return value if value > 0 else IDF_FLOOR


def reference_ranking(rows: Sequence[Mapping], query_tokens, depth) -> list[tuple[str, float]]:
    """Pure-Python BM25 oracle over the same hex tokens (math.fsum over sorted tokens)."""

    docs = [(row["record_id"], Counter(hex_token(t) for t in record_tokens(row))) for row in rows]
    encoded = sorted({hex_token(t) for t in query_tokens})
    if not docs or not encoded:
        return []
    n_docs = len(docs)
    lengths = [sum(tf.values()) for _, tf in docs]
    avgdl = sum(lengths) / n_docs
    df = {t: sum(1 for _, tf in docs if t in tf) for t in encoded}
    idf = {t: _idf(n_docs, df[t]) for t in encoded}
    scored = []
    for (rid, tf), dl in zip(docs, lengths):
        present = [t for t in encoded if t in tf]
        if not present:
            continue
        norm = K1 * (1 - B + B * dl / avgdl)
        scored.append(
            (rid, math.fsum(idf[t] * tf[t] * (K1 + 1) / (tf[t] + norm) for t in present))
        )
    return _order(scored, depth)


def reference_pool(rows: Sequence[Mapping], values, k=K_DEFAULT, depth=DEPTH) -> list[str]:
    r_title = [rid for rid, _ in reference_ranking(rows, title_query(values), depth)]
    r_author = [rid for rid, _ in reference_ranking(rows, author_query(values), depth)]
    return interleave(r_title, r_author, k)


__all__ = [
    "B",
    "DEPTH",
    "K1",
    "K_DEFAULT",
    "PoolIndex",
    "build_pool_index",
    "build_pool_index_from_rows",
    "interleave",
    "reference_pool",
    "reference_ranking",
]
