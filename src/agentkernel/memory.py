"""Memory: a context-window manager for the live conversation plus a persistent, searchable store."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from .types import Message

# ---------------------------------------------------------------------------
# Short-term: keep the conversation inside a token budget without breaking tool-call pairs
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Cheap token estimate (about 4 characters per token). Good enough for budgeting."""
    return max(1, len(text) // 4)


def _message_tokens(message: Message) -> int:
    total = estimate_tokens(message.content) if message.content else 0
    for call in message.tool_calls:
        total += estimate_tokens(call.name + json.dumps(call.arguments, default=str))
    return total + 4


class ConversationMemory:
    """Holds the full transcript and serves a trimmed `window()` for each model call.

    - The first message (the task) is always kept.
    - An assistant message that made tool calls and the tool results that answer it are one unit,
      kept or dropped together. Orphaning a tool result makes provider APIs reject the request.
    - Dropped units are replaced by a short note, or by `summarizer(dropped_messages)` if given.
    """

    def __init__(
        self,
        max_tokens: int = 8000,
        summarizer: Callable[[list[Message]], str] | None = None,
    ) -> None:
        self.max_tokens = max_tokens
        self.summarizer = summarizer
        self.messages: list[Message] = []

    def add(self, message: Message) -> None:
        self.messages.append(message)

    @staticmethod
    def _units(messages: list[Message]) -> list[list[Message]]:
        units: list[list[Message]] = []
        i = 0
        while i < len(messages):
            message = messages[i]
            if message.role == "assistant" and message.tool_calls:
                unit = [message]
                i += 1
                while i < len(messages) and messages[i].role == "tool":
                    unit.append(messages[i])
                    i += 1
                units.append(unit)
            else:
                units.append([message])
                i += 1
        return units

    def window(self) -> list[Message]:
        if not self.messages:
            return []
        pinned = [self.messages[0]]
        units = self._units(self.messages[1:])
        budget = self.max_tokens - sum(_message_tokens(m) for m in pinned)

        kept: list[list[Message]] = []
        used = 0
        for unit in reversed(units):
            cost = sum(_message_tokens(m) for m in unit)
            if kept and used + cost > budget:
                break
            kept.append(unit)
            used += cost
        kept.reverse()

        dropped_units = units[: len(units) - len(kept)]
        if not dropped_units:
            return list(self.messages)
        dropped = [m for unit in dropped_units for m in unit]
        note = (
            self.summarizer(dropped)
            if self.summarizer
            else f"[runtime note: {len(dropped)} earlier messages were trimmed to fit the context budget]"
        )
        return pinned + [Message("user", note)] + [m for unit in kept for m in unit]


# ---------------------------------------------------------------------------
# Long-term: SQLite store with BM25 keyword retrieval, isolated per namespace (user or tenant)
# ---------------------------------------------------------------------------

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have i in is it its of on or that the this to was "
    "were will with my our your".split()
)


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


@dataclass(frozen=True)
class MemoryHit:
    id: int
    text: str
    tags: tuple[str, ...]
    score: float
    created_at: float


class LongTermMemory:
    """Persistent notes the agent can save and recall. Every query is scoped to one namespace."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS memories ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, namespace TEXT NOT NULL, text TEXT NOT NULL, "
            "tags TEXT NOT NULL DEFAULT '[]', created_at REAL NOT NULL)"
        )
        self._db.execute("CREATE INDEX IF NOT EXISTS idx_ns ON memories(namespace)")
        self._db.commit()

    def add(self, namespace: str, text: str, tags: Iterable[str] = ()) -> int:
        text = text.strip()
        if not text:
            raise ValueError("memory text must not be empty")
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO memories(namespace, text, tags, created_at) VALUES (?, ?, ?, ?)",
                (namespace, text, json.dumps(list(tags)), time.time()),
            )
            self._db.commit()
            return int(cur.lastrowid)

    def count(self, namespace: str) -> int:
        with self._lock:
            row = self._db.execute(
                "SELECT COUNT(*) FROM memories WHERE namespace = ?", (namespace,)
            ).fetchone()
        return int(row[0])

    def delete(self, namespace: str, memory_id: int) -> bool:
        with self._lock:
            cur = self._db.execute(
                "DELETE FROM memories WHERE namespace = ? AND id = ?", (namespace, memory_id)
            )
            self._db.commit()
            return cur.rowcount > 0

    def search(self, namespace: str, query: str, k: int = 3) -> list[MemoryHit]:
        with self._lock:
            rows = self._db.execute(
                "SELECT id, text, tags, created_at FROM memories WHERE namespace = ?",
                (namespace,),
            ).fetchall()
        q_terms = set(_tokens(query))
        if not rows or not q_terms:
            return []

        docs = [(row, _tokens(row[1] + " " + " ".join(json.loads(row[2])))) for row in rows]
        n_docs = len(docs)
        avg_len = sum(len(toks) for _, toks in docs) / n_docs or 1.0
        doc_freq: Counter[str] = Counter()
        for _, toks in docs:
            doc_freq.update(set(toks) & q_terms)

        k1, b = 1.5, 0.75
        hits: list[MemoryHit] = []
        for (mid, text, tags, created), toks in docs:
            freqs = Counter(toks)
            score = 0.0
            for term in q_terms:
                tf = freqs.get(term, 0)
                if not tf:
                    continue
                idf = math.log(1 + (n_docs - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
                score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(toks) / avg_len))
            if score > 0:
                hits.append(MemoryHit(mid, text, tuple(json.loads(tags)), score, created))
        hits.sort(key=lambda h: (-h.score, -h.created_at))
        return hits[: max(1, k)]

    def close(self) -> None:
        with self._lock:
            self._db.close()
