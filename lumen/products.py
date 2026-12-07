"""Find the product a shopkeeper means: a code, a misspelled code, or a name.

"FOODS_3_090", "foods 3 090", "hobbies-1-206", "la harissa", "yaout fraise" all
resolve in code, without the LLM. When several products fit equally well
("le lait": demi-écrémé, entier, concentré, infantile) the copilot asks which
one instead of guessing.
"""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

CODE = re.compile(r"\b(FOODS|HOUSEHOLD|HOBBIES)[\s_\-]*([1-3])[\s_\-]*(\d{3})\b", re.IGNORECASE)
STOPWORDS = set(
    "le la les l de du des d en au aux a un une mon ma mes ton ta tes ce cette ces pour et avec sur x "
    "paquet paquets boite boites bouteille bouteilles rouleaux pots litre litres unite unites "
    "produit produits article articles stock".split()
)
MIN_SCORE = 0.6


class ProductNotFound(LookupError):
    pass


class AmbiguousProduct(LookupError):
    def __init__(self, query: str, candidates: list[tuple[str, str]]):
        self.query, self.candidates = query, candidates
        names = ", ".join(f"{name} ({pid})" for pid, name in candidates)
        super().__init__(f"several products match {query!r}: {names}")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c)).replace("œ", "oe")
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def tokens(text: str) -> list[str]:
    return [t for t in normalize(text).split() if t not in STOPWORDS]


def find_code(text: str) -> str | None:
    m = CODE.search(text)
    return f"{m.group(1).upper()}_{m.group(2)}_{m.group(3)}" if m else None


def _token_match(q: str, n: str) -> bool:
    if q == n:
        return True
    if q.isdigit() or n[:1].isdigit():
        return n.startswith(q) or q.startswith(n)
    if len(q) <= 3 or len(n) <= 3:  # aa / aaa, sel / gel: short words must match exactly
        return False
    if n.startswith(q) or q.startswith(n):
        return True
    return SequenceMatcher(None, q, n).ratio() >= 0.85


def _score(query_tokens: list[str], name: str) -> tuple[float, int, int, float]:
    """Rank key: share of the query's words found in the name, exact or numeric matches,
    query hits the name's first word, share of the name covered. Numbers alone never select a product."""
    name_tokens = tokens(name)
    words = [q for q in query_tokens if not q.isdigit()]
    if not words or not name_tokens:
        return 0.0, 0, 0, 0.0
    precision = sum(any(_token_match(q, n) for n in name_tokens) for q in words) / len(words)
    exact = sum(q in name_tokens for q in words) + sum(
        any(_token_match(q, n) for n in name_tokens) for q in query_tokens if q.isdigit()
    )
    head = int(any(_token_match(q, name_tokens[0]) for q in words))
    coverage = sum(any(_token_match(q, n) for q in query_tokens) for n in name_tokens) / len(name_tokens)
    return precision, exact, head, coverage


def resolve(query: str, catalog: dict[str, str], aliases: dict[str, list[str]] | None = None) -> str:
    """Return the product code for `query`, given {code: name} and optional {code: [other names]}."""
    code = find_code(query)
    if code:
        if code not in catalog:
            raise ProductNotFound(f"unknown product code {code}")
        return code
    q = tokens(query)
    aliases = aliases or {}
    scored = []
    for pid, name in catalog.items():
        best = max(_score(q, text) for text in [name, *aliases.get(pid, [])])
        scored.append((best, pid))
    scored.sort(reverse=True)
    if not scored or scored[0][0][0] < MIN_SCORE:
        raise ProductNotFound(f"no product matches {query!r}")
    rank = scored[0][0][:3]
    top = [pid for s, pid in scored if s[:3] == rank]
    if len(top) > 1:
        full = [pid for s, pid in scored if s[:3] == rank and s[3] == 1.0]
        if len(full) == 1:  # the query names every word of exactly one product ("lait entier")
            return full[0]
        raise AmbiguousProduct(query, [(pid, catalog[pid]) for pid in top[:6]])
    return top[0]


_QUANTITY = re.compile(r"^x?\d")


def mentioned_products(text: str, catalog: dict[str, str]) -> set[str]:
    """Products named in a text, by code or by name (every word of the name, quantities only when
    two names share the same words, e.g. "Cahier 96 pages" / "Cahier 200 pages")."""
    found = {find_code(m.group(0)) for m in CODE.finditer(text)}
    words = set(tokens(text))
    keys = {pid: frozenset(t for t in tokens(name) if not _QUANTITY.match(t)) for pid, name in catalog.items()}
    counts: dict[frozenset, int] = {}
    for key in keys.values():
        counts[key] = counts.get(key, 0) + 1
    for pid, key in keys.items():
        need = set(tokens(catalog[pid])) if counts[key] > 1 else set(key)
        if need and need <= words:
            found.add(pid)
    return {f for f in found if f}
