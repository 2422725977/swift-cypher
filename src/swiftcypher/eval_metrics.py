"""Two-track fair Cypher extraction, normalization, and structural F1 metrics."""

from __future__ import annotations

import re
from collections import Counter
from typing import Literal

from antlr4 import CommonTokenStream, InputStream, Token
from antlr4_cypher import CypherLexer

from swiftcypher.schema import CypherOutput, parse_model_output

_CYPHER_KEYWORDS = {
    "MATCH",
    "OPTIONAL",
    "WHERE",
    "WITH",
    "RETURN",
    "ORDER",
    "BY",
    "LIMIT",
    "SKIP",
    "UNWIND",
    "DISTINCT",
    "ASC",
    "ASCENDING",
    "DESC",
    "DESCENDING",
    "AND",
    "OR",
    "XOR",
    "NOT",
    "IN",
    "CONTAINS",
    "STARTS",
    "ENDS",
    "IS",
    "NULL",
    "TRUE",
    "FALSE",
    "CASE",
    "WHEN",
    "THEN",
    "ELSE",
    "END",
    "AS",
    "COUNT",
    "SUM",
    "AVG",
    "MIN",
    "MAX",
    "COLLECT",
    "UNION",
    "ALL",
    "EXISTS",
}


def extract_cypher_candidate(
    raw_text: str,
    track: Literal["native_raw", "structured_json"],
) -> tuple[CypherOutput, bool]:
    """Extract CypherOutput fairly for either native_raw specialists or strict structured_json track.

    Returns (parsed_output, is_strict_json_valid).
    """
    if not raw_text or not raw_text.strip():
        return CypherOutput(plan="", answerable=True, cypher=""), False

    try:
        strict_out = parse_model_output(raw_text, allow_raw_fallback=False)
        return strict_out, True
    except Exception:
        pass

    if track == "native_raw":
        try:
            raw_out = parse_model_output(raw_text, allow_raw_fallback=True)
            return raw_out, False
        except Exception:
            pass

    return CypherOutput(plan="", answerable=True, cypher=""), False


def normalize_cypher(cypher: str) -> str:
    """Canonicalize Cypher whitespace, trailing semicolons, quotes, and keyword casing."""
    if not cypher or not cypher.strip():
        return ""
    q = cypher.strip().rstrip(";").strip()
    lexer = CypherLexer(InputStream(q))
    lexer.removeErrorListeners()
    stream = CommonTokenStream(lexer)
    stream.fill()
    symbolic = CypherLexer.symbolicNames

    parts: list[str] = []
    for tok in stream.tokens:
        if tok.type == Token.EOF or tok.channel != Token.DEFAULT_CHANNEL:
            continue
        sym = symbolic[tok.type] if 0 <= tok.type < len(symbolic) else ""
        txt = tok.text or ""
        if sym == "SP" or not txt.strip():
            if parts and parts[-1] != " ":
                parts.append(" ")
            continue
        if (txt.startswith('"') and txt.endswith('"')) and "'" not in txt[1:-1]:
            txt = "'" + txt[1:-1] + "'"
        elif txt.upper() in _CYPHER_KEYWORDS:
            txt = txt.upper()
        parts.append(txt)

    joined = "".join(parts).strip()
    # Canonicalize spaces around punctuation for fair exact comparison
    joined = re.sub(r"\s*([,()\[\]{}:.<>=+-])\s*", r"\1", joined)
    # Restore space after keywords before identifiers/parens when needed
    joined = re.sub(r"\b(MATCH|WHERE|WITH|RETURN|LIMIT|SKIP|UNWIND|AS|AND|OR|NOT|IN|CONTAINS)\b", r" \1 ", joined)
    joined = re.sub(r"\s+", " ", joined).strip()
    return joined


_NODE_VAR_LBL_RE = re.compile(r"\(\s*([A-Za-z_][A-Za-z0-9_]*)?\s*:\s*`?([A-Za-z_][A-Za-z0-9_ ]*)`?")
_FWD_EDGE_RE = re.compile(
    r"\(\s*([A-Za-z_][A-Za-z0-9_]*)?(?:\s*:\s*`?([A-Za-z_][A-Za-z0-9_ ]*)`?)?[^)]*\)"
    r"\s*-\s*\[\s*[A-Za-z0-9_]*\s*:\s*`?([A-Za-z_][A-Za-z0-9_]*)`?[^\]]*\]\s*->\s*"
    r"\(\s*([A-Za-z_][A-Za-z0-9_]*)?(?:\s*:\s*`?([A-Za-z_][A-Za-z0-9_ ]*)`?)?[^)]*\)"
)
_REV_EDGE_RE = re.compile(
    r"\(\s*([A-Za-z_][A-Za-z0-9_]*)?(?:\s*:\s*`?([A-Za-z_][A-Za-z0-9_ ]*)`?)?[^)]*\)"
    r"\s*<-\s*\[\s*[A-Za-z0-9_]*\s*:\s*`?([A-Za-z_][A-Za-z0-9_]*)`?[^\]]*\]\s*-\s*"
    r"\(\s*([A-Za-z_][A-Za-z0-9_]*)?(?:\s*:\s*`?([A-Za-z_][A-Za-z0-9_ ]*)`?)?[^)]*\)"
)
_PROP_ACCESS_RE = re.compile(r"\.\s*`?([A-Za-z_][A-Za-z0-9_]*)`?")
_MAP_PROP_RE = re.compile(r"\{\s*`?([A-Za-z_][A-Za-z0-9_]*)`?\s*:")


def _extract_structural_bag(cypher: str) -> Counter[str]:
    bag: Counter[str] = Counter()
    if not cypher or not cypher.strip():
        return bag

    var_labels: dict[str, str] = {}
    for m in _NODE_VAR_LBL_RE.finditer(cypher):
        var_n, lbl = (m.group(1) or "").strip(), m.group(2).strip()
        bag[f"LBL:{lbl}"] += 1
        if var_n:
            var_labels[var_n] = lbl

    # Scan forward & reverse edges iteratively (including chained hops)
    pos = 0
    while True:
        m = _FWD_EDGE_RE.search(cypher, pos)
        if not m:
            break
        lv, ll, rt, rv, rl = m.groups()
        src_l = (ll or var_labels.get(lv or "", "?")).strip()
        dst_l = (rl or var_labels.get(rv or "", "?")).strip()
        bag[f"EDGE:{src_l}->{rt.strip()}->{dst_l}"] += 1
        right_p = cypher.rfind("(", m.start(), m.end())
        pos = right_p if right_p > m.start() else m.end()

    pos = 0
    while True:
        m = _REV_EDGE_RE.search(cypher, pos)
        if not m:
            break
        lv, ll, rt, rv, rl = m.groups()
        dst_l = (ll or var_labels.get(lv or "", "?")).strip()
        src_l = (rl or var_labels.get(rv or "", "?")).strip()
        bag[f"EDGE:{src_l}->{rt.strip()}->{dst_l}"] += 1
        right_p = cypher.rfind("(", m.start(), m.end())
        pos = right_p if right_p > m.start() else m.end()

    for m in _PROP_ACCESS_RE.finditer(cypher):
        bag[f"PROP:{m.group(1)}"] += 1
    for m in _MAP_PROP_RE.finditer(cypher):
        bag[f"PROP:{m.group(1)}"] += 1

    up = cypher.upper()
    for kw in ("WHERE", "WITH", "OPTIONAL", "ORDER", "DESC", "LIMIT", "DISTINCT", "COUNT", "SUM", "AVG", "MIN", "MAX", "COLLECT"):
        if re.search(rf"\b{kw}\b", up):
            bag[f"KW:{kw}"] += 1

    return bag


def compute_structural_f1(gold_cypher: str, pred_cypher: str) -> float:
    """Compute structural Cypher F1 sensitive to labels, canonical edge direction, properties, and clauses."""
    if not gold_cypher.strip() and not pred_cypher.strip():
        return 1.0
    if not gold_cypher.strip() or not pred_cypher.strip():
        return 0.0
    if normalize_cypher(gold_cypher) == normalize_cypher(pred_cypher):
        return 1.0

    g_bag = _extract_structural_bag(gold_cypher)
    p_bag = _extract_structural_bag(pred_cypher)
    if not g_bag and not p_bag:
        return 0.0

    overlap = sum((g_bag & p_bag).values())
    total = sum(g_bag.values()) + sum(p_bag.values())
    return (2.0 * overlap / total) if total > 0 else 0.0
