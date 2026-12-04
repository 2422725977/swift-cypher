"""Structured JSON contract, compact system prompt, and output recovery for SwiftCypher."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field

SYSTEM_PROMPT = """You are SwiftCypher, a read-only Text-to-Cypher engine for Neo4j, Memgraph, FalkorDB, and Kuzu.
Given a Graph Schema and Question (or a Validator Error to repair), return ONLY valid JSON matching:
{"plan": str, "answerable": bool, "cypher": str, "labels": [str], "rel_types": [str], "missing_info": [str]}
Rules:
1. Use ONLY node labels, relationship types, properties, and exact arrow directions (-> / <-) defined in the Schema.
2. Read-only queries only (MATCH/OPTIONAL MATCH/WITH/WHERE/RETURN/ORDER BY/LIMIT/UNWIND). Never emit CREATE/MERGE/SET/DELETE/DROP.
3. Keep "plan" empty ("") for routine queries; use <=60 chars only for 3+ hop pipelines, repairs, or refusals.
4. If required labels, relationships, or properties are missing from the Schema, set "answerable": false, "cypher": "", and list missing items in "missing_info"."""


class CypherOutput(BaseModel):
    """Canonical structured output contract for SwiftCypher."""

    plan: str = Field(default="", description="Empty for routine queries; <=60 chars for complex hops/repairs/refusals.")
    answerable: bool = Field(default=True, description="False when required schema elements or concrete targets are missing.")
    cypher: str = Field(default="", description="Executable read-only openCypher query, or empty string when unanswerable.")
    labels: list[str] = Field(default_factory=list, description="Node labels referenced in the query.")
    rel_types: list[str] = Field(default_factory=list, description="Relationship types referenced in the query.")
    missing_info: list[str] = Field(default_factory=list, description="Missing labels, relationships, properties, or identifiers.")


def export_json_schema() -> dict[str, Any]:
    """Export JSON Schema for constrained decoding in Ollama / llama-server / vLLM."""
    return CypherOutput.model_json_schema()


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json|cypher)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_CYPHER_START_RE = re.compile(
    r"^\s*(?:MATCH|OPTIONAL\s+MATCH|WITH|UNWIND|RETURN|CALL)\b",
    re.IGNORECASE,
)


def _escape_raw_control_chars_in_json_strings(text: str) -> str:
    """Escape raw newline/tab/CR characters that appear unescaped inside JSON string literals."""
    out: list[str] = []
    in_str = False
    escaped = False
    for ch in text:
        if escaped:
            out.append(ch)
            escaped = False
            continue
        if ch == "\\":
            out.append(ch)
            if in_str:
                escaped = True
            continue
        if ch == '"':
            in_str = not in_str
            out.append(ch)
            continue
        if in_str and ch in ("\n", "\r", "\t"):
            if ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            else:
                out.append("\\t")
            continue
        if ord(ch) < 32 and ch not in ("\n", "\r", "\t"):
            continue
        out.append(ch)
    return "".join(out)


def unescape_cypher_whitespace(cypher: str) -> str:
    """Convert literal '\\n', '\\r', '\\t' outside string quotes into real whitespace."""
    if "\\" not in cypher:
        return cypher
    out: list[str] = []
    in_quote: str | None = None
    i = 0
    n = len(cypher)
    while i < n:
        ch = cypher[i]
        if in_quote:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(cypher[i + 1])
                i += 2
                continue
            if ch == in_quote:
                in_quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            in_quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "\\" and i + 1 < n and cypher[i + 1] in ("n", "r", "t"):
            nxt = cypher[i + 1]
            out.append("\n" if nxt == "n" else (" " if nxt == "t" else ""))
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def strip_think_and_fences(raw: str) -> str:
    """Remove <think>...</think> blocks and outer markdown code fences."""
    cleaned = _THINK_RE.sub("", raw or "").strip()
    # Also handle truncated unclosed <think> prefix if followed by JSON brace
    if cleaned.lower().startswith("<think>"):
        brace_idx = cleaned.find("{")
        if brace_idx != -1:
            cleaned = cleaned[brace_idx:].strip()
    m = _FENCE_RE.search(cleaned)
    if m:
        return m.group(1).strip()
    return cleaned


def parse_model_output(raw: str, *, allow_raw_fallback: bool = False) -> CypherOutput:
    """Parse model output into CypherOutput with control-character and fence recovery."""
    if not raw or not raw.strip():
        raise ValueError("Empty model output")

    cleaned = strip_think_and_fences(raw)

    # Locate outermost JSON object if present
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = cleaned[start : end + 1]
        for attempt in (candidate, _escape_raw_control_chars_in_json_strings(candidate)):
            # Also strip trailing commas before } or ]
            normalized = re.sub(r",\s*([}\]])", r"\1", attempt)
            try:
                data = json.loads(normalized)
                if isinstance(data, dict):
                    # Normalize coerced fields safely
                    if data.get("cypher") is None:
                        data["cypher"] = ""
                    if data.get("plan") is None:
                        data["plan"] = ""
                    for list_key in ("labels", "rel_types", "missing_info"):
                        val = data.get(list_key)
                        if val is None:
                            data[list_key] = []
                        elif isinstance(val, str):
                            data[list_key] = [val] if val.strip() else []
                    out = CypherOutput.model_validate(data)
                    out.cypher = unescape_cypher_whitespace(out.cypher).strip().rstrip(";").strip()
                    if not out.answerable:
                        out.cypher = ""
                    return out
            except Exception:
                continue

    if allow_raw_fallback:
        # Strip optional leading "Cypher:" prefix emitted by raw specialist models
        raw_q = re.sub(r"^\s*cypher\s*:\s*", "", cleaned, flags=re.IGNORECASE).strip()
        raw_q = unescape_cypher_whitespace(raw_q).rstrip(";").strip()
        if raw_q and (_CYPHER_START_RE.match(raw_q) or "MATCH " in raw_q.upper() or "RETURN " in raw_q.upper()):
            return CypherOutput(
                plan="",
                answerable=True,
                cypher=raw_q,
                labels=[],
                rel_types=[],
                missing_info=[],
            )
        # Check explicit natural-language refusal in raw models
        lower_q = raw_q.lower()
        if any(
            phrase in lower_q
            for phrase in (
                "cannot answer",
                "not in the schema",
                "missing from the schema",
                "unanswerable",
                "does not contain",
                "无法回答",
                "不存在",
                "未包含",
            )
        ) and "match " not in lower_q:
            return CypherOutput(
                plan="raw_refusal",
                answerable=False,
                cypher="",
                labels=[],
                rel_types=[],
                missing_info=["unspecified"],
            )

    raise ValueError(f"Failed to parse structured CypherOutput from: {raw[:200]!r}")


def build_generate_messages(schema_text: str, question: str) -> list[dict[str, str]]:
    """Construct standard 2-turn ChatML messages for Text-to-Cypher generation."""
    user_content = f"Graph Schema:\n{schema_text.strip()}\n\nQuestion:\n{question.strip()}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def build_repair_messages(
    schema_text: str,
    question: str,
    failed_output: str,
    error_msg: str,
) -> list[dict[str, str]]:
    """Construct 1-shot deterministic error-guided self-repair ChatML messages."""
    user_content = (
        f"Graph Schema:\n{schema_text.strip()}\n\n"
        f"Question:\n{question.strip()}\n\n"
        f"Previous Invalid Output:\n{failed_output.strip()}\n\n"
        f"Validator Error:\n{error_msg.strip()}\n\n"
        "Fix the query strictly according to the Graph Schema and return valid JSON."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
