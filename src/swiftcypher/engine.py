"""Inference & 1-shot deterministic error-guided self-repair engine for SwiftCypher."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Callable

import httpx

from swiftcypher.guardrail import validate_cypher
from swiftcypher.schema import (
    CypherOutput,
    build_generate_messages,
    build_repair_messages,
    export_json_schema,
    parse_model_output,
)
from swiftcypher.schema_parser import parse_graph_schema

CompletionFn = Callable[..., str]


class SwiftCypherEngine:
    """Client engine pairing OpenAI/Ollama JSON-Schema generation with <5ms AST/Direction 1-shot repair."""

    def __init__(
        self,
        *,
        backend_url: str | None = None,
        model_name: str | None = None,
        api_key: str | None = None,
        neo4j_uri: str | None = None,
        neo4j_auth: tuple[str, str] | None = None,
        timeout_s: float = 30.0,
        completion_fn: CompletionFn | None = None,
    ) -> None:
        self.backend_url = backend_url or os.environ.get(
            "SWIFTCYPHER_BACKEND_URL", "http://127.0.0.1:11434/v1/chat/completions"
        )
        self.model_name = model_name or os.environ.get("SWIFTCYPHER_MODEL_NAME", "SwiftCypher-4B-Q8_0")
        self.api_key = api_key or os.environ.get("SWIFTCYPHER_BACKEND_API_KEY", "")
        self.neo4j_uri = neo4j_uri or os.environ.get("SWIFTCYPHER_NEO4J_URI") or None
        self.neo4j_auth = neo4j_auth
        if self.neo4j_uri and self.neo4j_auth is None:
            n_user = os.environ.get("SWIFTCYPHER_NEO4J_USER", "neo4j")
            n_pass = os.environ.get("SWIFTCYPHER_NEO4J_PASSWORD", "")
            if n_pass:
                self.neo4j_auth = (n_user, n_pass)
        self.timeout_s = timeout_s
        self._completion_fn = completion_fn or self._default_http_completion

    def _default_http_completion(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 384,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "CypherOutput",
                    "strict": True,
                    "schema": export_json_schema(),
                },
            },
        }
        payload.update(kwargs)

        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(self.backend_url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]

    def generate_with_guardrail(
        self,
        schema_text: str,
        question: str,
        *,
        max_repairs: int = 1,
    ) -> dict[str, Any]:
        """Generate structured Cypher, verify with deterministic guardrail, and self-repair up to max_repairs."""
        t0 = time.perf_counter()
        parsed_schema = parse_graph_schema(schema_text or "")
        if parsed_schema.is_empty():
            raise ValueError("Non-empty valid graph schema is required for SwiftCypher generation.")

        messages = build_generate_messages(schema_text, question)
        raw_first = self._completion_fn(messages)

        repaired = False
        parse_err: str | None = None
        try:
            parsed = parse_model_output(raw_first, allow_raw_fallback=True)
        except Exception as exc:
            parsed = CypherOutput(plan="", answerable=True, cypher="")
            parse_err = str(exc)

        if not parsed.answerable:
            return {
                "plan": parsed.plan,
                "answerable": False,
                "cypher": "",
                "labels": [],
                "rel_types": [],
                "missing_info": parsed.missing_info or ["unspecified_schema_element"],
                "guardrail_valid": True,
                "guardrail_errors": [],
                "repaired": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        if parse_err:
            g_valid = False
            g_errors = [f"JSON_PARSE_ERROR: {parse_err}"]
            g_labels: list[str] = []
            g_rels: list[str] = []
        else:
            g_res = validate_cypher(
                parsed.cypher,
                schema_text,
                neo4j_uri=self.neo4j_uri,
                neo4j_auth=self.neo4j_auth,
            )
            g_valid = g_res.valid
            g_errors = g_res.errors
            g_labels = g_res.extracted_labels or parsed.labels
            g_rels = g_res.extracted_rel_types or parsed.rel_types

        attempts = 0
        last_raw = raw_first
        while not g_valid and attempts < max_repairs:
            attempts += 1
            repaired = True
            rep_msgs = build_repair_messages(
                schema_text=schema_text,
                question=question,
                failed_output=last_raw if isinstance(last_raw, str) else json.dumps(parsed.model_dump()),
                error_msg="; ".join(g_errors),
            )
            last_raw = self._completion_fn(rep_msgs)
            try:
                parsed = parse_model_output(last_raw, allow_raw_fallback=True)
            except Exception as exc:
                g_valid = False
                g_errors = [f"JSON_PARSE_ERROR: {exc}"]
                continue

            if not parsed.answerable:
                return {
                    "plan": parsed.plan,
                    "answerable": False,
                    "cypher": "",
                    "labels": [],
                    "rel_types": [],
                    "missing_info": parsed.missing_info or ["unspecified_schema_element"],
                    "guardrail_valid": True,
                    "guardrail_errors": [],
                    "repaired": True,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

            g_res = validate_cypher(
                parsed.cypher,
                schema_text,
                neo4j_uri=self.neo4j_uri,
                neo4j_auth=self.neo4j_auth,
            )
            g_valid = g_res.valid
            g_errors = g_res.errors
            g_labels = g_res.extracted_labels or parsed.labels
            g_rels = g_res.extracted_rel_types or parsed.rel_types

        return {
            "plan": parsed.plan,
            "answerable": parsed.answerable,
            "cypher": parsed.cypher if g_valid else "",
            "failed_cypher": "" if g_valid else parsed.cypher,
            "labels": g_labels if g_valid else [],
            "rel_types": g_rels if g_valid else [],
            "missing_info": parsed.missing_info,
            "guardrail_valid": g_valid,
            "guardrail_errors": g_errors,
            "repaired": repaired,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
