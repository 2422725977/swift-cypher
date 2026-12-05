"""Production FastAPI Guardrail Gateway for SwiftCypher.

Features:
- Bearer API key authentication (`SWIFTCYPHER_API_KEYS`)
- Sliding-window per-client rate limiting (`SWIFTCYPHER_RATE_LIMIT_RPM`)
- <5ms Tier-1 openCypher AST + directional schema whitelist + read-only mutation block
- Optional Tier-2 live Neo4j Bolt `EXPLAIN` verification (`SWIFTCYPHER_NEO4J_URI`)
- Automatic 1-shot error-guided self-repair
"""

from __future__ import annotations

import os
import time
from collections import defaultdict, deque
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from swiftcypher.engine import SwiftCypherEngine
from swiftcypher.guardrail import validate_cypher
from swiftcypher.schema_parser import parse_graph_schema

app = FastAPI(
    title="SwiftCypher Guardrail API Gateway",
    version="0.2.0",
    description="Lightweight Bilingual Text-to-Cypher & GraphRAG API with <5ms AST/Direction Guardrail & 1-Shot Self-Repair",
)

_RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)


def _get_engine() -> SwiftCypherEngine:
    return SwiftCypherEngine()


def _verify_auth_and_rate_limit(
    request: Request,
    authorization: str | None = Header(default=None),
) -> None:
    raw_keys = os.environ.get("SWIFTCYPHER_API_KEYS", "").strip()
    if raw_keys:
        allowed = {k.strip() for k in raw_keys.split(",") if k.strip()}
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing Bearer API key.")
        token = authorization.removeprefix("Bearer ").strip()
        if token not in allowed:
            raise HTTPException(status_code=401, detail="Invalid API key.")
        bucket_id = token
    else:
        bucket_id = request.client.host if request.client else "anonymous"

    rpm = int(os.environ.get("SWIFTCYPHER_RATE_LIMIT_RPM", "120"))
    now = time.monotonic()
    dq = _RATE_BUCKETS[bucket_id]
    while dq and now - dq[0] > 60.0:
        dq.popleft()
    if len(dq) >= rpm:
        raise HTTPException(status_code=429, detail="Rate limit exceeded.")
    dq.append(now)


class Text2CypherRequest(BaseModel):
    schema_text: str = Field(alias="schema", description="Graph schema in Markdown, Property-Map, or Arrow DDL.")
    question: str = Field(description="Natural-language question in English or Chinese.")
    max_repairs: int = Field(default=1, ge=0, le=2)

    model_config = {"populate_by_name": True}


class ValidateCypherRequest(BaseModel):
    schema_text: str = Field(default="", alias="schema")
    cypher: str

    model_config = {"populate_by_name": True}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "swiftcypher-gateway"}


@app.post("/v1/validate", dependencies=[Depends(_verify_auth_and_rate_limit)])
def validate_endpoint(req: ValidateCypherRequest) -> dict[str, Any]:
    neo4j_uri = os.environ.get("SWIFTCYPHER_NEO4J_URI") or None
    neo4j_auth: tuple[str, str] | None = None
    if neo4j_uri:
        n_user = os.environ.get("SWIFTCYPHER_NEO4J_USER", "neo4j")
        n_pass = os.environ.get("SWIFTCYPHER_NEO4J_PASSWORD", "")
        if n_pass:
            neo4j_auth = (n_user, n_pass)
    res = validate_cypher(req.cypher, req.schema_text or None, neo4j_uri=neo4j_uri, neo4j_auth=neo4j_auth)
    return {
        "valid": res.valid,
        "error_code": res.error_code,
        "errors": res.errors,
        "labels": res.extracted_labels,
        "rel_types": res.extracted_rel_types,
        "latency_ms": round(res.latency_ms, 3),
    }


@app.post("/v1/text2cypher", dependencies=[Depends(_verify_auth_and_rate_limit)])
def text2cypher_endpoint(req: Text2CypherRequest) -> dict[str, Any]:
    if parse_graph_schema(req.schema_text).is_empty():
        raise HTTPException(status_code=422, detail="A valid non-empty graph schema is required.")
    engine = _get_engine()
    return engine.generate_with_guardrail(
        schema_text=req.schema_text,
        question=req.question,
        max_repairs=req.max_repairs,
    )
