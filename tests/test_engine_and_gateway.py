"""Tests for SwiftCypherEngine 1-shot self-repair, CLI --check mode, and FastAPI gateway."""

from __future__ import annotations

import json
from typing import Any

from fastapi.testclient import TestClient

import serve.api_gateway as gateway_mod
from swiftcypher.cli import main as cli_main
from swiftcypher.engine import SwiftCypherEngine

TEST_SCHEMA = """Node properties:
- **Person**
  - `name`: STRING
- **Product**
  - `title`: STRING
  - `price`: FLOAT
The relationships:
(:Person)-[:PURCHASED]->(:Product)
"""


def test_cli_zero_llm_check_mode(capsys):
    rc_ok = cli_main(
        [
            "--check",
            "--schema",
            TEST_SCHEMA,
            "--cypher",
            "MATCH (p:Person)-[:PURCHASED]->(pr:Product) RETURN p.name, pr.title",
        ]
    )
    out_ok = json.loads(capsys.readouterr().out)
    assert rc_ok == 0
    assert out_ok["valid"] is True

    rc_bad = cli_main(
        [
            "--check",
            "--schema",
            TEST_SCHEMA,
            "--cypher",
            "MATCH (pr:Product)-[:PURCHASED]->(p:Person) RETURN p.name",
        ]
    )
    out_bad = json.loads(capsys.readouterr().out)
    assert rc_bad == 1
    assert out_bad["valid"] is False
    assert out_bad["error_code"] == "REVERSED_DIRECTION"


def test_one_shot_self_repair_fixes_reversed_arrow_via_gateway(monkeypatch):
    calls: list[list[dict[str, str]]] = []

    def fake_chat_completion(messages: list[dict[str, str]], **kwargs: Any) -> str:
        calls.append(messages)
        if len(calls) == 1:
            # First attempt has reversed arrow!
            return json.dumps(
                {
                    "plan": "",
                    "answerable": True,
                    "cypher": "MATCH (pr:Product {title: 'Laptop'})-[:PURCHASED]->(p:Person) RETURN p.name",
                    "labels": ["Product", "Person"],
                    "rel_types": ["PURCHASED"],
                    "missing_info": [],
                }
            )
        # Second attempt sees Validator Error and fixes arrow direction!
        assert "REVERSED_DIRECTION" in messages[-1]["content"]
        return json.dumps(
            {
                "plan": "fix reversed PURCHASED arrow",
                "answerable": True,
                "cypher": "MATCH (p:Person)-[:PURCHASED]->(pr:Product {title: 'Laptop'}) RETURN p.name",
                "labels": ["Person", "Product"],
                "rel_types": ["PURCHASED"],
                "missing_info": [],
            }
        )

    engine = SwiftCypherEngine(completion_fn=fake_chat_completion)
    monkeypatch.setattr(gateway_mod, "_get_engine", lambda: engine)
    monkeypatch.setenv("SWIFTCYPHER_API_KEYS", "sk-test-key")

    client = TestClient(gateway_mod.app)

    # Unauthorized without Bearer token
    unauth = client.post(
        "/v1/text2cypher",
        json={"schema": TEST_SCHEMA, "question": "Who purchased Laptop?"},
    )
    assert unauth.status_code == 401

    # Authorized call triggers 1-shot repair automatically
    resp = client.post(
        "/v1/text2cypher",
        headers={"Authorization": "Bearer sk-test-key"},
        json={"schema": TEST_SCHEMA, "question": "Who purchased Laptop?"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["answerable"] is True
    assert body["repaired"] is True
    assert body["guardrail_valid"] is True
    assert "-[:PURCHASED]->" in body["cypher"]
    assert len(calls) == 2


def test_gateway_refusal_skips_unnecessary_repair(monkeypatch):
    def fake_refusal(messages: list[dict[str, str]], **kwargs: Any) -> str:
        return json.dumps(
            {
                "plan": "missing phone property",
                "answerable": False,
                "cypher": "",
                "labels": [],
                "rel_types": [],
                "missing_info": ["Person.phone"],
            }
        )

    engine = SwiftCypherEngine(completion_fn=fake_refusal)
    monkeypatch.setattr(gateway_mod, "_get_engine", lambda: engine)
    monkeypatch.delenv("SWIFTCYPHER_API_KEYS", raising=False)

    client = TestClient(gateway_mod.app)
    resp = client.post(
        "/v1/text2cypher",
        json={"schema": TEST_SCHEMA, "question": "What is Alice's phone number?"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["answerable"] is False
    assert body["repaired"] is False
    assert body["guardrail_valid"] is True
    assert "Person.phone" in body["missing_info"]


def test_validate_endpoint_and_cli_pass_neo4j_auth(monkeypatch):
    captured: dict[str, Any] = {}

    def fake_validate(cypher: str, schema: Any = None, **kwargs: Any):
        from swiftcypher.guardrail import GuardrailResult

        captured["neo4j_uri"] = kwargs.get("neo4j_uri")
        captured["neo4j_auth"] = kwargs.get("neo4j_auth")
        return GuardrailResult(valid=True, latency_ms=1.0)

    monkeypatch.setenv("SWIFTCYPHER_NEO4J_URI", "bolt://localhost:7687")
    monkeypatch.setenv("SWIFTCYPHER_NEO4J_USER", "neo4j")
    monkeypatch.setenv("SWIFTCYPHER_NEO4J_PASSWORD", "secret123")
    monkeypatch.delenv("SWIFTCYPHER_API_KEYS", raising=False)
    monkeypatch.setattr(gateway_mod, "validate_cypher", fake_validate)

    client = TestClient(gateway_mod.app)
    r = client.post("/v1/validate", json={"schema": TEST_SCHEMA, "cypher": "MATCH (p:Person) RETURN p.name"})
    assert r.status_code == 200
    assert captured["neo4j_auth"] == ("neo4j", "secret123")

    captured.clear()
    import swiftcypher.cli as cli_mod

    monkeypatch.setattr(cli_mod, "validate_cypher", fake_validate)
    rc = cli_main(["--check", "--schema", TEST_SCHEMA, "--cypher", "MATCH (p:Person) RETURN p.name"])
    assert rc == 0
    assert captured["neo4j_auth"] == ("neo4j", "secret123")


def test_engine_clears_invalid_cypher_and_rejects_empty_schema():
    import pytest

    def always_bad_mutation(messages: list[dict[str, str]], **kwargs: Any) -> str:
        return json.dumps(
            {
                "plan": "",
                "answerable": True,
                "cypher": "MATCH (p:Person) DETACH DELETE p",
                "labels": ["Person"],
                "rel_types": [],
                "missing_info": [],
            }
        )

    engine = SwiftCypherEngine(completion_fn=always_bad_mutation)
    res = engine.generate_with_guardrail(TEST_SCHEMA, "Delete all people", max_repairs=1)
    assert res["guardrail_valid"] is False
    assert res["cypher"] == ""
    assert "DETACH DELETE" in res["failed_cypher"]

    with pytest.raises(ValueError, match="schema"):
        engine.generate_with_guardrail("   ", "Find all people")

