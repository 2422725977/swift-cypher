"""Unit tests for SwiftCypher zero-dependency stdio MCP server & CLI --mcp flag."""

from __future__ import annotations

import io
import json

from swiftcypher.cli import main as cli_main
from swiftcypher.engine import SwiftCypherEngine
from swiftcypher.mcp_server import SwiftCypherMCPServer

SCHEMA = "(:User {id: STRING, name: STRING})-[:PURCHASED {ts: INTEGER}]->(:Product {id: STRING, title: STRING})"


def test_mcp_server_protocol_and_offline_tools():
    calls = {"n": 0}

    def fake_completion(messages, **_kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return json.dumps(
                {
                    "plan": "traverse reversed edge",
                    "answerable": True,
                    "cypher": "MATCH (u:User)<-[:PURCHASED]-(p:Product) RETURN p.title",
                    "missing_info": [],
                    "refusal_reason": "",
                }
            )
        return json.dumps(
            {
                "plan": "fix direction",
                "answerable": True,
                "cypher": "MATCH (u:User)-[:PURCHASED]->(p:Product) RETURN p.title",
                "missing_info": [],
                "refusal_reason": "",
            }
        )

    server = SwiftCypherMCPServer(engine_factory=lambda: SwiftCypherEngine(completion_fn=fake_completion))

    init_resp = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "swiftcypher"
    assert "tools" in init_resp["result"]["capabilities"]

    assert server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping"}) == {
        "jsonrpc": "2.0",
        "id": 2,
        "result": {},
    }

    tools_resp = server.handle_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
    assert [t["name"] for t in tools_resp["result"]["tools"]] == [
        "validate_cypher_query",
        "parse_graph_schema",
        "generate_cypher",
    ]

    # Valid query
    val_ok = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "validate_cypher_query",
                "arguments": {
                    "schema": SCHEMA,
                    "cypher": "MATCH (u:User)-[:PURCHASED]->(p:Product) RETURN u.name, p.title",
                },
            },
        }
    )
    assert val_ok["result"]["structuredContent"]["valid"] is True

    # Reversed direction caught
    val_rev = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "validate_cypher_query",
                "arguments": {
                    "schema": SCHEMA,
                    "cypher": "MATCH (u:User)<-[:PURCHASED]-(p:Product) RETURN p.title",
                },
            },
        }
    )
    assert val_rev["result"]["structuredContent"]["valid"] is False
    assert val_rev["result"]["structuredContent"]["errors"]

    # Syntax error caught
    val_syn = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "validate_cypher_query",
                "arguments": {
                    "schema": SCHEMA,
                    "cypher": "MATCH (u:User)-[:PURCHASED]-> WHERE RETURN",
                },
            },
        }
    )
    assert val_syn["result"]["structuredContent"]["valid"] is False

    # parse_graph_schema
    parsed = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": "parse_graph_schema", "arguments": {"schema": SCHEMA}},
        }
    )
    sc = parsed["result"]["structuredContent"]
    assert set(sc["labels"]) == {"Product", "User"}
    assert sc["rel_types"] == ["PURCHASED"]
    assert sc["directions"] == ["(:User)-[:PURCHASED]->(:Product)"]

    # generate_cypher triggers 1-shot repair
    gen = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {
                "name": "generate_cypher",
                "arguments": {"schema": SCHEMA, "question": "What products did users purchase?"},
            },
        }
    )
    gen_sc = gen["result"]["structuredContent"]
    assert gen_sc["guardrail_valid"] is True
    assert gen_sc["repaired"] is True
    assert "(:User)-[:PURCHASED]->(:Product)" in gen_sc["cypher"] or "-[:PURCHASED]->" in gen_sc["cypher"]

    # Stream error handling (-32700, -32601, -32602)
    infile = io.StringIO(
        "{bad\n"
        '{"jsonrpc":"2.0","id":10,"method":"unknown/method"}\n'
        '{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"nope","arguments":{}}}\n'
    )
    outfile = io.StringIO()
    assert server.serve_stream(infile, outfile) == 0
    errors = [json.loads(line)["error"]["code"] for line in outfile.getvalue().splitlines() if line.strip()]
    assert errors == [-32700, -32601, -32602]


def test_cli_mcp_flag_over_stdio(monkeypatch, capsys):
    monkeypatch.setattr(
        "sys.stdin",
        io.StringIO('{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}\n'),
    )
    rc = cli_main(["--mcp"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out.strip())
    assert out["result"]["serverInfo"]["name"] == "swiftcypher"
