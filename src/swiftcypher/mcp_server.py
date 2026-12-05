"""Zero-extra-dependency stdio MCP server (`swiftcypher-mcp`) for SwiftCypher guardrails & GraphRAG."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Callable, Sequence, TextIO

from swiftcypher import __version__
from swiftcypher.engine import SwiftCypherEngine
from swiftcypher.guardrail import validate_cypher
from swiftcypher.schema_parser import parse_graph_schema, render_compact_ddl, render_property_map

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "swiftcypher"
SERVER_VERSION = __version__

TOOLS: list[dict[str, Any]] = [
    {
        "name": "validate_cypher_query",
        "description": (
            "Audit an openCypher query offline in <2ms using antlr4-cypher AST syntax checks, "
            "read-only mutation blocking, and directional (StartLabel)-[:REL]->(EndLabel) + property whitelisting."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "cypher": {
                    "type": "string",
                    "description": "Raw Cypher query to validate.",
                },
                "schema": {
                    "type": "string",
                    "description": "Graph schema in Neo4j Markdown, Property-Map, or Arrow DDL format.",
                },
            },
            "required": ["cypher", "schema"],
            "additionalProperties": False,
        },
    },
    {
        "name": "parse_graph_schema",
        "description": (
            "Parse Neo4j Markdown, Property-Map, or Arrow DDL graph schemas into normalized labels, "
            "relationship directions, compact Arrow DDL, and property maps."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "schema": {
                    "type": "string",
                    "description": "Graph schema text in Markdown, Property-Map, or Arrow DDL format.",
                },
            },
            "required": ["schema"],
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_cypher",
        "description": (
            "Translate a natural-language GraphRAG question (EN or ZH) into a schema-verified Cypher "
            "query via a local Ollama or OpenAI-compatible SwiftCypher-4B backend with 1-shot AST/direction self-repair."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "schema": {
                    "type": "string",
                    "description": "Graph schema text.",
                },
                "question": {
                    "type": "string",
                    "description": "Natural-language question (English or Chinese).",
                },
                "max_repairs": {
                    "type": "integer",
                    "description": "Max automatic 1-shot guardrail repair attempts (0-2).",
                    "default": 1,
                    "minimum": 0,
                    "maximum": 2,
                },
            },
            "required": ["schema", "question"],
            "additionalProperties": False,
        },
    },
]

_TOOL_NAMES = frozenset(t["name"] for t in TOOLS)


def _default_engine_factory() -> SwiftCypherEngine:
    return SwiftCypherEngine(
        backend_url=os.environ.get("SWIFTCYPHER_BACKEND_URL") or None,
        model_name=os.environ.get("SWIFTCYPHER_MODEL_NAME") or None,
        api_key=os.environ.get("SWIFTCYPHER_BACKEND_API_KEY") or None,
    )


def _rpc_result(msg_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _rpc_error(msg_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def _tool_response(payload: dict[str, Any], is_error: bool = False) -> dict[str, Any]:
    return {
        "content": [
            {
                "type": "text",
                "text": json.dumps(payload, ensure_ascii=False, indent=2),
            }
        ],
        "structuredContent": payload,
        "isError": is_error,
    }


class SwiftCypherMCPServer:
    """Newline-delimited JSON-RPC 2.0 stdio server exposing SwiftCypher tools."""

    def __init__(self, engine_factory: Callable[[], SwiftCypherEngine] | None = None) -> None:
        self._engine_factory = engine_factory or _default_engine_factory
        self._engine: SwiftCypherEngine | None = None

    def _get_engine(self) -> SwiftCypherEngine:
        if self._engine is None:
            self._engine = self._engine_factory()
        return self._engine

    def _call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "validate_cypher_query":
            cypher = arguments.get("cypher")
            schema = arguments.get("schema")
            if not isinstance(cypher, str) or not cypher.strip():
                return _tool_response({"error": "Missing required non-empty 'cypher' string."}, is_error=True)
            if not isinstance(schema, str) or not schema.strip():
                return _tool_response({"error": "Missing required non-empty 'schema' string."}, is_error=True)

            res = validate_cypher(cypher, schema)
            return _tool_response(
                {
                    "valid": res.valid,
                    "error_code": res.error_code,
                    "errors": res.errors,
                    "labels": res.extracted_labels,
                    "rel_types": res.extracted_rel_types,
                    "latency_ms": round(res.latency_ms, 3),
                }
            )

        if name == "parse_graph_schema":
            schema = arguments.get("schema")
            if not isinstance(schema, str) or not schema.strip():
                return _tool_response({"error": "Missing required non-empty 'schema' string."}, is_error=True)
            parsed = parse_graph_schema(schema)
            directions = [f"(:{src})-[:{rel}]->(:{dst})" for src, rel, dst in sorted(parsed.triplets)]
            return _tool_response(
                {
                    "labels": sorted(parsed.nodes.keys()),
                    "rel_types": sorted(parsed.all_rel_types),
                    "directions": directions,
                    "compact_ddl": render_compact_ddl(parsed),
                    "property_map": render_property_map(parsed),
                }
            )

        if name == "generate_cypher":
            schema = arguments.get("schema")
            question = arguments.get("question")
            if not isinstance(schema, str) or not schema.strip():
                return _tool_response({"error": "Missing required non-empty 'schema' string."}, is_error=True)
            if not isinstance(question, str) or not question.strip():
                return _tool_response({"error": "Missing required non-empty 'question' string."}, is_error=True)
            max_repairs = int(arguments.get("max_repairs", 1))
            max_repairs = max(0, min(2, max_repairs))
            try:
                result = self._get_engine().generate_with_guardrail(
                    schema_text=schema,
                    question=question,
                    max_repairs=max_repairs,
                )
            except Exception as exc:
                return _tool_response(
                    {
                        "error": f"SwiftCypher backend unavailable: {exc}",
                        "hint": "Ensure Ollama or OpenAI-compatible SwiftCypher server is running, or use validate_cypher_query / parse_graph_schema offline.",
                    },
                    is_error=True,
                )
            return _tool_response(result)

        raise KeyError(name)

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        """Handle a single decoded JSON-RPC message. Returns `None` for notifications."""
        if not isinstance(msg, dict):
            return _rpc_error(None, -32600, "Invalid Request")

        has_id = "id" in msg
        msg_id = msg.get("id")
        method = msg.get("method")
        if not isinstance(method, str):
            return _rpc_error(msg_id, -32600, "Invalid Request: missing method") if has_id else None

        if not has_id:
            return None

        if method == "initialize":
            return _rpc_result(
                msg_id,
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": SERVER_NAME,
                        "version": SERVER_VERSION,
                    },
                },
            )

        if method == "ping":
            return _rpc_result(msg_id, {})

        if method == "tools/list":
            return _rpc_result(msg_id, {"tools": TOOLS})

        if method == "tools/call":
            params = msg.get("params")
            if not isinstance(params, dict):
                return _rpc_error(msg_id, -32602, "Invalid params: expected object")
            tool_name = params.get("name")
            if not isinstance(tool_name, str) or tool_name not in _TOOL_NAMES:
                return _rpc_error(msg_id, -32602, f"Unknown tool: {tool_name!r}")
            arguments = params.get("arguments")
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                return _rpc_error(msg_id, -32602, "Invalid params: 'arguments' must be an object")
            return _rpc_result(msg_id, self._call_tool(tool_name, arguments))

        return _rpc_error(msg_id, -32601, f"Method not found: {method}")

    def serve_stream(self, infile: TextIO, outfile: TextIO) -> int:
        """Read JSON-RPC lines from `infile` and write single-line responses to `outfile`."""
        for raw_line in infile:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                err = _rpc_error(None, -32700, f"Parse error: {exc}")
                outfile.write(json.dumps(err, ensure_ascii=False) + "\n")
                outfile.flush()
                continue

            resp = self.handle_message(msg)
            if resp is not None:
                outfile.write(json.dumps(resp, ensure_ascii=False) + "\n")
                outfile.flush()
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="swiftcypher-mcp",
        description="SwiftCypher zero-extra-dependency stdio MCP server.",
    )
    parser.add_argument("--version", action="store_true", help="Print version and exit.")
    args = parser.parse_args(argv)
    if args.version:
        print(f"{SERVER_NAME} {SERVER_VERSION}")
        return 0
    return SwiftCypherMCPServer().serve_stream(sys.stdin, sys.stdout)


if __name__ == "__main__":
    raise SystemExit(main())
