"""Command-line interface for SwiftCypher (including zero-LLM <5ms `--check` validator mode)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from swiftcypher.engine import SwiftCypherEngine
from swiftcypher.guardrail import validate_cypher
from swiftcypher.mcp_server import SwiftCypherMCPServer


def _read_text_or_file(val: str) -> str:
    p = Path(val)
    if "\n" not in val and len(val) < 240 and p.exists() and p.is_file():
        return p.read_text(encoding="utf-8")
    return val


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="swiftcypher",
        description="SwiftCypher CLI: Bilingual Text-to-Cypher & <5ms Deterministic AST/Direction Guardrail",
    )
    parser.add_argument("--schema", default="", help="Graph schema text or path to schema file.")
    parser.add_argument(
        "--mcp",
        action="store_true",
        help="Start the zero-extra-dependency stdio MCP server (same as swiftcypher-mcp).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run zero-LLM deterministic Cypher syntax & directional schema check (<5ms).",
    )
    parser.add_argument("--cypher", default="", help="Cypher query to validate in --check mode.")
    parser.add_argument("--question", default="", help="Natural-language question (EN or ZH) to translate.")
    parser.add_argument("--backend-url", default=None, help="OpenAI/Ollama chat completions endpoint.")
    parser.add_argument("--model", default=None, help="Model name on backend.")
    parser.add_argument("--neo4j-uri", default=None, help="Optional Bolt URI for Tier-2 EXPLAIN validation.")
    parser.add_argument("--no-repair", action="store_true", help="Disable automatic 1-shot self-repair.")

    args = parser.parse_args(argv)
    if args.mcp:
        return SwiftCypherMCPServer().serve_stream(sys.stdin, sys.stdout)

    if not args.schema.strip():
        parser.error("--schema is required unless --mcp is specified.")

    schema_text = _read_text_or_file(args.schema)

    if args.check:
        neo4j_uri = args.neo4j_uri or os.environ.get("SWIFTCYPHER_NEO4J_URI") or None
        neo4j_auth: tuple[str, str] | None = None
        if neo4j_uri:
            n_user = os.environ.get("SWIFTCYPHER_NEO4J_USER", "neo4j")
            n_pass = os.environ.get("SWIFTCYPHER_NEO4J_PASSWORD", "")
            if n_pass:
                neo4j_auth = (n_user, n_pass)
        res = validate_cypher(args.cypher, schema_text, neo4j_uri=neo4j_uri, neo4j_auth=neo4j_auth)
        payload = {
            "valid": res.valid,
            "error_code": res.error_code,
            "errors": res.errors,
            "labels": res.extracted_labels,
            "rel_types": res.extracted_rel_types,
            "latency_ms": round(res.latency_ms, 3),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if res.valid else 1

    if not args.question.strip():
        parser.error("--question is required unless --check is set.")

    engine = SwiftCypherEngine(
        backend_url=args.backend_url,
        model_name=args.model,
        neo4j_uri=args.neo4j_uri,
    )
    result = engine.generate_with_guardrail(
        schema_text=schema_text,
        question=args.question,
        max_repairs=0 if args.no_repair else 1,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["guardrail_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
