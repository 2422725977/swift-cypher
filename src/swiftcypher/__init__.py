"""SwiftCypher: Lightweight Bilingual Text-to-Cypher & GraphRAG Guardrail Engine."""

from swiftcypher.guardrail import GuardrailResult, validate_cypher
from swiftcypher.schema import (
    SYSTEM_PROMPT,
    CypherOutput,
    build_generate_messages,
    build_repair_messages,
    export_json_schema,
    parse_model_output,
)
from swiftcypher.schema_parser import (
    GraphSchema,
    parse_graph_schema,
    render_compact_ddl,
    render_property_map,
)

__version__ = "0.2.0"

__all__ = [
    "SYSTEM_PROMPT",
    "CypherOutput",
    "GraphSchema",
    "GuardrailResult",
    "build_generate_messages",
    "build_repair_messages",
    "export_json_schema",
    "parse_graph_schema",
    "parse_model_output",
    "render_compact_ddl",
    "render_property_map",
    "validate_cypher",
]
