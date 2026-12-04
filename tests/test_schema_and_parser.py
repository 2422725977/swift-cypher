"""Tests for SwiftCypher JSON contract and multi-format GraphRAG schema parser."""

import pytest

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


def test_system_prompt_budget_and_json_recovery():
    # Compact prompt budget: <= 165 words (~200 tokens max)
    assert len(SYSTEM_PROMPT.split()) <= 165
    schema = export_json_schema()
    assert "cypher" in schema["properties"]
    assert "answerable" in schema["properties"]

    # Control-char (unescaped newline inside string), <think>, and markdown fence recovery
    raw = (
        "<think>internal thoughts</think>\n"
        "```json\n"
        '{"plan":"","answerable":true,"cypher":"MATCH (n:Movie)\nRETURN n.title",'
        '"labels":["Movie"],"rel_types":[],"missing_info":[]}\n'
        "```"
    )
    out = parse_model_output(raw)
    assert isinstance(out, CypherOutput)
    assert out.answerable is True
    assert "MATCH (n:Movie)" in out.cypher
    assert "RETURN n.title" in out.cypher
    assert out.labels == ["Movie"]


def test_strict_json_vs_raw_fallback_flag():
    raw_cypher = "```cypher\nMATCH (p:Person)-[:KNOWS]->(q:Person) RETURN q.name\n```"
    with pytest.raises(ValueError):
        parse_model_output(raw_cypher, allow_raw_fallback=False)
    recovered = parse_model_output(raw_cypher, allow_raw_fallback=True)
    assert recovered.answerable is True
    assert recovered.cypher == "MATCH (p:Person)-[:KNOWS]->(q:Person) RETURN q.name"


def test_message_builders_structure():
    gen_msgs = build_generate_messages("(:Person {name: STRING})", "Find all people")
    assert len(gen_msgs) == 2
    assert gen_msgs[0]["role"] == "system" and gen_msgs[0]["content"] == SYSTEM_PROMPT
    assert "Find all people" in gen_msgs[1]["content"]

    rep_msgs = build_repair_messages(
        "(:Person)-[:PURCHASED]->(:Product)",
        "Who bought Laptop?",
        '{"answerable":true,"cypher":"MATCH (p:Product)-[:PURCHASED]->(u:Person) RETURN u.name"}',
        "REVERSED_DIRECTION: (:Product)-[:PURCHASED]->(:Person); expected (:Person)-[:PURCHASED]->(:Product)",
    )
    assert len(rep_msgs) == 2
    assert "REVERSED_DIRECTION" in rep_msgs[1]["content"]


def test_parse_all_three_schema_formats():
    md = (
        "Node properties:\n"
        "- **Filing**\n"
        "  - `sar_id`: STRING Example: \"3297\"\n"
        "  - `amount`: INTEGER\n"
        "- **Entity**\n"
        "  - `name`: STRING\n"
        "Relationship properties:\n"
        "- **BENEFITS**\n"
        "  - `share`: FLOAT\n"
        "The relationships:\n"
        "(:Filing)-[:BENEFITS]->(:Entity)"
    )
    pm = (
        "Graph schema: Relevant node labels and their properties (with datatypes) are:\n"
        "Article {title: STRING, year: INTEGER}\n"
        "Keyword {}\n"
        "Relevant relationships are:\n"
        "{'start': Article, 'type': HAS_KEY, 'end': Keyword }"
    )
    ddl = "(:Person {name: STRING, age: INT})-[:WORKS_AT {since: INT}]->(:Company {name: STRING})"

    s_md = parse_graph_schema(md)
    s_pm = parse_graph_schema(pm)
    s_ddl = parse_graph_schema(ddl)

    assert ("Filing", "BENEFITS", "Entity") in s_md.triplets
    assert {"sar_id", "amount"} <= s_md.nodes["Filing"]
    assert "share" in s_md.rel_props["BENEFITS"]

    assert ("Article", "HAS_KEY", "Keyword") in s_pm.triplets
    assert "title" in s_pm.nodes["Article"]
    assert "Keyword" in s_pm.nodes

    assert ("Person", "WORKS_AT", "Company") in s_ddl.triplets
    assert "since" in s_ddl.rel_props["WORKS_AT"]
    assert "name" in s_ddl.nodes["Company"]

    # Round-trip re-renderers must parse back to identical nodes and triplets
    s_rt_ddl = parse_graph_schema(render_compact_ddl(s_md))
    s_rt_pm = parse_graph_schema(render_property_map(s_md))
    assert s_rt_ddl.triplets == s_md.triplets and s_rt_ddl.nodes == s_md.nodes
    assert s_rt_pm.triplets == s_md.triplets and s_rt_pm.nodes == s_md.nodes


def test_parse_node_only_schema_without_relationships():
    node_only = (
        "Node properties:\n"
        "- **Article**\n"
        "  - `title`: STRING\n"
        "Relationship properties:\n\n"
        "The relationships:\n"
    )
    s = parse_graph_schema(node_only)
    assert s.nodes == {"Article": {"title"}}
    assert s.triplets == set()


def test_parse_apoc_meta_json_schema():
    apoc_json = """{
      "Driver": {
        "type": "node",
        "properties": {"Name": {"type": "STRING"}, "Age": {"type": "INTEGER"}},
        "relationships": {
          "ATTENDS": {
            "direction": "out",
            "labels": ["School"],
            "properties": {"Years_Working": {"type": "INTEGER"}}
          }
        }
      },
      "School": {
        "type": "node",
        "properties": {"Grade": {"type": "STRING"}},
        "relationships": {}
      }
    }"""
    s = parse_graph_schema(apoc_json)
    assert {"Name", "Age"} <= s.nodes["Driver"]
    assert "Grade" in s.nodes["School"]
    assert ("Driver", "ATTENDS", "School") in s.triplets
    assert "Years_Working" in s.rel_props["ATTENDS"]

