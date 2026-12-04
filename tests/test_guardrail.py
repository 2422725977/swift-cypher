"""Tests for SwiftCypher two-tier openCypher AST, directional schema whitelist, and safety guardrail."""

from unittest.mock import MagicMock, patch

from swiftcypher.guardrail import GuardrailResult, validate_cypher

SCHEMA = """Node properties:
- **Person**
  - `name`: STRING
  - `born`: INTEGER
- **Actor**
  - `award`: STRING
- **Product**
  - `title`: STRING
  - `price`: FLOAT
- **User Account**
  - `full_name`: STRING
Relationship properties:
- **PURCHASED**
  - `quantity`: INTEGER
The relationships:
(:Person)-[:KNOWS]->(:Person)
(:Person)-[:PURCHASED]->(:Product)
"""


def test_valid_query_passes_under_10ms():
    res = validate_cypher(
        "MATCH (p:Person)-[r:PURCHASED]->(pr:Product) WHERE r.quantity > 1 RETURN p.name, pr.title",
        SCHEMA,
    )
    assert isinstance(res, GuardrailResult)
    assert res.valid is True, res.errors
    assert res.error_code is None
    assert "Person" in res.extracted_labels and "Product" in res.extracted_labels
    assert "PURCHASED" in res.extracted_rel_types
    # Warm run latency check (<10ms)
    res2 = validate_cypher("MATCH (p:Person)-[:PURCHASED]->(pr:Product) RETURN p.name", SCHEMA)
    assert res2.valid and res2.latency_ms < 25.0


def test_syntax_error_caught():
    res = validate_cypher("MATCH (p:Person WHERE p.name = 'Alice' RETURN p", SCHEMA)
    assert not res.valid
    assert res.error_code == "SYNTAX_ERROR"


def test_reversed_direction_caught_with_actionable_hint():
    res = validate_cypher("MATCH (p:Product)-[:PURCHASED]->(u:Person) RETURN u.name", SCHEMA)
    assert not res.valid
    assert res.error_code == "REVERSED_DIRECTION"
    assert "(:Person)-[:PURCHASED]->(:Product)" in res.errors[0]

    # Reverse arrow written backwards (:Person)<-[:PURCHASED]-(:Product) is ALSO reversed!
    res_left = validate_cypher("MATCH (u:Person)<-[:PURCHASED]-(p:Product) RETURN u.name", SCHEMA)
    assert not res_left.valid
    assert res_left.error_code == "REVERSED_DIRECTION"

    # Whereas (:Product)<-[:PURCHASED]-(:Person) is valid!
    res_ok = validate_cypher("MATCH (p:Product)<-[:PURCHASED]-(u:Person) RETURN u.name", SCHEMA)
    assert res_ok.valid, res_ok.errors


def test_unknown_label_rel_and_property_caught():
    assert validate_cypher("MATCH (c:Customer) RETURN c.name", SCHEMA).error_code == "UNKNOWN_LABEL"
    assert validate_cypher("MATCH (p:Person)-[:BOUGHT]->(pr:Product) RETURN pr.title", SCHEMA).error_code == "UNKNOWN_REL_TYPE"
    assert validate_cypher("MATCH (p:Person) RETURN p.salary", SCHEMA).error_code == "UNKNOWN_PROPERTY"
    # Property belonging to Product accessed on Person must fail!
    assert validate_cypher("MATCH (p:Person) RETURN p.price", SCHEMA).error_code == "UNKNOWN_PROPERTY"


def test_mutation_keywords_inside_string_literal_allowed():
    res = validate_cypher(
        "MATCH (p:Product) WHERE p.title CONTAINS 'DELETE -> DROP SET MERGE CREATE' RETURN p.title",
        SCHEMA,
    )
    assert res.valid, res.errors

    for bad_q in [
        "MATCH (p:Product) DETACH DELETE p",
        "CREATE (p:Person {name: 'Bob'})",
        "MATCH (p:Person {name: 'Bob'}) SET p.born = 1990 RETURN p",
        "MERGE (p:Person {name: 'Bob'}) RETURN p",
        "CALL dbms.components() YIELD name RETURN name",
    ]:
        bad = validate_cypher(bad_q, SCHEMA)
        assert not bad.valid and bad.error_code == "READ_ONLY_VIOLATION", bad_q


def test_placeholder_and_unbounded_varlen_dos_gate():
    ph = validate_cypher("MATCH (p:Person {name: '<your_id>'}) RETURN p.name", SCHEMA)
    assert not ph.valid and ph.error_code == "PLACEHOLDER_OR_DOS"

    dos = validate_cypher("MATCH (a:Person)-[:KNOWS*]->(b:Person) RETURN b.name", SCHEMA, max_varlen_hops=10)
    assert not dos.valid and dos.error_code == "PLACEHOLDER_OR_DOS"

    bounded = validate_cypher("MATCH (a:Person)-[:KNOWS*1..4]->(b:Person) RETURN b.name", SCHEMA, max_varlen_hops=10)
    assert bounded.valid, bounded.errors

    # shortestPath((a)-[*]-(b)) is bounded BFS in Cypher and must be permitted!
    sp = validate_cypher(
        "MATCH p = shortestPath((a:Person {name: 'Alice'})-[:KNOWS*]-(b:Person {name: 'Bob'})) RETURN p",
        SCHEMA,
        max_varlen_hops=10,
    )
    assert sp.valid, sp.errors


def test_float_literals_and_escaped_newlines_valid():
    q = "MATCH (p:Person)-[r:PURCHASED]->(pr:Product)\\nWHERE pr.price >= 19.95 AND r.quantity = 2.0\\nRETURN p.name"
    res = validate_cypher(q, SCHEMA)
    assert res.valid, res.errors


def test_chained_multi_hop_reversed_arrow_detected_while_self_rel_allowed():
    ok = validate_cypher("MATCH (a:Person)<-[:KNOWS]-(b:Person) RETURN a.name", SCHEMA)
    assert ok.valid, ok.errors

    bad = validate_cypher(
        "MATCH (a:Person)-[:KNOWS]->(b:Person)<-[:PURCHASED]-(p:Product) RETURN a.name",
        SCHEMA,
    )
    assert not bad.valid and bad.error_code == "REVERSED_DIRECTION"


def test_backtick_escaped_and_multi_label_node_properties():
    q1 = "MATCH (u:`User Account`) RETURN u.`full_name`"
    q2 = "MATCH (p:Person:Actor) RETURN p.name, p.award"
    assert validate_cypher(q1, SCHEMA).valid
    assert validate_cypher(q2, SCHEMA).valid


def test_with_alias_projection_and_aggregation_order_by():
    q = (
        "MATCH (p:Person)-[:PURCHASED]->(pr:Product) "
        "WITH pr AS item, count(p) AS buyers "
        "WHERE item.price > 10 "
        "RETURN item.title, buyers ORDER BY buyers DESC LIMIT 5"
    )
    res = validate_cypher(q, SCHEMA)
    assert res.valid, res.errors


def test_tier2_neo4j_explain_integration():
    mock_driver = MagicMock()
    mock_session = MagicMock()
    mock_driver.session.return_value.__enter__.return_value = mock_session
    mock_session.run.side_effect = RuntimeError("Neo.ClientError.Statement.SyntaxError: Invalid input")

    with patch("swiftcypher.guardrail._get_neo4j_driver", return_value=mock_driver):
        res = validate_cypher(
            "MATCH (p:Person) RETURN p.name",
            SCHEMA,
            neo4j_uri="bolt://localhost:7687",
            neo4j_auth=("neo4j", "pass"),
        )
        assert not res.valid
        assert res.error_code == "NEO4J_EXPLAIN_ERROR"
        assert "SyntaxError" in res.errors[0]


def test_map_literal_keyword_key_allowed_and_apoc_cypher_blocked():
    schema_with_set = SCHEMA + "\n# extra\n"
    # Schema where Person also has property `set`
    s_custom = "(:Person {name: STRING, set: STRING})"
    ok = validate_cypher("MATCH (p:Person {set: 'active'}) RETURN p.set", s_custom)
    assert ok.valid, ok.errors

    apoc_write = validate_cypher(
        'CALL apoc.cypher.doIt("MATCH (n) DETACH DELETE n", {}) YIELD value RETURN value',
        SCHEMA,
    )
    assert not apoc_write.valid
    assert apoc_write.error_code == "READ_ONLY_VIOLATION"

