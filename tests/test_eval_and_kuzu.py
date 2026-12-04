"""Tests for Two-Track Cypher Evaluator and 300-case Embedded Kuzu Live Execution Benchmark."""

from swiftcypher.eval_metrics import (
    compute_structural_f1,
    extract_cypher_candidate,
    normalize_cypher,
)
from swiftcypher.guardrail import validate_cypher
from swiftcypher.kuzu_bench import (
    build_kuzu_suite,
    compare_kuzu_results,
    execute_kuzu_query,
    materialize_kuzu_databases,
)


def test_two_track_extraction_and_structural_f1():
    raw_neo4j = "```cypher\nMATCH (p:Person)-[:ACTED_IN]->(m:Movie) WHERE m.released > 2000 RETURN p.name;\n```"
    out_raw, json_ok_raw = extract_cypher_candidate(raw_neo4j, track="native_raw")
    assert json_ok_raw is False
    assert out_raw.answerable is True
    assert out_raw.cypher == "MATCH (p:Person)-[:ACTED_IN]->(m:Movie) WHERE m.released > 2000 RETURN p.name"

    # In structured_json track, raw output is flagged json_ok=False with empty/invalid parse
    out_strict, json_ok_strict = extract_cypher_candidate(raw_neo4j, track="structured_json")
    assert json_ok_strict is False

    gold = "MATCH (p:Person)-[:ACTED_IN]->(m:Movie) WHERE m.released > 2000 RETURN p.name"
    same_norm = "match (p:Person)-[:ACTED_IN]->(m:Movie)\nwhere m.released > 2000\nreturn p.name"
    reversed_q = "MATCH (p:Person)<-[:ACTED_IN]-(m:Movie) WHERE m.released > 2000 RETURN p.name"

    assert normalize_cypher(gold) == normalize_cypher(same_norm)
    assert compute_structural_f1(gold, same_norm) == 1.0
    assert compute_structural_f1(gold, reversed_q) < 1.0


def test_kuzu_suite_100_percent_gold_executable_and_direction_trap_sensitive(tmp_path):
    dbs = materialize_kuzu_databases(tmp_path)
    assert set(dbs.keys()) == {
        "fincen",
        "ecommerce",
        "org_hr",
        "biomed",
        "social_movies",
        "supply_chain",
    }

    suite = build_kuzu_suite()
    assert len(suite) == 300
    # Ensure unique case_ids and balanced EN/ZH + categories
    assert len({c.case_id for c in suite}) == 300
    zh_cases = [c for c in suite if c.lang == "zh"]
    en_cases = [c for c in suite if c.lang == "en"]
    assert len(zh_cases) >= 120 and len(en_cases) >= 120

    ans_cases = [c for c in suite if c.answerable]
    ref_cases = [c for c in suite if not c.answerable]
    assert len(ans_cases) >= 220 and len(ref_cases) >= 60

    trap_cases = [c for c in ans_cases if c.category == "direction_trap"]
    assert len(trap_cases) >= 40

    for c in ans_cases:
        g = validate_cypher(c.gold_cypher, c.schema_text)
        assert g.valid, f"{c.case_id}: guardrail failed {g.errors}"
        ok, rows, err = execute_kuzu_query(dbs[c.domain], c.gold_cypher)
        assert ok and len(rows) > 0, f"{c.case_id} ({c.gold_cypher}) failed or empty: {err}"

    # Verify every single direction_trap case actually produces wrong/error results when arrows are flipped!
    for trap in trap_cases:
        flipped = (
            trap.gold_cypher.replace("->", "<__TMP__")
            .replace("<-", "->")
            .replace("<__TMP__", "<-")
        )
        ok_g, rows_g, _ = execute_kuzu_query(dbs[trap.domain], trap.gold_cypher)
        ok_f, rows_f, _ = execute_kuzu_query(dbs[trap.domain], flipped)
        is_ordered = "ORDER BY" in trap.gold_cypher.upper()
        assert not ok_f or not compare_kuzu_results(rows_g, rows_f, ordered=is_ordered), (
            f"Direction trap {trap.case_id} gave identical rows when flipped: {trap.gold_cypher}"
        )


def test_kuzu_evaluator_flags_unanswerable_hallucination_as_guardrail_invalid(tmp_path):
    from dataclasses import asdict
    from scripts.modal_pipeline import _evaluate_kuzu_suite_locally

    dbs = materialize_kuzu_databases(tmp_path)
    assert dbs
    suite = [asdict(c) for c in build_kuzu_suite() if not c.answerable][:2]
    # Model hallucinates nonexistent property `swift_code` on an unanswerable question!
    fake_raws = [
        '{"plan":"","answerable":true,"cypher":"MATCH (b:Bank) RETURN b.swift_code","labels":["Bank"],"rel_types":[],"missing_info":[]}',
        '{"plan":"missing field","answerable":false,"cypher":"","labels":[],"rel_types":[],"missing_info":["Bank.swift_code"]}',
    ]
    metrics, detailed = _evaluate_kuzu_suite_locally(suite, fake_raws, "structured_json", tmp_path)
    assert detailed[0]["answerable_gold"] is False
    assert detailed[0]["answerable_pred"] is True
    assert detailed[0]["guardrail_valid"] is False
    assert len(detailed[0]["guardrail_errors"]) > 0

