"""Tests for multi-core parallel dataset builder, task mix ratios, and zero-holdout leakage."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.build_dataset import build_all_splits, normalize_question_key
from swiftcypher.guardrail import validate_cypher
from swiftcypher.schema import parse_model_output


def test_synthetic_mini_build_zero_leakage_and_contract_validity(tmp_path: Path):
    """Fast offline unit test verifying parallel builder pipeline, ratios, and zero holdout leakage."""
    raw_train = [
        {
            "instance_id": f"tr_{i}",
            "question": f"Find movies where released > {1990 + (i % 30)} and return title #{i}",
            "schema": (
                "Node properties:\n- **Person**\n  - `name`: STRING\n  - `born`: INTEGER\n"
                "- **Movie**\n  - `title`: STRING\n  - `released`: INTEGER\n"
                "The relationships:\n(:Person)-[:ACTED_IN]->(:Movie)"
            ),
            "cypher": f"MATCH (p:Person)-[:ACTED_IN]->(m:Movie) WHERE m.released > {1990 + (i % 30)} RETURN m.title",
            "data_source": "synthetic_unit",
            "database_reference_alias": "movies",
        }
        for i in range(120)
    ]
    # Inject 1 leaked test question into raw_train to prove deduplicator strips it!
    raw_train.append(
        {
            "instance_id": "leak_1",
            "question": "Which actors acted in The Matrix?",
            "schema": raw_train[0]["schema"],
            "cypher": "MATCH (p:Person)-[:ACTED_IN]->(m:Movie {title: 'The Matrix'}) RETURN p.name",
            "data_source": "synthetic_unit",
            "database_reference_alias": "movies",
        }
    )
    raw_test = [
        {
            "instance_id": "te_1",
            "question": "Which actors acted in The Matrix?",
            "schema": raw_train[0]["schema"],
            "cypher": "MATCH (p:Person)-[:ACTED_IN]->(m:Movie {title: 'The Matrix'}) RETURN p.name",
            "data_source": "synthetic_unit",
            "database_reference_alias": "movies",
        }
    ]

    manifest = build_all_splits(
        out_dir=tmp_path,
        raw_train_override=raw_train,
        raw_test_override=raw_test,
        target_sft_total=200,
        target_dpo_total=40,
        max_workers=2,
        seed=42,
    )

    assert manifest["holdout_leak_count"] == 0
    ratios = manifest["sft_task_ratios"]
    assert 0.65 <= ratios["generate"] <= 0.75
    assert 0.17 <= ratios["repair"] <= 0.23
    assert 0.08 <= ratios["refusal_and_contrastive"] <= 0.14
    assert manifest["invalid_assistant_json_count"] == 0
    assert manifest["invalid_answerable_cypher_count"] == 0

    # Verify leaked question never appears in train_sft.jsonl
    leaked_q_key = normalize_question_key("Which actors acted in The Matrix?")
    train_lines = (tmp_path / "train_sft.jsonl").read_text(encoding="utf-8").splitlines()
    for line in train_lines:
        rec = json.loads(line)
        user_msg = rec["messages"][1]["content"]
        assert leaked_q_key not in normalize_question_key(user_msg)
        parsed = parse_model_output(rec["messages"][2]["content"], allow_raw_fallback=False)
        if parsed.answerable:
            assert validate_cypher(parsed.cypher).valid


@pytest.mark.skipif(
    not Path("data/processed/manifest.json").exists(),
    reason="Full dataset manifest not yet materialized in data/processed/",
)
def test_materialized_production_dataset_hygiene():
    manifest = json.loads(Path("data/processed/manifest.json").read_text(encoding="utf-8"))
    assert manifest["holdout_leak_count"] == 0
    assert manifest["sft_train_count"] >= 16000
    assert manifest["dpo_train_count"] >= 2500
    ratios = manifest["sft_task_ratios"]
    assert 0.67 <= ratios["generate"] <= 0.73
    assert 0.18 <= ratios["repair"] <= 0.22
    assert 0.09 <= ratios["refusal_and_contrastive"] <= 0.12
    assert manifest["invalid_assistant_json_count"] == 0
    assert manifest["invalid_answerable_cypher_count"] == 0
