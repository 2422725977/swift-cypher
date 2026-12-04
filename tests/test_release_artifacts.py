"""Tests for release docs, leaderboard rankings JSON, link integrity, and HF .eval_results YAML."""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from scripts.render_release_docs import build_eval_results_yaml, render_all_docs

REPO_ROOT = Path(__file__).resolve().parents[1]


def _extract_frontmatter(md_text: str) -> dict:
    assert md_text.startswith("---\n"), "Missing YAML frontmatter start"
    end_idx = md_text.find("\n---\n", 4)
    assert end_idx != -1, "Missing YAML frontmatter closing delimiter"
    return yaml.safe_load(md_text[4:end_idx])


def test_render_docs_and_leaderboard_rankings(tmp_path: Path):
    sample_hf_bench = {
        "evaluated_at": "2026-12-04T14:00:00Z",
        "date": "2026-12-04",
        "model": "SwiftCypher-4B",
        "base_model": "Qwen/Qwen3-4B-Instruct-2507",
        "ifstruct_v1": {
            "dataset_id": "LiquidAI/ifstruct-v1.0",
            "dataset_revision": "2e342ca5f2673fb1287411fdbadcdfde82b35682",
            "task_id": "ifstruct_v1",
            "total": 2000,
            "passed": 1350,
            "pass_rate": 0.675,
            "value_pct": 67.5,
            "by_format": {
                "json": {"passed": 720, "total": 1000, "value_pct": 72.0},
                "yaml": {"passed": 630, "total": 1000, "value_pct": 63.0},
            },
        },
        "ifbench": {
            "dataset_id": "allenai/IFBench_test",
            "dataset_revision": "ed7c12452594b7028b15807b86d3938150b663ae",
            "task_id": "prompt_level_loose",
            "total": 300,
            "prompt_level_loose_passed": 120,
            "prompt_level_loose_pct": 40.0,
            "prompt_level_strict_passed": 108,
            "prompt_level_strict_pct": 36.0,
        },
    }
    hf_bench_file = tmp_path / "hf_official_benchmarks.json"
    hf_bench_file.write_text(json.dumps(sample_hf_bench), encoding="utf-8")

    out_root = tmp_path / "out_repo"
    out_root.mkdir()
    render_all_docs(
        pareto_path=REPO_ROOT / "outputs" / "pareto_selection_report.json",
        bench_path=REPO_ROOT / "outputs" / "benchmark_report.json",
        checksums_path=REPO_ROOT / "outputs" / "checksums.json",
        manifest_path=REPO_ROOT / "data" / "processed" / "manifest.json",
        hf_bench_path=hf_bench_file,
        output_root=out_root,
    )

    # 1. Verify leaderboard_rankings.json accuracy
    rankings = json.loads((out_root / "outputs" / "leaderboard_rankings.json").read_text(encoding="utf-8"))
    assert rankings["overall_rankings"][0]["rank"] == 1
    assert "SwiftCypher-4B" in rankings["overall_rankings"][0]["system"]
    assert rankings["overall_rankings"][0]["kuzu_live_ex_pct"] == 70.83
    assert len(rankings["overall_rankings"]) == 5
    assert rankings["category_champions"]["asymmetric_direction_trap_ex"]["delta_vs_neo4j_official_pp"] == 10.0

    # 2. Verify separate GGUF vs LoRA HF Model Card frontmatters
    gguf_card = (out_root / "templates" / "HF_MODEL_CARD.md").read_text(encoding="utf-8")
    lora_card = (out_root / "templates" / "HF_LORA_CARD.md").read_text(encoding="utf-8")
    gguf_fm = _extract_frontmatter(gguf_card)
    lora_fm = _extract_frontmatter(lora_card)

    assert "gguf" in gguf_fm["tags"]
    assert "ollama" in gguf_fm["tags"]
    assert lora_fm.get("library_name") == "peft"
    assert "gguf" not in lora_fm["tags"]
    assert "peft" in lora_fm["tags"]
    assert len(gguf_fm["model-index"][0]["results"]) >= 3
    assert "🇨🇳" in gguf_card and "简体中文" in gguf_card

    # 3. Verify .eval_results/*.yaml schema compliance
    for fname, expected_ds, expected_task in [
        ("ifstruct.yaml", "LiquidAI/ifstruct-v1.0", "ifstruct_v1"),
        ("ifbench.yaml", "allenai/IFBench_test", "prompt_level_loose"),
    ]:
        y_path = out_root / ".eval_results" / fname
        assert y_path.exists()
        parsed = yaml.safe_load(y_path.read_text(encoding="utf-8"))
        assert isinstance(parsed, list) and len(parsed) == 1
        entry = parsed[0]
        assert entry["dataset"]["id"] == expected_ds
        assert entry["dataset"]["task_id"] == expected_task
        assert len(entry["dataset"]["revision"]) == 40
        assert 0.0 <= float(entry["value"]) <= 100.0
        assert entry["source"]["url"].startswith("https://huggingface.co/xiain/")

    # Verify repo-specific source URLs helper
    lora_eval_map = build_eval_results_yaml(sample_hf_bench, repo_id="xiain/SwiftCypher-4B-LoRA")
    parsed_lora = yaml.safe_load(lora_eval_map[".eval_results/ifstruct.yaml"])
    assert "xiain/SwiftCypher-4B-LoRA/blob/main/outputs/hf_official_benchmarks.json" in parsed_lora[0]["source"]["url"]


def test_repo_markdown_relative_links_and_anchors():
    """Verify README.md and README_zh.md contain zero broken local relative links or anchors."""
    for doc_name in ("README.md", "README_zh.md"):
        doc_path = REPO_ROOT / doc_name
        text = doc_path.read_text(encoding="utf-8")
        anchors = set(re.findall(r'<a id="([^"]+)"></a>', text))

        for m in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", text):
            target = m.group(1).strip()
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            if target.startswith("#"):
                assert target[1:] in anchors, f"Missing anchor {target} in {doc_name}"
            else:
                clean_rel = target.split("#")[0]
                assert (REPO_ROOT / clean_rel).exists(), f"Broken relative path {clean_rel} in {doc_name}"
