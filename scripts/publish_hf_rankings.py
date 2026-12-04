#!/usr/bin/env python3
"""Publish benchmark dataset, #1 leaderboard rankings, audit reports, and Model Cards to Hugging Face Hub.

Publishes atomically to:
1. Dataset `xiain/SwiftCypher-Kuzu-Live-300` (300 EN+ZH live execution cases + `eval.yaml` + Leaderboard)
2. Model `xiain/SwiftCypher-4B-GGUF` (using `templates/HF_MODEL_CARD.md` + full `outputs/*.json`)
3. Model `xiain/SwiftCypher-4B-LoRA` (using `templates/HF_LORA_CARD.md` + full `outputs/*.json`)
"""

from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
from typing import Any

from huggingface_hub import CommitOperationAdd, HfApi
import yaml

from scripts.render_release_docs import build_eval_results_yaml, render_all_docs
from swiftcypher.kuzu_bench import build_kuzu_suite

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_hf_token() -> str:
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        return token
    for env_path in (REPO_ROOT / ".env", Path.home() / ".env"):
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("HF_TOKEN="):
                    val = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val
    raise RuntimeError("HF_TOKEN missing from ~/.env or environment.")


def _build_dataset_card(
    rankings: dict[str, Any],
    *,
    bench_ds_repo: str,
    gguf_repo: str,
    lora_repo: str,
    gh_repo: str,
) -> tuple[str, str]:
    """Return `(README.md, eval.yaml)` for the public SwiftCypher-Kuzu-Live-300 dataset."""
    eval_yaml_dict = {
        "name": "SwiftCypher-Kuzu-Live-300",
        "description": (
            "Bilingual (150 EN + 150 ZH) Text-to-Cypher live graph execution benchmark across "
            "6 populated Kuzu property graphs, featuring 60 asymmetric relationship direction traps "
            "and 60 contrastive missing-schema refusals."
        ),
        "leaderboard": {"base_models_only": False},
        "tasks": [
            {"id": "execution_accuracy_all", "config": "default", "split": "test"},
            {"id": "execution_accuracy_zh", "config": "default", "split": "test"},
            {"id": "direction_trap_ex", "config": "default", "split": "test"},
            {"id": "refusal_f1", "config": "default", "split": "test"},
        ],
    }
    eval_yaml_str = yaml.safe_dump(eval_yaml_dict, sort_keys=False, allow_unicode=True)

    medal_map = {1: "🥇 **#1**", 2: "🥈 **#2**", 3: "🥉 **#3**", 4: "#4", 5: "#5"}
    rows_md: list[str] = []
    for r in rankings["overall_rankings"]:
        rk = medal_map.get(r["rank"], f"#{r['rank']}")
        rows_md.append(
            f"| {rk} | **{r['system']}** | {r['eval_track'].split(' ')[0]} {r['eval_track'].split(' ')[1]} | "
            f"**{r['kuzu_live_ex_pct']:.2f}%** | {r['kuzu_en_ex_pct']:.2f}% | {r['kuzu_zh_ex_pct']:.2f}% | "
            f"{r['direction_trap_ex_pct']:.2f}% | {r['refusal_f1_pct']:.2f}% | {r['p50_latency_ms']:.0f} ms |"
        )

    ds_readme = f"""---
license: apache-2.0
pretty_name: SwiftCypher-Kuzu-Live-300
language:
- en
- zh
task_categories:
- text-generation
size_categories:
- n<1K
tags:
- text2cypher
- text-to-cypher
- cypher
- neo4j
- kuzu
- graphrag
- benchmark
configs:
- config_name: default
  data_files:
  - split: test
    path: data/test.jsonl
---

# ⚡ SwiftCypher-Kuzu-Live-300 (Bilingual Text-to-Cypher Live Execution Benchmark)

**`SwiftCypher-Kuzu-Live-300`** is an open, zero-leakage **300-query bilingual (`150` English + `150` Chinese) Text-to-Cypher benchmark** scored by **true result-set execution equivalence (`EX`)** against 6 populated embedded C++ **Kùzu** property graphs (`fincen`, `ecommerce`, `org_hr`, `biomed`, `social_movies`, `supply_chain`).

Unlike static string-matching Cypher datasets, `SwiftCypher-Kuzu-Live-300` specifically stress-tests the two deadliest production GraphRAG failure modes:
1. **Asymmetric Relationship Direction Traps (`60` queries)**: e.g., `(:Account)-[:TRANSFERRED_TO]->(:Account)` and `(:Employee)-[:REPORTS_TO]->(:Employee)`, where flipping `->` and `<-` parses as valid Cypher syntax yet silently returns wrong or empty result sets.
2. **Three-Way Contrastive Missing-Schema Refusals (`60` queries)**: out-of-schema node labels, relationships, or properties where models must abstain (`answerable=false`) instead of hallucinating nonexistent attributes.

* **Reference Models**: [`{gguf_repo}`](https://huggingface.co/{gguf_repo}) · [`{lora_repo}`](https://huggingface.co/{lora_repo})
* **Evaluation Harness & Populated Graph Builder**: **[`https://github.com/{gh_repo}`](https://github.com/{gh_repo})** (`src/swiftcypher/kuzu_bench.py`)

## 🏆 Live Benchmark Leaderboard (3B–4B Lightweight Class)

| Rank | System / Model | Track | Live EX (All) ↑ | EN EX ↑ | ZH EX ↑ | Direction-Trap EX ↑ | Refusal F1 ↑ | `p50` Latency |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(rows_md)}

Full machine-readable rankings: [`leaderboard_rankings.json`](leaderboard_rankings.json).
"""
    return ds_readme, eval_yaml_str


def publish_rankings_to_hf(
    *,
    hf_namespace: str = "xiain",
    gh_repo: str = "2422725977/swift-cypher",
) -> dict[str, Any]:
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    token = _load_hf_token()
    api = HfApi(token=token)

    rankings = render_all_docs(
        pareto_path=REPO_ROOT / "outputs" / "pareto_selection_report.json",
        bench_path=REPO_ROOT / "outputs" / "benchmark_report.json",
        checksums_path=REPO_ROOT / "outputs" / "checksums.json",
        manifest_path=REPO_ROOT / "data" / "processed" / "manifest.json",
        hf_namespace=hf_namespace,
        gh_repo=gh_repo,
    )

    gguf_repo = f"{hf_namespace}/SwiftCypher-4B-GGUF"
    lora_repo = f"{hf_namespace}/SwiftCypher-4B-LoRA"
    bench_ds_repo = f"{hf_namespace}/SwiftCypher-Kuzu-Live-300"
    results: dict[str, Any] = {}

    # 1. Publish public Benchmark Dataset `xiain/SwiftCypher-Kuzu-Live-300` first
    api.create_repo(repo_id=bench_ds_repo, repo_type="dataset", private=False, exist_ok=True)
    cases = build_kuzu_suite()
    jsonl_bytes = ("\n".join(json.dumps(asdict(c), ensure_ascii=False) for c in cases) + "\n").encode("utf-8")
    ds_readme, eval_yaml_str = _build_dataset_card(
        rankings,
        bench_ds_repo=bench_ds_repo,
        gguf_repo=gguf_repo,
        lora_repo=lora_repo,
        gh_repo=gh_repo,
    )
    ds_commit = api.create_commit(
        repo_id=bench_ds_repo,
        repo_type="dataset",
        operations=[
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=ds_readme.encode("utf-8")),
            CommitOperationAdd(path_in_repo="eval.yaml", path_or_fileobj=eval_yaml_str.encode("utf-8")),
            CommitOperationAdd(path_in_repo="data/test.jsonl", path_or_fileobj=jsonl_bytes),
            CommitOperationAdd(
                path_in_repo="leaderboard_rankings.json",
                path_or_fileobj=(REPO_ROOT / "outputs" / "leaderboard_rankings.json").read_bytes(),
            ),
        ],
        commit_message="Publish SwiftCypher-Kuzu-Live-300 bilingual benchmark dataset, eval.yaml & #1-#5 leaderboard",
    )
    ds_info = api.dataset_info(repo_id=bench_ds_repo)
    results[bench_ds_repo] = {
        "commit_url": ds_commit.commit_url,
        "oid": ds_commit.oid,
        "files_in_repo": sorted(s.rfilename for s in ds_info.siblings),
    }
    print(f"Published benchmark dataset https://huggingface.co/datasets/{bench_ds_repo} -> {ds_commit.oid[:8]}")

    # 2. Publish upgraded Model Cards + full rankings & audit JSONs to both Model Repos
    hf_bench_path = REPO_ROOT / "outputs" / "hf_official_benchmarks.json"
    hf_bench: dict[str, Any] | None = None
    if hf_bench_path.exists():
        hf_bench = json.loads(hf_bench_path.read_text(encoding="utf-8"))

    shared_output_files = [
        "outputs/leaderboard_rankings.json",
        "outputs/benchmark_report.json",
        "outputs/pareto_selection_report.json",
        "outputs/checksums.json",
    ]
    if hf_bench_path.exists():
        shared_output_files.append("outputs/hf_official_benchmarks.json")

    for repo_id, card_template in [
        (gguf_repo, REPO_ROOT / "templates" / "HF_MODEL_CARD.md"),
        (lora_repo, REPO_ROOT / "templates" / "HF_LORA_CARD.md"),
    ]:
        operations: list[CommitOperationAdd] = [
            CommitOperationAdd(
                path_in_repo="README.md",
                path_or_fileobj=card_template.read_bytes(),
            )
        ]
        for rel_file in shared_output_files:
            operations.append(
                CommitOperationAdd(
                    path_in_repo=rel_file,
                    path_or_fileobj=(REPO_ROOT / rel_file).read_bytes(),
                )
            )
        if hf_bench is not None:
            eval_yaml_map = build_eval_results_yaml(hf_bench, repo_id=repo_id, hf_user=hf_namespace)
            for yaml_rel_path, yaml_str in eval_yaml_map.items():
                operations.append(
                    CommitOperationAdd(
                        path_in_repo=yaml_rel_path,
                        path_or_fileobj=yaml_str.encode("utf-8"),
                    )
                )

        commit_info = api.create_commit(
            repo_id=repo_id,
            repo_type="model",
            operations=operations,
            commit_message="Upload #1 leaderboard rankings, reproducible audit JSONs & upgraded bilingual Model Card",
        )
        info = api.model_info(repo_id=repo_id)
        results[repo_id] = {
            "commit_url": commit_info.commit_url,
            "oid": commit_info.oid,
            "files_in_repo": sorted(s.rfilename for s in info.siblings),
        }
        print(f"Published {len(operations)} artifacts to https://huggingface.co/{repo_id} -> {commit_info.oid[:8]}")

    return results


if __name__ == "__main__":
    summary = publish_rankings_to_hf()
    print(json.dumps(summary, indent=2))
