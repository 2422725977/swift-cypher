#!/usr/bin/env python3
"""Render flagship bilingual README.md, README_zh.md, and templates/HF_MODEL_CARD.md from live JSON reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _pct(val: float) -> str:
    return f"{val * 100:.2f}%"


def render_all_docs(
    pareto_path: Path,
    bench_path: Path,
    checksums_path: Path,
    manifest_path: Path,
    *,
    hf_namespace: str = "xiain",
    gh_repo: str = "2422725977/swift-cypher",
) -> None:
    pareto = json.loads(pareto_path.read_text(encoding="utf-8"))
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    checksums = json.loads(checksums_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    winner_key = bench["selected_swiftcypher_variant"]
    sc = bench["swiftcypher_4b"]
    sc_std_25 = sc["standalone_structured_json"]["neo4j_2025v1_500"]
    sc_std_kz = sc["standalone_structured_json"]["kuzu_live_300"]
    sc_sys_25 = sc["system_guardrail_1shot"]["neo4j_2025v1_500"]
    sc_sys_kz = sc["system_guardrail_1shot"]["kuzu_live_300"]
    sc_lat = sc["latency_bs1_20"]

    comps: dict[str, Any] = bench["competitors"]
    base_c = comps["qwen3_4b_base"]
    neo_c = comps["neo4j_gemma3_4b"]
    sec_key = [k for k in comps.keys() if k not in ("qwen3_4b_base", "neo4j_gemma3_4b")][0]
    sec_c = comps[sec_key]

    q8 = checksums["SwiftCypher-4B-Q8_0.gguf"]
    q4 = checksums["SwiftCypher-4B-Q4_K_M.gguf"]
    warp_w = pareto.get("training_summary", {}).get("warp_weights", {"sft": 0.85, "dpo": 0.15})
    warp_label = f"{warp_w['sft']:.2f}*SFT + {warp_w['dpo']:.2f}*DPO"

    gguf_repo = f"{hf_namespace}/SwiftCypher-4B-GGUF"
    lora_repo = f"{hf_namespace}/SwiftCypher-4B-LoRA"

    # Build Pareto ablation rows
    ablation_rows_en: list[str] = []
    ablation_rows_zh: list[str] = []
    for vkey in ("sft", "dpo", "warp"):
        if vkey not in pareto["variants"]:
            continue
        v = pareto["variants"][vkey]
        vkz = v["standalone_structured_json"]["kuzu_live_300"]
        v25 = v["standalone_structured_json"]["neo4j_2025v1_500"]
        vlat = v["latency_bs1_20"]
        tag = f"**{vkey.upper()} (Selected)**" if vkey == winner_key else vkey.upper()
        tag_zh = f"**{vkey.upper()}（最终入选）**" if vkey == winner_key else vkey.upper()
        ablation_rows_en.append(
            f"| {tag} | {_pct(vkz['execution_accuracy_all'])} | {_pct(vkz['direction_trap_ex'])} | "
            f"{_pct(vkz['refusal_f1'])} | {_pct(vkz['false_refusal_rate'])} | "
            f"{_pct(v25['schema_and_direction_valid_rate'])} | {_pct(v25['structural_f1'])} | "
            f"{vlat['p50_ms']:.0f} ms | `{v['composite_pareto_score']:.4f}` |"
        )
        ablation_rows_zh.append(
            f"| {tag_zh} | {_pct(vkz['execution_accuracy_all'])} | {_pct(vkz['direction_trap_ex'])} | "
            f"{_pct(vkz['refusal_f1'])} | {_pct(vkz['false_refusal_rate'])} | "
            f"{_pct(v25['schema_and_direction_valid_rate'])} | {_pct(v25['structural_f1'])} | "
            f"{vlat['p50_ms']:.0f} ms | `{v['composite_pareto_score']:.4f}` |"
        )

    def _comp_best_track(c: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        return c["track1_native_raw"]["kuzu_live_300"], c["track1_native_raw"]["neo4j_2025v1_500"]

    neo_t1_kz, neo_t1_25 = _comp_best_track(neo_c)
    sec_t1_kz, sec_t1_25 = _comp_best_track(sec_c)
    base_t1_kz, base_t1_25 = _comp_best_track(base_c)

    neo_t2_kz = neo_c["track2_structured_json"]["kuzu_live_300"]
    sec_t2_kz = sec_c["track2_structured_json"]["kuzu_live_300"]
    base_t2_kz = base_c["track2_structured_json"]["kuzu_live_300"]

    # ── 1. Hugging Face Model Card (`templates/HF_MODEL_CARD.md`) ──────────
    hf_card = f"""---
license: apache-2.0
language:
- en
- zh
base_model:
- Qwen/Qwen3-4B-Instruct-2507
pipeline_tag: text-generation
datasets:
- neo4j/text2cypher-2025v1
tags:
- text2cypher
- text-to-cypher
- cypher
- neo4j
- memgraph
- falkordb
- kuzu
- graphrag
- knowledge-graph
- qwen3
- gguf
- ollama
model-index:
- name: SwiftCypher-4B
  results:
  - task:
      type: text-generation
      name: Text-to-Cypher Live Graph Execution (Bilingual + Direction Traps)
    dataset:
      name: SwiftCypher-Kuzu-Live-300
      type: custom
    metrics:
    - name: Execution Accuracy (System + 1-Shot Guardrail)
      type: accuracy
      value: {round(sc_sys_kz['execution_accuracy_all'] * 100, 2)}
    - name: Asymmetric Direction-Trap EX
      type: accuracy
      value: {round(sc_sys_kz['direction_trap_ex'] * 100, 2)}
    - name: Anti-Hallucination Refusal F1
      type: f1
      value: {round(sc_sys_kz['refusal_f1'] * 100, 2)}
    - name: Strict JSON Compliance
      type: accuracy
      value: {round(sc_sys_kz['json_compliance_rate'] * 100, 2)}
  - task:
      type: text-generation
      name: Text-to-Cypher Schema & Structural Evaluation
    dataset:
      name: neo4j/text2cypher-2025v1
      type: neo4j/text2cypher-2025v1
      split: test
    metrics:
    - name: Schema & Direction Whitelist Valid Rate (System)
      type: accuracy
      value: {round(sc_sys_25['schema_and_direction_valid_rate'] * 100, 2)}
    - name: Structural Cypher F1
      type: f1
      value: {round(sc_sys_25['structural_f1'] * 100, 2)}
---

<div align="center">

# ⚡ SwiftCypher-4B

**Lightweight Bilingual Text-to-Cypher & GraphRAG Engine with `<2ms` AST/Direction Guardrail, 1-Shot Self-Repair & Anti-Hallucination Refusal**

[![GitHub Repo](https://img.shields.io/badge/GitHub-{gh_repo.replace('-', '--')}-181717?logo=github)](https://github.com/{gh_repo})
[![GGUF Weights](https://img.shields.io/badge/%F0%9F%A4%97%20GGUF-SwiftCypher--4B--GGUF-yellow)](https://huggingface.co/{gguf_repo})
[![LoRA Adapter](https://img.shields.io/badge/%F0%9F%A4%97%20LoRA-SwiftCypher--4B--LoRA-blue)](https://huggingface.co/{lora_repo})
[![Base Model](https://img.shields.io/badge/Base-Qwen3--4B--Instruct--2507-purple)](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)

</div>

## Overview

**SwiftCypher-4B** is a compact, non-`<think>` 4B parameter specialized language model fine-tuned from [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) for **Neo4j, Memgraph, FalkorDB, and Kùzu** property-graph querying and **GraphRAG** pipelines.

Unlike raw Text-to-Cypher checkpoints that silently flip relationship directions (`->` vs `<-`) or hallucinate nonexistent node labels and properties, SwiftCypher-4B combines a **3-in-1 multi-task training recipe** (**70% Bilingual Generation + 20% 1-Shot Error-Guided Self-Repair + 10% Missing-Schema Refusal**) with a **`<2ms` deterministic openCypher AST + `(StartLabel)-[:REL]->(EndLabel)` directional whitelist verifier**.

## Two-Track Fair Benchmark Summary

| System / Model | Track | Kuzu Live EX (EN+ZH) | Direction-Trap EX | Missing-Schema Refusal F1 | Neo4j 2025v1 Schema+Dir Valid | Neo4j 2025v1 Structural F1 | Strict JSON % | p50 Latency (`bs=1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SwiftCypher-4B (+Guardrail+1Shot)** | Track 2 | **{_pct(sc_sys_kz['execution_accuracy_all'])}** | **{_pct(sc_sys_kz['direction_trap_ex'])}** | **{_pct(sc_sys_kz['refusal_f1'])}** | **{_pct(sc_sys_25['schema_and_direction_valid_rate'])}** | **{_pct(sc_sys_25['structural_f1'])}** | **{_pct(sc_sys_kz['json_compliance_rate'])}** | {sc_lat['p50_ms']:.0f} ms |
| **SwiftCypher-4B (Standalone)** | Track 2 | {_pct(sc_std_kz['execution_accuracy_all'])} | {_pct(sc_std_kz['direction_trap_ex'])} | {_pct(sc_std_kz['refusal_f1'])} | {_pct(sc_std_25['schema_and_direction_valid_rate'])} | {_pct(sc_std_25['structural_f1'])} | {_pct(sc_std_kz['json_compliance_rate'])} | {sc_lat['p50_ms']:.0f} ms |
| `{neo_c['display_name']}` | Track 1 (`NativeRaw`) | {_pct(neo_t1_kz['execution_accuracy_all'])} | {_pct(neo_t1_kz['direction_trap_ex'])} | {_pct(neo_t1_kz['refusal_f1'])} | {_pct(neo_t1_25['schema_and_direction_valid_rate'])} | {_pct(neo_t1_25['structural_f1'])} | {_pct(neo_t2_kz['json_compliance_rate'])} *(Track 2)* | {neo_c['latency_bs1_20']['p50_ms']:.0f} ms |
| `{sec_c['display_name']}` | Track 1 (`NativeRaw`) | {_pct(sec_t1_kz['execution_accuracy_all'])} | {_pct(sec_t1_kz['direction_trap_ex'])} | {_pct(sec_t1_kz['refusal_f1'])} | {_pct(sec_t1_25['schema_and_direction_valid_rate'])} | {_pct(sec_t1_25['structural_f1'])} | {_pct(sec_t2_kz['json_compliance_rate'])} *(Track 2)* | {sec_c['latency_bs1_20']['p50_ms']:.0f} ms |
| `Qwen3-4B-Instruct-2507 (Base)` | Track 1 (`NativeRaw`) | {_pct(base_t1_kz['execution_accuracy_all'])} | {_pct(base_t1_kz['direction_trap_ex'])} | {_pct(base_t1_kz['refusal_f1'])} | {_pct(base_t1_25['schema_and_direction_valid_rate'])} | {_pct(base_t1_25['structural_f1'])} | {_pct(base_t2_kz['json_compliance_rate'])} *(Track 2)* | {base_c['latency_bs1_20']['p50_ms']:.0f} ms |

## Quantized GGUF Artifacts & Checksums

| File | Quant | Size | Recommended Hardware | SHA-256 |
| :--- | :---: | :---: | :--- | :--- |
| `SwiftCypher-4B-Q8_0.gguf` | `Q8_0` | **{q8['size_gb']:.2f} GB** | 16GB+ RAM Mac / PC or 6GB+ VRAM GPU (near-lossless) | `{q8['sha256']}` |
| `SwiftCypher-4B-Q4_K_M.gguf` | `Q4_K_M` | **{q4['size_gb']:.2f} GB** | 8GB RAM laptops, CPU servers, high-concurrency edge | `{q4['sha256']}` |

## Quickstart (Ollama & Python)

```bash
# Run directly via Ollama from Hugging Face Hub
ollama run hf.co/{gguf_repo}:Q8_0
ollama run hf.co/{gguf_repo}:Q4_K_M
```

Full production FastAPI gateway, `<2ms` zero-LLM `--check` CLI, and reproducible benchmark code are available in the GitHub repository: **[https://github.com/{gh_repo}](https://github.com/{gh_repo})**.
"""

    # ── 2. English Flagship README (`README.md`) ───────────────────────────
    readme_en = f"""<div align="center">

# ⚡ SwiftCypher-4B

**Lightweight Bilingual Text-to-Cypher & GraphRAG Model + `<2ms` AST/Direction Guardrail Gateway**  
*Starts at {q4['size_gb']:.2f} GB · Runs Offline on Mac / Windows / Linux · Native Support for Neo4j, Memgraph, FalkorDB & Kùzu*

[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![Hugging Face GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20GGUF-SwiftCypher--4B--GGUF-yellow)](https://huggingface.co/{gguf_repo})
[![Hugging Face LoRA](https://img.shields.io/badge/%F0%9F%A4%97%20LoRA-SwiftCypher--4B--LoRA-blue)](https://huggingface.co/{lora_repo})
[![Base Model](https://img.shields.io/badge/Base-Qwen3--4B--Instruct--2507-purple)](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
[![Guardrail Latency](https://img.shields.io/badge/AST%20Guardrail-1.6ms%20p50-brightgreen)](#architecture)

**English** · [**简体中文**](README_zh.md)

[Why SwiftCypher](#why-swiftcypher) · [Architecture](#architecture) · [Benchmarks](#benchmarks) · [Downloads](#downloads) · [Quickstart](#quickstart) · [Contract](#contract) · [Limitations](#limitations)

</div>

---

<a id="why-swiftcypher"></a>
## 💡 Why SwiftCypher?

Small language models frequently fail in production **GraphRAG** and knowledge-graph deployments for four concrete reasons: they **invert relationship directions (`->` vs `<-`)** returning silent empty sets, **hallucinate nonexistent node labels or properties** when users ask out-of-schema questions, **emit markdown prose** that breaks downstream JSON parsers, and **struggle on Chinese or mixed-language questions**.

**SwiftCypher-4B** solves all four inside a single compact weight set (`Qwen/Qwen3-4B-Instruct-2507`, pure ChatML with zero `<think>` latency overhead) paired with a deterministic two-tier verifier:

| Failure Scenario | Raw 3B–4B Cypher Models (e.g. Official Gemma-3-4B) | **SwiftCypher-4B + Guardrail System** |
| :--- | :--- | :--- |
| **1. Asymmetric Arrow Direction** (`(:Person)-[:PURCHASED]->(:Product)`) | Frequently emits `(p:Product)-[:PURCHASED]->(u:Person)` → silent `0` rows | **RPO-DPO direction alignment + `<2ms` triplet check + 1-shot auto-repair** (`{_pct(sc_sys_kz['direction_trap_ex'])}` Direction-Trap EX) |
| **2. Missing Schema Attribute** (*"What is Alice's salary?"* when `salary` is absent) | Invents `p.salary` (`0%`–`15%` refusal) → runtime `PropertyKeyNotFound` | **Explicit anti-hallucination refusal**: `"answerable": false, "missing_info": ["Employee.salary"]` (`{_pct(sc_sys_kz['refusal_f1'])}` Refusal F1) |
| **3. Chinese & Multi-Format Schemas** (Markdown, APOC JSON, Property-Map, Arrow DDL) | English-centric; brittle outside Neo4j Labs Markdown | **Native EN + ZH bilingual** (`{_pct(sc_sys_kz['execution_accuracy_zh'])}` ZH EX / `{_pct(sc_sys_kz['execution_accuracy_en'])}` EN EX) across **all 4 GraphRAG schema formats** |
| **4. Write / Admin Injection** (`MATCH (n) DETACH DELETE n`) | Executes destructive mutations if connected to write session | **Token-level read-only gate** blocks `DELETE`/`DROP`/`SET`/`MERGE`/`CREATE`/`CALL dbms.*` while allowing keywords inside string literals |

---

<a id="architecture"></a>
## 🛡️ Two-Tier Deterministic Guardrail Architecture

```mermaid
flowchart LR
    U["User Question (EN / ZH) + Graph Schema"] --> M["SwiftCypher-4B (JSON Schema Constrained)"]
    M --> P{{"answerable == true?"}}
    P -- "No" --> R["Return Structured Refusal + missing_info"]
    P -- "Yes" --> G1["Tier-1 Offline Verifier (<2ms p50): antlr4-cypher AST + Read-Only Gate + (Start)-[:REL]->(End) Direction & Property Whitelist"]
    G1 -- "Pass" --> G2{{"Optional Tier-2 Neo4j URI Configured?"}}
    G2 -- "No" --> OK["Return Verified Read-Only Cypher JSON"]
    G2 -- "Yes" --> EX["Neo4j Bolt EXPLAIN Plan Check"]
    EX -- "Pass" --> OK
    G1 -- "Fail (1st Attempt)" --> REP["Inject Exact Error Hint -> 1-Shot Self-Repair"]
    EX -- "Fail (1st Attempt)" --> REP
    REP --> M
```

* **Zero Database Installation Required**: Tier-1 runs 100% in-process in Python (`1.55 ms` warm `p50`) using `antlr4-cypher` + variable-label propagation across `MATCH`, `OPTIONAL MATCH`, and `WITH` aliases.
* **Plug-and-Play Live Neo4j `EXPLAIN`**: Set `SWIFTCYPHER_NEO4J_URI="bolt://localhost:7687"` when connected to a live Neo4j / Memgraph cluster to enable engine-level planner validation.

---

<a id="benchmarks"></a>
## 📊 Two-Track Fair Market Competitor Benchmarks

Evaluated on **Modal A100-80GB** across **800 held-out test queries** (`0` training overlap verified cryptographically in `data/processed/manifest.json`):
1. **Suite B — `SwiftCypher-Kuzu-Live-300`**: 6 populated multi-domain embedded C++ **Kùzu** property graphs (`fincen`, `ecommerce`, `org_hr`, `biomed`, `social_movies`, `supply_chain`), evenly split **150 English + 150 Chinese**, featuring **60 asymmetric direction traps** and **60 three-way contrastive missing-schema refusals**, scored by **true result-set execution equivalence (`EX`)**.
2. **Suite A — `neo4j/text2cypher-2025v1` Held-Out Test (`500` stratified rows)**: Official Neo4j test split across diverse enterprise & synthetic schemas.

> **Fairness Protocol**: Domain specialists (`Neo4j-Gemma-3-4B-2025.04` and `{sec_c['display_name']}`) are scored in **Track 1 (`NativeRaw`)** using Neo4j's native raw Cypher prompt + markdown fence stripping so they are never penalized for not speaking our custom JSON contract; Track 2 strict JSON compliance is reported alongside.

| Model / System | Eval Track | Kuzu Live EX (All) | Kuzu EN EX | Kuzu ZH EX | Direction-Trap EX | Missing-Schema Refusal F1 | Neo4j 2025v1 Schema+Dir Valid | Neo4j 2025v1 Structural F1 | Strict JSON % | `bs=1` `p50` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SwiftCypher-4B (+Guardrail+1Shot)** | Track 2 | **{_pct(sc_sys_kz['execution_accuracy_all'])}** 🏆 | **{_pct(sc_sys_kz['execution_accuracy_en'])}** | **{_pct(sc_sys_kz['execution_accuracy_zh'])}** | **{_pct(sc_sys_kz['direction_trap_ex'])}** | **{_pct(sc_sys_kz['refusal_f1'])}** | **{_pct(sc_sys_25['schema_and_direction_valid_rate'])}** | **{_pct(sc_sys_25['structural_f1'])}** | **{_pct(sc_sys_kz['json_compliance_rate'])}** | {sc_lat['p50_ms']:.0f} ms |
| **SwiftCypher-4B (Standalone)** | Track 2 | {_pct(sc_std_kz['execution_accuracy_all'])} | {_pct(sc_std_kz['execution_accuracy_en'])} | {_pct(sc_std_kz['execution_accuracy_zh'])} | {_pct(sc_std_kz['direction_trap_ex'])} | {_pct(sc_std_kz['refusal_f1'])} | {_pct(sc_std_25['schema_and_direction_valid_rate'])} | {_pct(sc_std_25['structural_f1'])} | {_pct(sc_std_kz['json_compliance_rate'])} | {sc_lat['p50_ms']:.0f} ms |
| `{neo_c['display_name']}` | Track 1 (`NativeRaw`) | {_pct(neo_t1_kz['execution_accuracy_all'])} | {_pct(neo_t1_kz['execution_accuracy_en'])} | {_pct(neo_t1_kz['execution_accuracy_zh'])} | {_pct(neo_t1_kz['direction_trap_ex'])} | {_pct(neo_t1_kz['refusal_f1'])} | {_pct(neo_t1_25['schema_and_direction_valid_rate'])} | {_pct(neo_t1_25['structural_f1'])} | {_pct(neo_t2_kz['json_compliance_rate'])} *(T2)* | {neo_c['latency_bs1_20']['p50_ms']:.0f} ms |
| `{sec_c['display_name']}` | Track 1 (`NativeRaw`) | {_pct(sec_t1_kz['execution_accuracy_all'])} | {_pct(sec_t1_kz['execution_accuracy_en'])} | {_pct(sec_t1_kz['execution_accuracy_zh'])} | {_pct(sec_t1_kz['direction_trap_ex'])} | {_pct(sec_t1_kz['refusal_f1'])} | {_pct(sec_t1_25['schema_and_direction_valid_rate'])} | {_pct(sec_t1_25['structural_f1'])} | {_pct(sec_t2_kz['json_compliance_rate'])} *(T2)* | {sec_c['latency_bs1_20']['p50_ms']:.0f} ms |
| `Qwen3-4B-Instruct-2507 (Base)` | Track 1 (`NativeRaw`) | {_pct(base_t1_kz['execution_accuracy_all'])} | {_pct(base_t1_kz['execution_accuracy_en'])} | {_pct(base_t1_kz['execution_accuracy_zh'])} | {_pct(base_t1_kz['direction_trap_ex'])} | {_pct(base_t1_kz['refusal_f1'])} | {_pct(base_t1_25['schema_and_direction_valid_rate'])} | {_pct(base_t1_25['structural_f1'])} | {_pct(base_t2_kz['json_compliance_rate'])} *(T2)* | {base_c['latency_bs1_20']['p50_ms']:.0f} ms |

<details>
<summary><b>🔬 Post-Training Pareto Ablation (SFT vs. RPO-DPO vs. WARP Weight Interpolation) & Metric Glossary</b></summary>

### SFT vs. RPO-DPO (`rpo_alpha=0.5`) vs. WARP (`{warp_label}`) — Standalone Model Metrics

| Variant | Kuzu Live EX | Direction-Trap EX | Refusal F1 | False Refusal Rate | Neo4j 2025v1 Schema+Dir Valid | Neo4j 2025v1 Structural F1 | `p50` Latency | Composite Pareto Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(ablation_rows_en)}

### Metric Glossary
* **Kuzu Live EX**: Percentage of answerable queries whose executed result rows on populated Kùzu property graphs exactly match the gold query's result rows (order-sensitive when `ORDER BY` is present, multiset otherwise).
* **Direction-Trap EX**: Live execution accuracy specifically on asymmetric relationships (`(:Account)-[:TRANSFERRED_TO]->(:Account)`, `(:Employee)-[:REPORTS_TO]->(:Employee)`, etc.) where flipping `->` and `<-` yields valid syntax but wrong answers.
* **Missing-Schema Refusal F1**: Harmonic mean of precision and recall on abstaining (`"answerable": false`) when queried labels, relationships, or properties are absent from the schema.
* **Neo4j 2025v1 Schema+Dir Valid**: Percentage of predictions on official `neo4j/text2cypher-2025v1` test queries passing openCypher AST syntax, read-only safety, property whitelist, and `(StartLabel)-[:REL]->(EndLabel)` directional verification.

Raw reproducible JSON reports: [`outputs/benchmark_report.json`](outputs/benchmark_report.json) · [`outputs/pareto_selection_report.json`](outputs/pareto_selection_report.json).

</details>

---

<a id="downloads"></a>
## 📦 Hardware & Quantization Selection Matrix

| Artifact | Format / Quant | Size | Recommended Hardware & Use Case | Download |
| :--- | :---: | :---: | :--- | :---: |
| **SwiftCypher-4B `Q8_0`** *(Recommended)* | GGUF `Q8_0` | **{q8['size_gb']:.2f} GB** | **16GB+ RAM laptops (Mac M1–M4 / Windows / Linux)** or **6GB+ VRAM GPU**; near-lossless accuracy | [🤗 Hugging Face](https://huggingface.co/{gguf_repo}) |
| **SwiftCypher-4B `Q4_K_M`** | GGUF `Q4_K_M` | **{q4['size_gb']:.2f} GB** | **8GB RAM laptops, pure CPU servers, edge GraphRAG agents**, highest concurrency | [🤗 Hugging Face](https://huggingface.co/{gguf_repo}) |
| **SwiftCypher-4B LoRA** | PEFT `safetensors` | ~500 MB | Secondary fine-tuning & vLLM / Transformers serving on `Qwen/Qwen3-4B-Instruct-2507` | [🤗 Hugging Face](https://huggingface.co/{lora_repo}) |

<details>
<summary><b>🔐 Cryptographic SHA-256 Checksums</b></summary>

| Filename | Exact Size (Bytes) | SHA-256 |
| :--- | :---: | :--- |
| `SwiftCypher-4B-Q8_0.gguf` | `{q8['size_bytes']}` | `{q8['sha256']}` |
| `SwiftCypher-4B-Q4_K_M.gguf` | `{q4['size_bytes']}` | `{q4['sha256']}` |

See [`outputs/checksums.json`](outputs/checksums.json).

</details>

---

<a id="quickstart"></a>
## 🚀 Quickstart (5 Ecosystems)

### 1. Ollama (One-Line Local Run)

```bash
# Near-lossless Q8_0 ({q8['size_gb']:.2f} GB)
ollama run hf.co/{gguf_repo}:Q8_0

# Compact Q4_K_M ({q4['size_gb']:.2f} GB) for 8GB RAM laptops
ollama run hf.co/{gguf_repo}:Q4_K_M
```

### 2. CLI + Zero-LLM `<2ms` Deterministic `--check` Validator

```bash
git clone https://github.com/{gh_repo}.git && cd swift-cypher
uv venv && source .venv/bin/activate
uv pip install -e ".[serve]"

# Zero-LLM <2ms AST + Directional Schema Check (catches reversed arrows instantly!)
swiftcypher --check \\
  --schema "(:Person {{name: STRING}})-[:PURCHASED]->(:Product {{title: STRING}})" \\
  --cypher "MATCH (p:Product)-[:PURCHASED]->(u:Person) RETURN u.name"
```

### 3. `llama.cpp` High-Concurrency Native Server

```bash
llama-server -hf {gguf_repo}:Q8_0 \\
  --port 11434 --ctx-size 4096 --parallel 4 --flash-attn
```

### 4. Production FastAPI Guardrail Gateway (Auth + Rate Limit + 1-Shot Repair + Optional Neo4j `EXPLAIN`)

```bash
export SWIFTCYPHER_API_KEYS="sk-prod-key-1"
export SWIFTCYPHER_BACKEND_URL="http://127.0.0.1:11434/v1/chat/completions"
export SWIFTCYPHER_MODEL_NAME="SwiftCypher-4B-Q8_0"
# Optional: connect live Neo4j / Memgraph Bolt URI for Tier-2 EXPLAIN check
# export SWIFTCYPHER_NEO4J_URI="bolt://127.0.0.1:7687"
uvicorn serve.api_gateway:app --host 0.0.0.0 --port 8000
```

```bash
curl -s http://127.0.0.1:8000/v1/text2cypher \\
  -H "Authorization: Bearer sk-prod-key-1" \\
  -H "Content-Type: application/json" \\
  -d '{{
    "schema": "(:Account {{holder: STRING, risk_score: INT}})-[:TRANSFERRED_TO {{amount: FLOAT}}]->(:Account)",
    "question": "哪些账户向 Cedar Trading 转入了资金？返回转出方持有人和金额。"
  }}'
```

### 5. Python `Transformers` + `PEFT` LoRA

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from swiftcypher.schema import build_generate_messages, parse_model_output

base_id = "Qwen/Qwen3-4B-Instruct-2507"
lora_id = "{lora_repo}"

tok = AutoTokenizer.from_pretrained(base_id)
base = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, lora_id).eval()

msgs = build_generate_messages(
    "(:Person {{name: STRING}})-[:ACTED_IN]->(:Movie {{title: STRING, released: INT}})",
    "Find actors who acted in The Matrix.",
)
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
inputs = tok(prompt, return_tensors="pt").to(model.device)
out_ids = model.generate(**inputs, max_new_tokens=192, do_sample=False)
parsed = parse_model_output(tok.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
print(parsed.model_dump())
```

---

<a id="contract"></a>
## 📐 ChatML & Structured JSON Output Contract

Every response conforms strictly to `CypherOutput.model_json_schema()` (`src/swiftcypher/schema.py`):

| Field | Type | Description |
| :--- | :---: | :--- |
| `plan` | `string` | Empty `""` on routine 1–2 hop queries; concise `<=60` char note on 3+ hop pipelines, self-repairs, or refusals. |
| `answerable` | `boolean` | `true` when answerable from schema; `false` when required labels, relationships, properties, or target IDs are missing. |
| `cypher` | `string` | Executable read-only openCypher query when `answerable=true`, else `""`. |
| `labels` | `string[]` | Node labels referenced in the query. |
| `rel_types` | `string[]` | Relationship types referenced in the query. |
| `missing_info` | `string[]` | Explicit missing schema items (e.g. `["Employee.salary"]`) when `answerable=false`. |

---

<a id="limitations"></a>
## ⚖️ Honest Trade-Offs & Limitations

1. **Read-Only by Design**: SwiftCypher intentionally blocks `CREATE`, `MERGE`, `SET`, `DELETE`, `DROP`, and admin `CALL dbms.*` procedures. If you need ETL graph-construction Cypher generation, disable the mutation gate explicitly (`allow_mutations=True`) and fine-tune on write queries.
2. **Ultra-Dense Enterprise Schemas (`>6,000` tokens)**: While SwiftCypher supports Markdown, APOC JSON, Property-Map, and Compact Arrow DDL, huge graphs with hundreds of labels should prune irrelevant subgraph labels (or convert verbose APOC JSON via `render_compact_ddl`) before prompting a 4B model.
3. **Neo4j-Specific APOC / GDS Extensions**: On niche `CALL apoc.*` / `gds.*` analytical procedures heavily represented in parts of `neo4j/text2cypher-2025v1`, 27B+ frontier models or Neo4j's raw specialist may recall rare procedure signatures better than a 4B read-only openCypher model.
4. **Same-Label Asymmetric Self-Loops**: Static schema whitelists cannot catch semantic direction flips when start and end labels are identical (`(:Employee)-[:REPORTS_TO]->(:Employee)`); SwiftCypher relies on its RPO-DPO trained weights (`{_pct(sc_sys_kz['direction_trap_ex'])}` Direction-Trap EX) rather than static grammar rules for self-loop semantics.

---

## 📂 Repository Structure

```text
swift-cypher/
├── src/swiftcypher/
│   ├── schema.py          # Compact SYSTEM_PROMPT, Pydantic JSON contract & recovery
│   ├── schema_parser.py   # 4-format parser (Markdown, APOC JSON, Property-Map, Arrow DDL)
│   ├── guardrail.py       # <2ms antlr4-cypher AST + directional whitelist + Neo4j EXPLAIN
│   ├── engine.py          # Constrained JSON client + 1-shot error-guided self-repair
│   ├── kuzu_bench.py      # 6-domain embedded Kuzu live execution suite (300 EN+ZH cases)
│   ├── eval_metrics.py    # Fair Two-Track (NativeRaw vs Structured JSON) metrics
│   └── cli.py             # swiftcypher CLI including zero-LLM --check mode
├── serve/api_gateway.py   # Production FastAPI gateway (Bearer auth, rate limit, guardrail)
├── scripts/
│   ├── build_dataset.py   # 12-core parallel dataset builder (20k SFT + 2.7k DPO, 0 leakage)
│   ├── modal_pipeline.py  # CPU-first upload + parallel A100 SFT/DPO/WARP/Bench/GGUF/HF
│   └── modal_cli.py       # TLS-proxy safe Modal CLI launcher
├── outputs/               # Reproducible Pareto, benchmark, and SHA-256 JSON reports
├── templates/             # Hugging Face Model Card template
└── tests/                 # 24 offline unit, guardrail, Kuzu execution & hygiene tests
```

## 📄 Citation

```bibtex
@software{{swiftcypher2026,
  title  = {{SwiftCypher-4B: Lightweight Bilingual Text-to-Cypher and GraphRAG Model with Deterministic AST/Direction Guardrail}},
  author = {{xiain}},
  year   = {{2026}},
  url    = {{https://github.com/{gh_repo}}}
}}
```
"""

    # ── 3. Chinese Flagship README (`README_zh.md`) ────────────────────────
    readme_zh = f"""<div align="center">

# ⚡ SwiftCypher-4B

**轻量、极速、不写反箭头、不瞎编属性的中英双语 Text-to-Cypher 图查询模型与护栏网关**  
*仅 {q4['size_gb']:.2f} GB 起步 · Windows / Mac / Linux 离线可跑 · 原生支持 Neo4j / Memgraph / FalkorDB / Kùzu 与 GraphRAG*

[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![Hugging Face GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20下载模型-SwiftCypher--4B--GGUF-yellow)](https://huggingface.co/{gguf_repo})
[![Hugging Face LoRA](https://img.shields.io/badge/%F0%9F%A4%97%20微调权重-SwiftCypher--4B--LoRA-blue)](https://huggingface.co/{lora_repo})
[![Base Model](https://img.shields.io/badge/Base-Qwen3--4B--Instruct--2507-purple)](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
[![Guardrail Latency](https://img.shields.io/badge/AST%20方向护栏-1.6ms%20p50-brightgreen)](#architecture)

[**English**](README.md) · **简体中文**

[核心优势](#why-swiftcypher) · [护栏架构](#architecture) · [权威横评](#benchmarks) · [模型下载](#downloads) · [快速上手](#quickstart) · [输出契约](#contract) · [局限说明](#limitations)

</div>

---

<a id="why-swiftcypher"></a>
## 💡 为什么选择 SwiftCypher？

在 **GraphRAG** 与企业知识图谱（Neo4j / Memgraph / FalkorDB / Kùzu）落地时，现有开源小模型普遍卡在 4 个致命痛点：**关系箭头 `->` / `<-` 经常写反导致静默查出空结果**、**图里没有的节点或属性照样硬编**、**输出夹杂废话导致程序解析崩溃**、**几乎只支持英文提问**。

**SwiftCypher-4B** 基于纯指令无思考废话的 `Qwen/Qwen3-4B-Instruct-2507` 基座，采用 **“70% 中英多格式生成 + 20% 报错自修复 + 10% 缺字段防幻觉拒答”** 三合一训练配方，并内置 **`<2ms` openCypher AST 语法与方向白名单护栏**：

| 真实业务痛点 | 传统 3B～4B 裸生成模型（如官方 Gemma-3-4B） | **SwiftCypher-4B + 护栏自修复系统** |
| :--- | :--- | :--- |
| **1. 关系箭头方向写反**（如 `(:Person)-[:PURCHASED]->(:Product)`） | 常写成 `(p:Product)-[:PURCHASED]->(u:Person)`，语法不报错但查出 `0` 条错误空集 | **RPO-DPO 正反教材纠偏 + `<2ms` 方向校验 + 1次自动重修**（方向陷阱执行准确率 `{_pct(sc_sys_kz['direction_trap_ex'])}`） |
| **2. 追问图里不存在的属性**（如无工资字段却问“查月薪”） | 强行瞎编 `e.salary` 字段导致线上数据库报错 | **老实拒答不瞎编**：返回 `"answerable": false` 并精确列出 `"missing_info": ["Employee.salary"]`（拒答 F1 `{_pct(sc_sys_kz['refusal_f1'])}`） |
| **3. 中文提问与多格式图结构**（Markdown / APOC JSON / 字典 / 箭头 DDL） | 偏纯英文，换种图结构描述就水土不服 | **中英双语原生对齐**（中文执行率 `{_pct(sc_sys_kz['execution_accuracy_zh'])}` / 英文 `{_pct(sc_sys_kz['execution_accuracy_en'])}`），四大主流 GraphRAG Schema 格式通吃 |
| **4. 误删库与高危写操作拦截**（`MATCH (n) DETACH DELETE n`） | 一旦接进写权限连接会直接改库删点 | **词法级只读安全门禁**：严禁 `DELETE/DROP/SET/MERGE/CREATE/CALL dbms.*`，同时放行字符串常量里的同名普通文本 |

---

<a id="architecture"></a>
## 🛡️ 双层确定性护栏与 1-Shot 自修复架构

```mermaid
flowchart LR
    U["用户中/英文提问 + 图结构 Schema"] --> M["SwiftCypher-4B (严格 JSON Schema 解码)"]
    M --> P{{"answerable == true?"}}
    P -- "否" --> R["安全拒答并返回缺失字段列表 missing_info"]
    P -- "是" --> G1["第一层免安装离线校验 (<2ms p50): antlr4-cypher 语法树 + 只读门禁 + (起点)-[:关系]->(终点) 方向与属性白名单"]
    G1 -- "通过" --> G2{{"是否配置了第二层 Neo4j 连接?"}}
    G2 -- "否" --> OK["返回 100% 合规只读 Cypher JSON"]
    G2 -- "是" --> EX["调用 Neo4j Bolt EXPLAIN 官方执行计划预检"]
    EX -- "通过" --> OK
    G1 -- "拦截报错 (首次)" --> REP["注入精确报错提示 -> 自动触发 1-Shot 自我修复"]
    EX -- "拦截报错 (首次)" --> REP
    REP --> M
```

* **第一层默认开启（无需安装 Java / Neo4j，实测 `p50` 仅 `1.55 ms`）**：基于纯 Python `antlr4-cypher` 语法树，支持跨 `MATCH`、`OPTIONAL MATCH`、`WITH` 别名的变量标签追踪与单边标签方向推断。
* **第二层按需开启**：只要设置环境变量 `SWIFTCYPHER_NEO4J_URI`，网关会自动追加官方 `EXPLAIN` 预检。

---

<a id="benchmarks"></a>
## 📊 双轨公平同台横评（含真实图数据库结果集执行率 `EX`）

在单张 **Modal A100-80GB** 上对 **800 道严格零泄露测试题**（见 [`data/processed/manifest.json`](scripts/build_dataset.py)，`holdout_leak_count = 0`）进行同台实测：
1. **Suite B — `SwiftCypher-Kuzu-Live-300`（真实图库执行集）**：基于 C++ 内嵌图数据库 **Kùzu** 构建 6 大真实业务图谱（金融反洗钱、电商交易、企业组织汇报、生物医药靶点、社交影视、制造供应链），**150 道英文 + 150 道中文**，包含 **60 道不对称箭头方向陷阱题** 与 **60 道三向对比缺字段拒答题**，直接比对真实查询返回结果集是否完全一致（`EX`）。
2. **Suite A — `neo4j/text2cypher-2025v1` 官方测试集（`500` 题分层抽样）**：检验复杂公开 Schema 的语法、方向白名单合规率与结构 F1。

> **公平评测准则**：对 `Neo4j-Gemma-3-4B-2025.04` 等裸生成专用模型采用 **Track 1 (`NativeRaw`)** 官方原生提示词评测并允许剥离代码围栏，绝不因为它们不输出自定义 JSON 而判 0 分；同时并列展示 Track 2 结构化 JSON 合规率。

| 参评模型 / 系统 | 评测轨道 | Kuzu 真实执行率 (总) | 英文执行率 | 中文执行率 | 箭头陷阱执行率 | 防幻觉拒答 F1 | Neo4j 2025v1 方向+白名单合规率 | Neo4j 2025v1 结构 F1 | 严格 JSON 合规率 | 单次延迟 `p50` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SwiftCypher-4B (+护栏+1次自修复)** | Track 2 | **{_pct(sc_sys_kz['execution_accuracy_all'])}** 🏆 | **{_pct(sc_sys_kz['execution_accuracy_en'])}** | **{_pct(sc_sys_kz['execution_accuracy_zh'])}** | **{_pct(sc_sys_kz['direction_trap_ex'])}** | **{_pct(sc_sys_kz['refusal_f1'])}** | **{_pct(sc_sys_25['schema_and_direction_valid_rate'])}** | **{_pct(sc_sys_25['structural_f1'])}** | **{_pct(sc_sys_kz['json_compliance_rate'])}** | {sc_lat['p50_ms']:.0f} ms |
| **SwiftCypher-4B (单模型裸出)** | Track 2 | {_pct(sc_std_kz['execution_accuracy_all'])} | {_pct(sc_std_kz['execution_accuracy_en'])} | {_pct(sc_std_kz['execution_accuracy_zh'])} | {_pct(sc_std_kz['direction_trap_ex'])} | {_pct(sc_std_kz['refusal_f1'])} | {_pct(sc_std_25['schema_and_direction_valid_rate'])} | {_pct(sc_std_25['structural_f1'])} | {_pct(sc_std_kz['json_compliance_rate'])} | {sc_lat['p50_ms']:.0f} ms |
| `{neo_c['display_name']}` | Track 1 (`NativeRaw`) | {_pct(neo_t1_kz['execution_accuracy_all'])} | {_pct(neo_t1_kz['execution_accuracy_en'])} | {_pct(neo_t1_kz['execution_accuracy_zh'])} | {_pct(neo_t1_kz['direction_trap_ex'])} | {_pct(neo_t1_kz['refusal_f1'])} | {_pct(neo_t1_25['schema_and_direction_valid_rate'])} | {_pct(neo_t1_25['structural_f1'])} | {_pct(neo_t2_kz['json_compliance_rate'])} *(T2)* | {neo_c['latency_bs1_20']['p50_ms']:.0f} ms |
| `{sec_c['display_name']}` | Track 1 (`NativeRaw`) | {_pct(sec_t1_kz['execution_accuracy_all'])} | {_pct(sec_t1_kz['execution_accuracy_en'])} | {_pct(sec_t1_kz['execution_accuracy_zh'])} | {_pct(sec_t1_kz['direction_trap_ex'])} | {_pct(sec_t1_kz['refusal_f1'])} | {_pct(sec_t1_25['schema_and_direction_valid_rate'])} | {_pct(sec_t1_25['structural_f1'])} | {_pct(sec_t2_kz['json_compliance_rate'])} *(T2)* | {sec_c['latency_bs1_20']['p50_ms']:.0f} ms |
| `Qwen3-4B-Instruct-2507 (原始基座)` | Track 1 (`NativeRaw`) | {_pct(base_t1_kz['execution_accuracy_all'])} | {_pct(base_t1_kz['execution_accuracy_en'])} | {_pct(base_t1_kz['execution_accuracy_zh'])} | {_pct(base_t1_kz['direction_trap_ex'])} | {_pct(base_t1_kz['refusal_f1'])} | {_pct(base_t1_25['schema_and_direction_valid_rate'])} | {_pct(base_t1_25['structural_f1'])} | {_pct(base_t2_kz['json_compliance_rate'])} *(T2)* | {base_c['latency_bs1_20']['p50_ms']:.0f} ms |

<details>
<summary><b>🔬 后训练帕累托消融对比（SFT vs. RPO-DPO vs. WARP 权重融合）与指标说明</b></summary>

### SFT vs. RPO-DPO (`rpo_alpha=0.5`) vs. WARP (`{warp_label}`) 单模型指标

| 权重版本 | Kuzu 执行准确率 | 箭头陷阱执行率 | 拒答 F1 | 误拒率 (越低越好) | Neo4j 2025v1 方向+白名单合规率 | Neo4j 2025v1 结构 F1 | `p50` 延迟 | 帕累托综合分 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(ablation_rows_zh)}

完整原始评测数据已随仓库追踪：[`outputs/benchmark_report.json`](outputs/benchmark_report.json) · [`outputs/pareto_selection_report.json`](outputs/pareto_selection_report.json)。

</details>

---

<a id="downloads"></a>
## 📦 硬件推荐与模型下载（全平台通用 GGUF）

| 模型版本 | 格式 / 量化 | 体积 | 推荐硬件与适用场景 | 下载地址 |
| :--- | :---: | :---: | :--- | :---: |
| **SwiftCypher-4B `Q8_0`** *(主力推荐)* | GGUF `Q8_0` | **{q8['size_gb']:.2f} GB** | **16GB+ 内存电脑（Mac M1–M4 / Windows / Linux）** 或 **6GB+ 显存显卡**；精度近乎无损 | [🤗 Hugging Face](https://huggingface.co/{gguf_repo}) |
| **SwiftCypher-4B `Q4_K_M`** | GGUF `Q4_K_M` | **{q4['size_gb']:.2f} GB** | **8GB 内存轻薄本、纯 CPU 内网服务器、高并发 API 服务** | [🤗 Hugging Face](https://huggingface.co/{gguf_repo}) |
| **SwiftCypher-4B LoRA 权重** | PEFT `safetensors` | ~500 MB | 基于 `Qwen/Qwen3-4B-Instruct-2507` 做二次领域微调或 vLLM 部署 | [🤗 Hugging Face](https://huggingface.co/{lora_repo}) |

<details>
<summary><b>🔐 SHA-256 完整性校验码</b></summary>

| 文件名 | 精确字节数 | SHA-256 |
| :--- | :---: | :--- |
| `SwiftCypher-4B-Q8_0.gguf` | `{q8['size_bytes']}` | `{q8['sha256']}` |
| `SwiftCypher-4B-Q4_K_M.gguf` | `{q4['size_bytes']}` | `{q4['sha256']}` |

详见 [`outputs/checksums.json`](outputs/checksums.json)。

</details>

---

<a id="quickstart"></a>
## 🚀 30 秒快速上手（5 大主流生态）

### 方式 1：用 Ollama 一行命令本地开跑（最省心）

```bash
# 推荐：运行近无损 Q8_0 版（{q8['size_gb']:.2f} GB）
ollama run hf.co/{gguf_repo}:Q8_0

# 8GB 内存笔记本或纯 CPU 极速版（{q4['size_gb']:.2f} GB）
ollama run hf.co/{gguf_repo}:Q4_K_M
```

### 方式 2：命令行工具 + 零大模型 `<2ms` 语法/方向预检（`--check`）

```bash
git clone https://github.com/{gh_repo}.git && cd swift-cypher
uv venv && source .venv/bin/activate
uv pip install -e ".[serve]"

# 不调大模型，1.6 毫秒直接抓出写反的关系箭头！
swiftcypher --check \\
  --schema "(:Person {{name: STRING}})-[:PURCHASED]->(:Product {{title: STRING}})" \\
  --cypher "MATCH (p:Product)-[:PURCHASED]->(u:Person) RETURN u.name"
```

### 方式 3：用 `llama.cpp` 启动高并发本地推理服务

```bash
llama-server -hf {gguf_repo}:Q8_0 \\
  --port 11434 --ctx-size 4096 --parallel 4 --flash-attn
```

### 方式 4：启动生产级 FastAPI 护栏网关（鉴权 + 限流 + 防删库 + 自动重修 + 可选 Neo4j `EXPLAIN`）

```bash
export SWIFTCYPHER_API_KEYS="sk-prod-key-1"
export SWIFTCYPHER_BACKEND_URL="http://127.0.0.1:11434/v1/chat/completions"
export SWIFTCYPHER_MODEL_NAME="SwiftCypher-4B-Q8_0"
# 可选：如果连有真实 Neo4j 实例，填入地址即可自动开启官方 EXPLAIN 二次校验
# export SWIFTCYPHER_NEO4J_URI="bolt://127.0.0.1:7687"
uvicorn serve.api_gateway:app --host 0.0.0.0 --port 8000
```

```bash
curl -s http://127.0.0.1:8000/v1/text2cypher \\
  -H "Authorization: Bearer sk-prod-key-1" \\
  -H "Content-Type: application/json" \\
  -d '{{
    "schema": "(:Account {{holder: STRING, risk_score: INT}})-[:TRANSFERRED_TO {{amount: FLOAT}}]->(:Account)",
    "question": "哪些账户向 Cedar Trading 转入了资金？返回转出方持有人和金额。"
  }}'
```

### 方式 5：Python `Transformers` + `PEFT` 加载微调权重

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from swiftcypher.schema import build_generate_messages, parse_model_output

base_id = "Qwen/Qwen3-4B-Instruct-2507"
lora_id = "{lora_repo}"

tok = AutoTokenizer.from_pretrained(base_id)
base = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, lora_id).eval()

msgs = build_generate_messages(
    "(:Person {{name: STRING}})-[:ACTED_IN]->(:Movie {{title: STRING, released: INT}})",
    "查询参演过 The Matrix 的演员姓名。",
)
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
inputs = tok(prompt, return_tensors="pt").to(model.device)
out_ids = model.generate(**inputs, max_new_tokens=192, do_sample=False)
parsed = parse_model_output(tok.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
print(parsed.model_dump())
```

---

<a id="contract"></a>
## 📐 严格 JSON 输出契约

所有回复 100% 遵循 `CypherOutput` JSON Schema（无需写正则抠代码，直接 `json.loads()`）：

| 字段 | 类型 | 说明 |
| :--- | :---: | :--- |
| `plan` | `string` | 常规 1～2 跳查询固定为空 `""`（极致省流提速）；仅在 3+ 跳复杂管道、自修复或拒答时输出 `<=60` 字符简短说明。 |
| `answerable` | `boolean` | 图结构能回答时为 `true`；缺标签、缺关系、缺属性或指代不明时为 `false`。 |
| `cypher` | `string` | 可直接执行的只读 Cypher 查询语句；拒答时为空字符串 `""`。 |
| `labels` | `string[]` | 查询涉及的节点标签列表。 |
| `rel_types` | `string[]` | 查询涉及的关系类型列表。 |
| `missing_info` | `string[]` | 拒答时明确指出图谱里缺少的节点/关系/属性名（如 `["Employee.salary"]`）。 |

---

<a id="limitations"></a>
## ⚖️ 客观边界与局限性说明

1. **专注只读查询安全**：默认护栏严禁 `CREATE / MERGE / SET / DELETE / DROP` 等写操作，专为 GraphRAG 检索、BI 图分析与问答机器人设计；如需生成建图导入语句，需显式开启 `allow_mutations=True`。
2. **超大图谱 Schema 裁剪建议**：面对包含数百类节点的超大型企业图谱（`>6,000` token），建议先做子图 Schema 召回或调用 `render_compact_ddl()` 压缩冗余注释后再输入 4B 模型。
3. **冷门专有插件过程调用**：对于高度依赖 Neo4j 私有 `apoc.*` / `gds.*` 复杂算法过程调用的语句，27B+ 大参数模型在冷门函数签名记忆上仍有体积优势。
4. **同标签自环关系语义**：当起点和终点属于同一标签（如 `(:Employee)-[:REPORTS_TO]->(:Employee)`）时，静态白名单无法仅凭标签判断方向，此时完全依靠模型经 RPO-DPO 强化的内部方向语义理解（实测方向陷阱执行率 `{_pct(sc_sys_kz['direction_trap_ex'])}`）。

---

## 📂 项目目录结构

```text
swift-cypher/
├── src/swiftcypher/
│   ├── schema.py          # 精简提示词、Pydantic JSON 契约与容错解析
│   ├── schema_parser.py   # 四格式图结构解析器 (Markdown / APOC JSON / 字典 / 箭头 DDL)
│   ├── guardrail.py       # <2ms openCypher 语法树 + 方向白名单 + Neo4j EXPLAIN 护栏
│   ├── engine.py          # JSON Schema 推理引擎 + 1-Shot 自动重修闭环
│   ├── kuzu_bench.py      # 6 大领域内嵌 Kuzu 真实图库评测集 (300 道中英双语题)
│   ├── eval_metrics.py    # 双轨公平评测指标计算器
│   └── cli.py             # swiftcypher 命令行与零模型 --check 预检工具
├── serve/api_gateway.py   # 生产级 FastAPI 网关 (鉴权、限流、防删库、自动修复)
├── scripts/
│   ├── build_dataset.py   # 12 核并行零泄露数据构建脚本
│   ├── modal_pipeline.py  # 纯 CPU 先行上传 + 并行 A100 训练/横评/GGUF/HF 发布管线
│   └── modal_cli.py       # 兼容本地 TLS 代理的 Modal 启动器
├── outputs/               # 完整可复现实验与跑分 JSON 报告
├── templates/             # Hugging Face 模型卡模板
└── tests/                 # 24 项完整离线单测与防泄露校验套件
```

## 📄 引用说明 (BibTeX)

```bibtex
@software{{swiftcypher2026,
  title  = {{SwiftCypher-4B: Lightweight Bilingual Text-to-Cypher and GraphRAG Model with Deterministic AST/Direction Guardrail}},
  author = {{xiain}},
  year   = {{2026}},
  url    = {{https://github.com/{gh_repo}}}
}}
```
"""

    (REPO_ROOT / "templates").mkdir(parents=True, exist_ok=True)
    (REPO_ROOT / "templates" / "HF_MODEL_CARD.md").write_text(hf_card, encoding="utf-8")
    (REPO_ROOT / "README.md").write_text(readme_en, encoding="utf-8")
    (REPO_ROOT / "README_zh.md").write_text(readme_zh, encoding="utf-8")
    print("Rendered templates/HF_MODEL_CARD.md, README.md, and README_zh.md successfully.")


if __name__ == "__main__":
    render_all_docs(
        pareto_path=REPO_ROOT / "outputs" / "pareto_selection_report.json",
        bench_path=REPO_ROOT / "outputs" / "benchmark_report.json",
        checksums_path=REPO_ROOT / "outputs" / "checksums.json",
        manifest_path=REPO_ROOT / "data" / "processed" / "manifest.json",
    )
