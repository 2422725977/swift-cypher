---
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
      value: 70.83
    - name: Asymmetric Direction-Trap EX
      type: accuracy
      value: 60.0
    - name: Anti-Hallucination Refusal F1
      type: f1
      value: 88.0
    - name: Strict JSON Compliance
      type: accuracy
      value: 99.33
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
      value: 95.4
    - name: Structural Cypher F1
      type: f1
      value: 90.64
---

<div align="center">

# ⚡ SwiftCypher-4B

**Lightweight Bilingual Text-to-Cypher & GraphRAG Engine with `<2ms` AST/Direction Guardrail, 1-Shot Self-Repair & Anti-Hallucination Refusal**

[![GitHub Repo](https://img.shields.io/badge/GitHub-2422725977/swift--cypher-181717?logo=github)](https://github.com/2422725977/swift-cypher)
[![GGUF Weights](https://img.shields.io/badge/%F0%9F%A4%97%20GGUF-SwiftCypher--4B--GGUF-yellow)](https://huggingface.co/xiain/SwiftCypher-4B-GGUF)
[![LoRA Adapter](https://img.shields.io/badge/%F0%9F%A4%97%20LoRA-SwiftCypher--4B--LoRA-blue)](https://huggingface.co/xiain/SwiftCypher-4B-LoRA)
[![Base Model](https://img.shields.io/badge/Base-Qwen3--4B--Instruct--2507-purple)](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)

</div>

## Overview

**SwiftCypher-4B** is a compact, non-`<think>` 4B parameter specialized language model fine-tuned from [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) for **Neo4j, Memgraph, FalkorDB, and Kùzu** property-graph querying and **GraphRAG** pipelines.

Unlike raw Text-to-Cypher checkpoints that silently flip relationship directions (`->` vs `<-`) or hallucinate nonexistent node labels and properties, SwiftCypher-4B combines a **3-in-1 multi-task training recipe** (**70% Bilingual Generation + 20% 1-Shot Error-Guided Self-Repair + 10% Missing-Schema Refusal**) with a **`<2ms` deterministic openCypher AST + `(StartLabel)-[:REL]->(EndLabel)` directional whitelist verifier**.

## Two-Track Fair Benchmark Summary

| System / Model | Track | Kuzu Live EX (EN+ZH) | Direction-Trap EX | Missing-Schema Refusal F1 | Neo4j 2025v1 Schema+Dir Valid | Neo4j 2025v1 Structural F1 | Strict JSON % | p50 Latency (`bs=1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SwiftCypher-4B (+Guardrail+1Shot)** | Track 2 | **70.83%** | **60.00%** | **88.00%** | **95.40%** | **90.64%** | **99.33%** | 1768 ms |
| **SwiftCypher-4B (Standalone)** | Track 2 | 70.83% | 60.00% | 87.10% | 95.40% | 91.59% | 99.33% | 1768 ms |
| `Neo4j-Gemma-3-4B-2025.04 (Official)` | Track 1 (`NativeRaw`) | 70.42% | 50.00% | 0.00% | 94.80% | 92.55% | 0.00% *(Track 2)* | 2249 ms |
| `Qwen2.5-Coder-3B-Instruct` | Track 1 (`NativeRaw`) | 51.67% | 41.67% | 78.79% | 55.60% | 79.60% | 100.00% *(Track 2)* | 913 ms |
| `Qwen3-4B-Instruct-2507 (Base)` | Track 1 (`NativeRaw`) | 51.67% | 38.33% | 88.89% | 65.40% | 81.14% | 100.00% *(Track 2)* | 1695 ms |

## Quantized GGUF Artifacts & Checksums

| File | Quant | Size | Recommended Hardware | SHA-256 |
| :--- | :---: | :---: | :--- | :--- |
| `SwiftCypher-4B-Q8_0.gguf` | `Q8_0` | **3.99 GB** | 16GB+ RAM Mac / PC or 6GB+ VRAM GPU (near-lossless) | `359b8d36b7b8169523cbd27e5062dadc483ceb8f3f9ac9617d4de6b9321c6a94` |
| `SwiftCypher-4B-Q4_K_M.gguf` | `Q4_K_M` | **2.33 GB** | 8GB RAM laptops, CPU servers, high-concurrency edge | `cd330398af126caa8cdf3067f8350e4e0abe1d7620022e9c73fa8fedf770877c` |

## Quickstart (Ollama & Python)

```bash
# Run directly via Ollama from Hugging Face Hub
ollama run hf.co/xiain/SwiftCypher-4B-GGUF:Q8_0
ollama run hf.co/xiain/SwiftCypher-4B-GGUF:Q4_K_M
```

Full production FastAPI gateway, `<2ms` zero-LLM `--check` CLI, and reproducible benchmark code are available in the GitHub repository: **[https://github.com/2422725977/swift-cypher](https://github.com/2422725977/swift-cypher)**.
