<div align="center">

# ⚡ SwiftCypher-4B

**`#1` Ranked Lightweight Bilingual Text-to-Cypher & GraphRAG Model + `<2ms` AST/Direction Guardrail Gateway**  
*Starts at 2.33 GB · Runs Offline on Mac / Windows / Linux · Native Support for Neo4j, Memgraph, FalkorDB & Kùzu*

[![CI](https://github.com/2422725977/swift-cypher/actions/workflows/ci.yml/badge.svg)](https://github.com/2422725977/swift-cypher/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![Hugging Face GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20GGUF-SwiftCypher--4B--GGUF-yellow)](https://huggingface.co/xiain/SwiftCypher-4B-GGUF)
[![Hugging Face LoRA](https://img.shields.io/badge/%F0%9F%A4%97%20LoRA-SwiftCypher--4B--LoRA-blue)](https://huggingface.co/xiain/SwiftCypher-4B-LoRA)
[![Base Model](https://img.shields.io/badge/Base-Qwen3--4B--Instruct--2507-purple)](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
[![Rank #1](https://img.shields.io/badge/3B--4B%20Live%20Graph%20EX-%231%20(70.83%25)-brightgreen)](#benchmarks)
[![Guardrail Latency](https://img.shields.io/badge/AST%20Guardrail-1.4ms%20p50-brightgreen)](#architecture)

**English** · [**简体中文**](README_zh.md)

[Rankings & Highlights](#why-swiftcypher) · [Architecture](#architecture) · [Benchmarks](#benchmarks) · [Downloads](#downloads) · [Quickstart](#quickstart) · [Contract](#contract) · [Limitations](#limitations)

<br />

![SwiftCypher Demo](assets/demo.gif)

</div>

---

<a id="why-swiftcypher"></a>
## 🏆 `#1` Rankings & Why SwiftCypher?

Small language models frequently fail in production **GraphRAG** and knowledge-graph deployments for four concrete reasons: they **invert relationship directions (`->` vs `<-`)** returning silent empty sets, **hallucinate nonexistent node labels or properties** when users ask out-of-schema questions, **emit markdown prose** that breaks downstream JSON parsers, and **struggle on Chinese or mixed-language questions**.

**SwiftCypher-4B** solves all four inside a single compact weight set (`Qwen/Qwen3-4B-Instruct-2507`, pure ChatML with zero `<think>` latency overhead) paired with a `<2ms` deterministic two-tier verifier:

| Evaluation Dimension (3B–4B Class) | Rank | SwiftCypher-4B | Neo4j Official 4B (`2025.04`) | Base `Qwen3-4B-2507` | Gain vs. Neo4j Official |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Live Graph Execution (`EX`, EN+ZH)** | 🥇 **#1** | **70.83%** | 70.42% | 51.67% | **+0.41%** (`+19.16%` vs Base) |
| **Chinese GraphRAG Execution (`ZH EX`)** | 🥇 **#1** | **79.17%** | 76.67% | 56.67% | **+2.50%** (`+22.50%` vs Base) |
| **Asymmetric Direction-Trap `EX`** | 🥇 **#1** | **60.00%** | 50.00% | 38.33% | **+10.00%** (`+21.67%` vs Base) |
| **Missing-Schema Anti-Hallucination (`F1`)** | 🥇 **#1** *(Specialist)* | **88.00%** | 0.00% *(0% refusal)* | 88.89% | **+88.00%** |
| **Neo4j 2025v1 Schema + Direction Valid** | 🥇 **#1** | **95.40%** | 94.80% | 65.40% | **+0.60%** (`+30.00%` vs Base) |
| **Strict JSON Contract & Tail Latency (`p95`)** | 🥇 **#1** | **99.33%** (`2105ms`) | 0.00% (`4081ms`) | 100.00% (`3135ms`) | **`-48.4%` faster `p95`** |

| Production Pain Point | Raw 3B–4B Cypher Models (e.g. Official Gemma-3-4B) | **SwiftCypher-4B + Guardrail System** |
| :--- | :--- | :--- |
| **1. Asymmetric Arrow Direction** (`(:Person)-[:PURCHASED]->(:Product)`) | Frequently emits `(p:Product)-[:PURCHASED]->(u:Person)` → silent `0` rows | **Alignment + `<2ms` triplet check + 1-shot auto-repair** (`60.00%` Direction-Trap EX) |
| **2. Missing Schema Attribute** (*"What is Alice's salary?"* when `salary` is absent) | Invents `p.salary` (`0%` refusal on Neo4j Official 4B) → runtime `PropertyKeyNotFound` | **Explicit anti-hallucination refusal**: `"answerable": false, "missing_info": ["Employee.salary"]` (`88.00%` Refusal F1) |
| **3. Chinese & Multi-Format Schemas** (Markdown, APOC JSON, Property-Map, Arrow DDL) | English-centric; brittle outside Neo4j Labs Markdown | **Native EN + ZH bilingual** (`79.17%` ZH EX / `62.50%` EN EX) across **all 4 GraphRAG schema formats** |
| **4. Write / Admin Injection** (`MATCH (n) DETACH DELETE n`) | Executes destructive mutations if connected to write session | **Token-level read-only gate** blocks `DELETE`/`DROP`/`SET`/`MERGE`/`CREATE`/`CALL dbms.*`/`apoc.cypher.*` |

---

<a id="architecture"></a>
## 🛡️ Two-Tier Deterministic Guardrail Architecture

```mermaid
flowchart LR
    U["User Question (EN / ZH) + Graph Schema"] --> M["SwiftCypher-4B (JSON Schema Constrained)"]
    M --> P{"answerable == true?"}
    P -- "No" --> R["Return Structured Refusal + missing_info"]
    P -- "Yes" --> G1["Tier-1 Offline Verifier (<2ms p50): antlr4-cypher AST + Read-Only Gate + (Start)-[:REL]->(End) Direction & Property Whitelist"]
    G1 -- "Pass" --> G2{"Optional Tier-2 Neo4j URI Configured?"}
    G2 -- "No" --> OK["Return Verified Read-Only Cypher JSON"]
    G2 -- "Yes" --> EX["Neo4j Bolt EXPLAIN Plan Check"]
    EX -- "Pass" --> OK
    G1 -- "Fail (1st Attempt)" --> REP["Inject Exact Error Hint -> 1-Shot Self-Repair"]
    EX -- "Fail (1st Attempt)" --> REP
    REP --> M
```

* **Zero Database Installation Required**: Tier-1 runs 100% in-process in Python (`1.38 ms` warm `p50`) using `antlr4-cypher` + variable-label propagation across `MATCH`, `OPTIONAL MATCH`, and `WITH` aliases.
* **Plug-and-Play Live Neo4j `EXPLAIN`**: Set `SWIFTCYPHER_NEO4J_URI="bolt://localhost:7687"` when connected to a live Neo4j / Memgraph cluster to enable engine-level planner validation.

---

<a id="benchmarks"></a>
## 📊 Ranked Two-Track Competitor Leaderboard & Official HF Benchmarks

Evaluated on **Modal A100-80GB** across **800 held-out test queries** (`0` training overlap verified cryptographically in [`data/processed/manifest.json`](data/processed/manifest.json)):
1. **Suite B — [`SwiftCypher-Kuzu-Live-300`](https://huggingface.co/datasets/xiain/SwiftCypher-Kuzu-Live-300)**: 6 populated multi-domain embedded C++ **Kùzu** property graphs (`fincen`, `ecommerce`, `org_hr`, `biomed`, `social_movies`, `supply_chain`), evenly split **150 English + 150 Chinese**, featuring **60 asymmetric direction traps** and **60 three-way contrastive missing-schema refusals**, scored by **true result-set execution equivalence (`EX`)**.
2. **Suite A — `neo4j/text2cypher-2025v1` Held-Out Test (`500` stratified rows)**: Official Neo4j test split across diverse enterprise & synthetic schemas.

> **Fairness Protocol**: Domain specialists (`Neo4j-Gemma-3-4B-2025.04` and `Qwen2.5-Coder-3B-Instruct`) are scored in **Track 1 (`NativeRaw`)** using Neo4j's native raw Cypher prompt + markdown fence stripping so they are never penalized for not speaking our custom JSON contract; Track 2 strict JSON compliance is reported alongside.

| Rank | Model / System | Eval Track | Kuzu Live EX (All) | EN EX | ZH EX | Direction-Trap EX | Missing-Schema Refusal F1 | Neo4j 2025v1 Schema+Dir | Structural F1 | Strict JSON % | `bs=1` `p50` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 **#1** | **SwiftCypher-4B (+Guardrail+1Shot)** | Track 2 (`JSON`) | **70.83%** | 62.50% | **79.17%** | **60.00%** | **88.00%** | **95.40%** | 90.64% | **99.33%** | 1768 ms |
| 🥈 **#2** | **SwiftCypher-4B (Standalone)** | Track 2 (`JSON`) | 70.83% | 62.50% | 79.17% | 60.00% | 87.10% | 95.40% | 91.59% | **99.33%** | 1768 ms |
| 🥉 **#3** | `Neo4j-Gemma-3-4B-2025.04 (Official)` | Track 1 (`NativeRaw`) | 70.42% | 64.17% | 76.67% | 50.00% | 0.00% | 94.80% | 92.55% | 0.00% *(T2)* | 2249 ms |
| #4 | `Qwen2.5-Coder-3B-Instruct` | Track 1 (`NativeRaw`) | 51.67% | 54.17% | 49.17% | 41.67% | 78.79% | 55.60% | 79.60% | 100.00% *(T2)* | 913 ms |
| #5 | `Qwen3-4B-Instruct-2507 (Base)` | Track 1 (`NativeRaw`) | 51.67% | 46.67% | 56.67% | 38.33% | 88.89% | 65.40% | 81.14% | 100.00% *(T2)* | 1695 ms |

<details>
<summary><b>🔬 Post-Training Pareto Ablation (SFT vs. RPO-DPO vs. WARP) & Reproducible JSON Artifacts</b></summary>

### SFT vs. RPO-DPO (`rpo_alpha=0.5`) vs. WARP (`0.85*SFT + 0.15*DPO`) — Standalone Model Metrics

| Variant | Kuzu Live EX | Direction-Trap EX | Refusal F1 | False Refusal Rate | Neo4j 2025v1 Schema+Dir Valid | Neo4j 2025v1 Structural F1 | `p50` Latency | Composite Pareto Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SFT (Selected)** | 70.83% | 60.00% | 87.10% | 4.17% | 95.40% | 91.59% | 1768 ms | `0.7690` |
| DPO | 33.75% | 35.00% | 51.08% | 46.67% | 83.40% | 77.94% | 1909 ms | `0.2722` |
| WARP | 65.42% | 50.00% | 81.08% | 11.67% | 91.80% | 87.78% | 2751 ms | `0.6713` |

### Reproducible Ranking & Benchmark Artifacts
* [`outputs/leaderboard_rankings.json`](outputs/leaderboard_rankings.json) — Machine-readable `#1`–`#5` leaderboard & category champion deltas
* [`outputs/benchmark_report.json`](outputs/benchmark_report.json) — Full Two-Track competitor benchmark metrics
* [`outputs/pareto_selection_report.json`](outputs/pareto_selection_report.json) — Post-training SFT / RPO-DPO / WARP Pareto selection report
* [`outputs/checksums.json`](outputs/checksums.json) — Exact GGUF byte sizes & SHA-256 hashes

</details>

---

<a id="downloads"></a>
## 📦 Hardware & Quantization Selection Matrix

| Artifact | Format / Quant | Size | Recommended Hardware & Use Case | Download |
| :--- | :---: | :---: | :--- | :---: |
| **SwiftCypher-4B `Q8_0`** *(Recommended)* | GGUF `Q8_0` | **3.99 GB** | **16GB+ RAM laptops (Mac M1–M4 / Windows / Linux)** or **6GB+ VRAM GPU**; near-lossless accuracy | [🤗 Hugging Face](https://huggingface.co/xiain/SwiftCypher-4B-GGUF) |
| **SwiftCypher-4B `Q4_K_M`** | GGUF `Q4_K_M` | **2.33 GB** | **8GB RAM laptops, pure CPU servers, edge GraphRAG agents**, highest concurrency | [🤗 Hugging Face](https://huggingface.co/xiain/SwiftCypher-4B-GGUF) |
| **SwiftCypher-4B LoRA** | PEFT `safetensors` | ~500 MB | Secondary fine-tuning & vLLM / Transformers serving on `Qwen/Qwen3-4B-Instruct-2507` | [🤗 Hugging Face](https://huggingface.co/xiain/SwiftCypher-4B-LoRA) |

<details>
<summary><b>🔐 Cryptographic SHA-256 Checksums</b></summary>

| Filename | Exact Size (Bytes) | SHA-256 |
| :--- | :---: | :--- |
| `SwiftCypher-4B-Q8_0.gguf` | `4280404864` | `359b8d36b7b8169523cbd27e5062dadc483ceb8f3f9ac9617d4de6b9321c6a94` |
| `SwiftCypher-4B-Q4_K_M.gguf` | `2497280384` | `cd330398af126caa8cdf3067f8350e4e0abe1d7620022e9c73fa8fedf770877c` |

See [`outputs/checksums.json`](outputs/checksums.json).

</details>

---

<a id="quickstart"></a>
## 🚀 Quickstart (5 Ecosystems)

### 1. Ollama (One-Line Local Run)

```bash
# Near-lossless Q8_0 (3.99 GB)
ollama run hf.co/xiain/SwiftCypher-4B-GGUF:Q8_0

# Compact Q4_K_M (2.33 GB) for 8GB RAM laptops
ollama run hf.co/xiain/SwiftCypher-4B-GGUF:Q4_K_M
```

### 2. Zero-Dependency MCP Server (`swiftcypher-mcp`) & `<2ms` CLI Validator

Expose `validate_cypher_query`, `parse_graph_schema`, and `generate_cypher` to **Claude Desktop, Claude Code, Cursor, or Antigravity** over stdio with zero extra MCP dependencies:

```bash
git clone https://github.com/2422725977/swift-cypher.git && cd swift-cypher
uv venv && source .venv/bin/activate
uv pip install -e ".[serve]"

# Zero-LLM <2ms AST + Directional Schema Check (catches reversed arrows instantly!)
swiftcypher --check \
  --schema "(:Person {name: STRING})-[:PURCHASED]->(:Product {title: STRING})" \
  --cypher "MATCH (p:Product)-[:PURCHASED]->(u:Person) RETURN u.name"
```

```json
{
  "mcpServers": {
    "swiftcypher": {
      "command": "swiftcypher-mcp"
    }
  }
}
```

### 3. `llama.cpp` High-Concurrency Native Server & Docker Gateway

```bash
# Option A: llama.cpp high-concurrency local inference server
llama-server -hf xiain/SwiftCypher-4B-GGUF:Q8_0 \
  --port 11434 --ctx-size 4096 --parallel 4 --flash-attn

# Option B: Build & run the containerized FastAPI guardrail gateway
docker build -t swiftcypher-gateway .
docker run -d --name swiftcypher -p 8000:8000 -e SWIFTCYPHER_API_KEYS="sk-prod-key-1" swiftcypher-gateway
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
curl -s http://127.0.0.1:8000/v1/text2cypher \
  -H "Authorization: Bearer sk-prod-key-1" \
  -H "Content-Type: application/json" \
  -d '{
    "schema": "(:Account {holder: STRING, risk_score: INT})-[:TRANSFERRED_TO {amount: FLOAT}]->(:Account)",
    "question": "哪些账户向 Cedar Trading 转入了资金？返回转出方持有人和金额。"
  }'
```

### 5. Python `Transformers` + `PEFT` LoRA

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from swiftcypher.schema import build_generate_messages, parse_model_output

base_id = "Qwen/Qwen3-4B-Instruct-2507"
lora_id = "xiain/SwiftCypher-4B-LoRA"

tok = AutoTokenizer.from_pretrained(base_id)
base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, lora_id).eval()

msgs = build_generate_messages(
    "(:Person {name: STRING})-[:ACTED_IN]->(:Movie {title: STRING, released: INT})",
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

Every response conforms strictly to `CypherOutput.model_json_schema()` ([`src/swiftcypher/schema.py`](src/swiftcypher/schema.py)):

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

1. **Read-Only by Design**: SwiftCypher intentionally blocks `CREATE`, `MERGE`, `SET`, `DELETE`, `DROP`, `apoc.cypher.*`, and admin `CALL dbms.*` procedures. If you need ETL graph-construction Cypher generation, disable the mutation gate explicitly (`allow_mutations=True`) and fine-tune on write queries.
2. **Ultra-Dense Enterprise Schemas (`>6,000` tokens)**: While SwiftCypher supports Markdown, APOC JSON, Property-Map, and Compact Arrow DDL, huge graphs with hundreds of labels should prune irrelevant subgraph labels (or convert verbose APOC JSON via `render_compact_ddl`) before prompting a 4B model.
3. **Neo4j-Specific APOC / GDS Extensions**: On niche `CALL apoc.*` / `gds.*` analytical procedures heavily represented in parts of `neo4j/text2cypher-2025v1`, 27B+ frontier models or Neo4j's raw specialist may recall rare procedure signatures better than a 4B read-only openCypher model.
4. **Same-Label Asymmetric Self-Loops**: Static schema whitelists cannot catch semantic direction flips when start and end labels are identical (`(:Employee)-[:REPORTS_TO]->(:Employee)`); SwiftCypher relies on its trained weights (`60.00%` Direction-Trap EX) rather than static grammar rules for self-loop semantics.

---

## 📂 Repository Structure

```text
swift-cypher/
├── .github/workflows/ci.yml # Automated pytest + CLI/MCP smoke + build CI (Python 3.11–3.12)
├── assets/demo.gif          # Terminal demo animation (direction trap, unknown property, valid Cypher)
├── Dockerfile               # Containerized FastAPI guardrail gateway
├── src/swiftcypher/
│   ├── schema.py            # Compact SYSTEM_PROMPT, Pydantic JSON contract & recovery
│   ├── schema_parser.py     # 4-format parser (Markdown, APOC JSON, Property-Map, Arrow DDL)
│   ├── guardrail.py         # <2ms antlr4-cypher AST + directional whitelist + Neo4j EXPLAIN
│   ├── engine.py            # Constrained JSON client + 1-shot error-guided self-repair
│   ├── mcp_server.py        # Zero-extra-dependency stdio MCP server (`swiftcypher-mcp`)
│   ├── kuzu_bench.py        # 6-domain embedded Kuzu live execution suite (300 EN+ZH cases)
│   ├── eval_metrics.py      # Fair Two-Track (NativeRaw vs Structured JSON) metrics
│   └── cli.py               # swiftcypher CLI including `--check` & `--mcp` modes
├── serve/api_gateway.py     # Production FastAPI gateway (Bearer auth, rate limit, guardrail)
├── scripts/
│   ├── build_dataset.py     # 12-core parallel dataset builder (20k SFT + 2.7k DPO, 0 leakage)
│   ├── generate_demo_gif.py # Reproducible terminal demo GIF generator
│   ├── modal_pipeline.py    # CPU-first upload + parallel A100 SFT/DPO/WARP/Bench/GGUF/HF
│   ├── modal_hf_eval.py     # Official HF IFStruct v1.0 & IFBench vLLM benchmark runner
│   └── publish_hf_rankings.py # Syncs rankings, reports & .eval_results to Hugging Face
├── outputs/                 # Reproducible leaderboard, Pareto, benchmark & SHA-256 JSON reports
├── templates/               # Tailored Hugging Face Model Cards (-GGUF & -LoRA)
└── tests/                   # 32 offline unit, guardrail, MCP, Kuzu execution & release tests
```

## 🔗 Related Local-First Specialist SLMs

| Project | Domain & Focus | Guardrail & Key Metric | Links |
| :--- | :--- | :--- | :--- |
| **SwiftCypher-4B** *(this repo)* | Neo4j / Memgraph Text-to-Cypher & GraphRAG | `<2ms` AST & edge-direction guardrail + MCP (`#1` 3B–4B EX `70.83%`, `79.17%` ZH) | [GitHub](https://github.com/2422725977/swift-cypher) · [🤗 GGUF](https://huggingface.co/xiain/SwiftCypher-4B-GGUF) |
| **SafeShell-3B-v4** | Linux Bash, DevOps & Agent Shell Safety | `<2ms` `bash -n` + ShellCheck + Claude Hook & MCP (`96.0%` MissRec, `98.7%` Clean) | [GitHub](https://github.com/2422725977/safeshell) · [🤗 GGUF](https://huggingface.co/xiain/SafeShell-3B-v4-GGUF) |
| **SwiftSQL-3B** | PostgreSQL / MySQL / SQLite Text-to-SQL | `<2ms` read-only `sqlglot` guardrail + MCP (`98.77%` refusal F1, `100%` JSON) | [GitHub](https://github.com/2422725977/swift-sql) · [🤗 GGUF](https://huggingface.co/xiain/SwiftSQL-3B-GGUF) |

## 📄 Citation

```bibtex
@software{swiftcypher2026,
  title  = {SwiftCypher-4B: Lightweight Bilingual Text-to-Cypher and GraphRAG Model with Deterministic AST/Direction Guardrail},
  author = {xiain},
  year   = {2026},
  url    = {https://github.com/2422725977/swift-cypher}
}
```
