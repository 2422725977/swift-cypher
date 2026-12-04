# SwiftCypher-4B Technical Design Document

**Date**: 2026-12-04  
**Status**: Ready for Review (Builder-Check Passed)  
**Project Directory**: `/Users/xi/.gemini/antigravity/scratch/swift-cypher`  
**GitHub Repository**: `2422725977/swift-cypher`  
**Hugging Face Artifacts**: `xiain/SwiftCypher-4B-GGUF` (`Q8_0`, `Q4_K_M`), `xiain/SwiftCypher-4B-LoRA`  
**Upstream Base Model**: `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0, pure ChatML, zero `<think>` overhead)

---

## 1. Intent and Why

GraphRAG and property-graph databases (Neo4j, Memgraph, FalkorDB, Kùzu) are widely adopted in enterprise retrieval and agent pipelines, yet lightweight local Text-to-Cypher models suffer from four persistent production failures:
1. **Reversed relationship directions**: Emitting `(a:Person)<-[:PURCHASED]-(b:Product)` when the schema defines `(:Person)-[:PURCHASED]->(:Product)`, silently returning empty result sets without raising a syntax error.
2. **Schema & property hallucination**: Inventing nonexistent node labels, relationship types, or property keys when the user asks for unstored attributes (0% refusal in raw fine-tunes such as `neo4j/text-to-cypher-Gemma-3-4B-Instruct-2025.04.0`).
3. **No self-correction or structured contract**: Raw text outputs break downstream parsers, and syntax/schema mistakes fail permanently instead of repairing in 1 shot.
4. **English-only bias**: Public Cypher corpora (`neo4j/text2cypher-2025v1`) are overwhelmingly English, leaving Chinese and bilingual GraphRAG teams poorly served.

**SwiftCypher-4B** brings the proven **SwiftSQL / SafeShell** targeted-SLM architecture to GraphRAG: a compact **4B** single-model multi-task bundle (**70% Generation + 20% 1-Shot Self-Repair + 10% Anti-Hallucination Refusal**) paired with a **`<5ms` deterministic Cypher AST + Directional Schema Triplet Guardrail** (plus optional live Neo4j Bolt `EXPLAIN`), trained end-to-end on Modal Serverless with strict **CPU-first parallel data preparation** before any GPU invocation.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **3-in-1 Multi-Task Model (`Qwen/Qwen3-4B-Instruct-2507`)**:
   - **~70% Bilingual Cypher Generation**: English + Chinese natural-language questions across all three mainstream GraphRAG schema notations:
     - Neo4j Labs / LangChain Markdown (`Node properties: ... The relationships: (:A)-[:REL]->(:B)`)
     - Property-map / JSON-like notation (`Node {prop: TYPE}` + `{'start': A, 'type': REL, 'end': B}`)
     - Compact arrow DDL (`(:Person {name: STRING})-[:WORKS_AT {since: INT}]->(:Company {name: STRING})`)
   - **~20% 1-Shot Deterministic Self-Repair**: Given `(failed_cypher + deterministic_validator_error)`, repair reversed arrows (`->` vs `<-`), hallucinated labels/relationships/properties, unbound Cypher variables, invalid `WITH` projections, or syntax errors in a single retry.
   - **~10% Three-Way Contrastive Missing-Schema Refusal**: Return `"answerable": false` with explicit `missing_info` when required labels, relationship types, or properties are absent from the graph schema, balanced against concrete answerable and multi-hop/undirected valid queries to prevent false refusals.
2. **Low-Latency Structured JSON Contract**:
   - Compact `SYSTEM_PROMPT` (`<= 220` tokens) + Pydantic `CypherOutput.model_json_schema()` enforced natively in Ollama (`"format": SCHEMA`), `llama-server` (`response_format`), and FastAPI.
   - Adaptive concise `"plan"` (`""` on standard 1–2 hop queries; `<= 60`-char telegraphic tag only on complex multi-stage `WITH`/aggregation pipelines, self-repair, or refusals).
3. **Two-Tier Deterministic Verifier (`src/swiftcypher/guardrail.py`)**:
   - **Tier 1 (Default, Offline, `<5ms`, Zero DB Install)**: `antlr4-cypher` openCypher lexer/parser AST check + custom **Graph Schema & Direction Whitelist Verifier** checking:
     - Valid node labels, relationship types, and per-label/per-relationship property keys against the parsed input schema;
     - **Exact relationship endpoint direction** against schema triplets `(StartLabel)-[:REL_TYPE]->(EndLabel)` (allowing undirected `-[:REL]-` only when valid or flagging reversed directed patterns `(EndLabel)-[:REL_TYPE]->(StartLabel)` with an actionable fix hint);
     - **Read-only safety gate** blocking destructive/mutating clauses (`DELETE`, `DETACH DELETE`, `DROP`, `REMOVE`, `SET`, `CREATE`, `MERGE`, `LOAD CSV`, `CALL dbms.*`, `CALL apoc.periodic.*`);
     - **Placeholder & DoS gate** catching invented placeholders (`'your_id'`, `<id>`, `TODO`) and unbounded variable-length traversals (`[*]` without upper hop bound when safety cap is enabled).
   - **Tier 2 (Optional Plug-in)**: Live `EXPLAIN <cypher>` check via official `neo4j` Python Bolt driver when `SWIFTCYPHER_NEO4J_URI` is configured.
4. **CPU-First Parallel Modal Pipeline & Zero-Residual Hygiene**:
   - Pre-process, parse, translate/synthesize bilingual splits, generate hard-negative DPO pairs, and pre-validate 100% of examples using **multi-process Python CPU parallelism (`ProcessPoolExecutor`)**, then upload prepared `.jsonl` splits to persistent `modal.Volume` (`swiftcypher-vol`) via a **CPU-only Modal stage (`0` GPU cost)** before starting any GPU job.
   - Run **A100-80GB** GPU stages strictly for `bf16` LoRA SFT (with Unsloth sequence packing / padding-free varlen + multi-tier OOM step-down `bs=64 -> 32 -> 16`), **RPO-DPO (`rpo_alpha=0.5`)**, **`WARP` (`0.55*SFT + 0.45*DPO`)** Pareto selection, Two-Track competitor benchmarking, and `Q8_0` / `Q4_K_M` GGUF export (`scaledown_window=15`).
   - Run Hugging Face Hub upload + LFS SHA-256 verification via a **CPU-only Modal stage (`0` GPU cost)** and verify `Tasks: 0` via `scripts/modal_cli.py app list`.
5. **Rigorous Two-Track Fair Evaluation (Including Real Graph Execution `EX`)**:
   - **Suite A — Official Held-Out `neo4j/text2cypher-2025v1` Test Split** (stratified 500-example eval across all data sources & demo DB aliases, `0` train overlap): Syntax Pass %, Schema & Direction Whitelist Pass %, Structural Clause/Pattern F1, Normalized Exact Match.
   - **Suite B — Live Embedded Graph Execution + Bilingual & Contrastive Suite (300 examples)** powered by **embedded `kuzu` (`0.11.x`)**:
     - Multi-domain seeded property graphs (FinCEN financial transfers, E-commerce orders/users, Tech/HR org & skills graph, Biomedical drug-disease-gene GraphRAG, Movie/Social network, Supply-Chain logistics) with real populated nodes & edges, bilingual EN + ZH questions, **Direction-Trap queries** (asymmetric relationships like `(:Account)-[:TRANSFERRED_TO]->(:Account)` and `(:Employee)-[:REPORTS_TO]->(:Employee)`), and **Three-Way Contrastive Refusals** (`Refusal F1` + `False Refusal Rate`).
     - Reports true **Execution Accuracy (`EX`)** by executing gold vs predicted Cypher against populated `kuzu` databases and comparing canonicalized result sets!
   - **Competitors Benchmarked Fairly Across Two Tracks**:
     - `Qwen/Qwen3-4B-Instruct-2507` (unfinetuned base)
     - `neo4j/text-to-cypher-Gemma-3-4B-Instruct-2025.04.0` (official Neo4j 4B specialist)
     - `ragraph-ai/stable-cypher-instruct-3b` (community 3B Cypher specialist)
     - Track 1 (`NativeRaw` / `+fence`) scores specialists in their native raw Cypher output; Track 2 (`Structured JSON` & `System + Guardrail + 1Shot`) scores strict contract compliance, refusal F1, and 1-shot self-repair lift.

### Non-Goals
- Generating mutating ETL Cypher (`CREATE`/`MERGE`/`SET`/`DELETE`) — SwiftCypher is a read-only GraphRAG & analytics query engine by design.
- Requiring users to install Java/Docker/Neo4j locally to use the model, CLI, tests, or FastAPI guardrail gateway.

### Anti-Goals
- Over-refusing valid queries (`False Refusal Rate` must remain `<= 3%` on answerable test queries).
- Penalizing `neo4j/text-to-cypher-Gemma-3-4B-Instruct-2025.04.0` as `0%` in Track 1 for returning raw Cypher instead of JSON.
- Spending GPU compute on dataset curation, CPU filtering, or Hugging Face uploads, or leaving active Modal containers after completion.

---

## 3. Constraints

- **Compute Discipline**: Optimize local code with `ProcessPoolExecutor` parallelism first; pass full offline `pytest` suite locally; upload validated datasets via CPU-only Modal container to `modal.Volume` first; invoke A100-80GB GPU only when training/benchmarking begins.
- **macOS TLS Proxy Compatibility**: Wrap all Modal CLI commands via `scripts/modal_cli.py` injecting `SSL_CERT_FILE` / `REQUESTS_CA_BUNDLE` into `certifi.where()`.
- **Zero Holdout Leakage**: Normalize `(schema, question)` and `instance_id` across every split; enforce `0` exact or normalized overlap between train/DPO splits and all benchmark splits via automated unit test + build assertion.
- **License & Model Tree Discoverability**: Base model `Qwen/Qwen3-4B-Instruct-2507` is Apache-2.0; HF Model Cards must declare `base_model: [Qwen/Qwen3-4B-Instruct-2507]`, `model-index`, and `library_name: peft` (on `-LoRA`).

---

## 4. Approaches Considered and Decisions Made

### A. Base Model Selection (User Decided: Option 2)
1. `Qwen/Qwen2.5-Coder-3B-Instruct`: Smallest GGUF (1.8 GB `Q4_K_M`), proven code base, slightly weaker bilingual & multi-hop ceiling.
2. **`Qwen/Qwen3-4B-Instruct-2507` (Chosen)**: Dedicated non-`<think>` 4B instruct checkpoint (`Qwen3ForCausalLM`, clean ChatML without `<think>` tags), 17.2M+ monthly HF downloads for strong Model Tree discoverability, stronger Chinese/English semantic understanding, and direct 4B-vs-4B parity against Neo4j's official `Gemma-3-4B`.
3. `Qwen/Qwen2.5-Coder-7B-Instruct`: Higher parameter ceiling, ~2.2x slower and >4.7 GB `Q4_K_M`, weaker laptop portability.
*(Ruled out `Qwen3.5-4B` due to `Qwen3_5ForConditionalGeneration` multimodal architecture overhead.)*

### B. Post-Training Alignment Strategy (User Decided: Route 1)
1. **`Padding-Free bf16 SFT` + Hard-Negative `RPO-DPO (rpo_alpha=0.5)` + `WARP` Interpolation (Chosen)**: Cypher's signature errors—reversed arrows `->`/`<-`, hallucinated labels/properties, and missing-schema hallucinations—can be deterministically synthesized from gold schemas/ASTs into exact token-contrastive preference pairs `(chosen, rejected)`. Fast (~10–15 min on A100-80GB), noise-free, and protected against alignment tax via `SFT` vs `DPO` vs `WARP (0.55*SFT + 0.45*DPO)` full-suite Pareto selection.
2. `SFT + Online Neo4j Sandbox GRPO`: Rejected because `neo4j/text2cypher-2025v1`'s 35k training rows provide schema strings without populated database instances, making online execution rewards mostly empty-set degenerate during RL rollouts.

### C. Deterministic Verifier Architecture (User Approved: Two-Tier)
1. **Tier-1 Pure-Python `antlr4-cypher` AST + Schema/Direction Triplet Verifier + Optional Tier-2 Neo4j Bolt `EXPLAIN` (Chosen)** + **Embedded `kuzu` for Live Execution Benchmarking**: Zero JVM dependency for offline `<5ms` production guardrailing while still delivering genuine execution-verified (`EX`) benchmarks via embedded C++ `kuzu`.

---

## 5. Detailed System & Data Specification

### 5.1 Structured JSON Contract (`src/swiftcypher/schema.py`)

Compact `SYSTEM_PROMPT` (`~165` tokens):
```text
You are SwiftCypher, a read-only Text-to-Cypher engine for Neo4j, Memgraph, FalkorDB, and Kuzu.
Given a Graph Schema and Question (or a Validator Error to repair), return ONLY valid JSON matching:
{"plan": str, "answerable": bool, "cypher": str, "labels": [str], "rel_types": [str], "missing_info": [str]}
Rules:
1. Use ONLY node labels, relationship types, properties, and exact arrow directions (-> / <-) defined in the Schema.
2. Read-only queries only (MATCH/OPTIONAL MATCH/WITH/WHERE/RETURN/ORDER BY/LIMIT/UNWIND). Never emit CREATE/MERGE/SET/DELETE/DROP.
3. Keep "plan" empty ("") for routine queries; use <=60 chars only for 3+ hop pipelines, repairs, or refusals.
4. If required labels, relationships, or properties are missing from the Schema, set "answerable": false, "cypher": "", and list missing items in "missing_info".
```

Example outputs:
- **Routine Answerable**:
  ```json
  {"plan": "", "answerable": true, "cypher": "MATCH (p:Person)-[:ACTED_IN]->(m:Movie {title: 'The Matrix'}) RETURN p.name", "labels": ["Person", "Movie"], "rel_types": ["ACTED_IN"], "missing_info": []}
  ```
- **Missing-Schema Refusal**:
  ```json
  {"plan": "missing salary property on Employee", "answerable": false, "cypher": "", "labels": [], "rel_types": [], "missing_info": ["Employee.salary"]}
  ```

### 5.2 Dataset Curation & Parallel CPU Pipeline (`scripts/build_dataset.py`)

Target curated training volume: **~20,000 SFT examples + ~3,200 RPO-DPO preference pairs** (sized for peak quality-per-step on `Qwen3-4B-Instruct-2507` after AST + Schema-Direction pre-filtering of `neo4j/text2cypher-2025v1`):
1. **Strict Holdout Isolation First**:
   - Load `neo4j/text2cypher-2025v1` (`train`: 35,946, `test`: 4,438).
   - Build normalized fingerprint set over **all** `4,438` official test rows + **all** `300` Suite-B live `kuzu` / bilingual / contrastive benchmark rows. Discard any training candidate colliding on `instance_id`, normalized `question`, or normalized `(schema, cypher)`.
2. **Parallel Deterministic Gold Filtering (`ProcessPoolExecutor` across all CPU cores)**:
   - Parse every candidate `schema` into structured `GraphSchema(nodes={label: props}, rels={(start, rel_type, end): props})`.
   - Validate gold `cypher` through our `antlr4-cypher` AST + Schema/Direction Verifier + read-only gate. Drop noisy/broken synthetic rows in `text2cypher-2025v1` (e.g., rows where GPT-4/Claude synthetic gold violated its own schema or emitted write queries!).
3. **70% / 20% / 10% Multi-Task SFT Mix (`~20,000` rows)**:
   - **70% (`~14,000` rows) Generation**:
     - `~10,500` stratified verified rows from `neo4j/text2cypher-2025v1` across Neo4j Markdown, property-map, and compact arrow DDL formats (re-formatting a subset of verbose Markdown schemas into compact DDL/property-map so the model masters all 3 formats seamlessly).
     - `~3,500` high-quality **Chinese & Bilingual GraphRAG queries** (programmatic template + domain-lexicon localized questions over real schemas + multi-domain GraphRAG schemas covering FinCEN, E-commerce, Healthcare, Org/HR, Supply Chain, Academic Citation, and Social graphs, 100% verified by Tier-1 AST/Schema check and `kuzu` execution where applicable).
   - **20% (`~4,000` rows) 1-Shot Deterministic Self-Repair**:
     - Take verified `(schema, question, gold_cypher)` tuples, apply realistic AST perturbations that mirror actual SLM mistakes:
       1. **Reversed relationship arrow** (`(a:User)-[:BOUGHT]->(p:Item)` -> `(a:User)<-[:BOUGHT]-(p:Item)`) — 40% of repairs;
       2. **Hallucinated synonym label / rel_type / property** (`p.price` -> `p.cost`, `:PURCHASED` -> `:BOUGHT`) — 35% of repairs;
       3. **Cypher syntax / clause error** (missing `WITH` alias before aggregation, `WHERE` after `RETURN`, unbound variable) — 25% of repairs.
     - Run Tier-1 Guardrail on the broken query to capture the **exact deterministic error message**, forming `user = [Schema + Question + Failed JSON + Guardrail Error] -> assistant = [Fixed JSON]`.
   - **10% (`~2,000` rows) Three-Way Contrastive Boundary & Missing-Schema Refusal**:
     - `~1,300` **Missing-Schema Refusals** (`"answerable": false` + `missing_info`):
       - Schema ablation (drop a queried property, relationship type, or node label from a real schema while keeping the question asking for it, in both EN & ZH);
       - Demonstrative/ambiguous referent refusals (*"查一下刚才那个异常账户的转账路径"* / *"Find neighbors of that flagged node"* without an identifier or filter target — refuses inventing `'flagged_node_id'` placeholders).
     - `~350` **Hard Answerable Near-Misses** (schema HAS the required attribute under an explicit documented property or multi-hop path -> `"answerable": true`, preventing lazy over-refusal).
     - `~350` **Implicit-Global Answerable Queries** (*"统计图里每个国家有多少家公司"* / *"Count all movies released after 2020"* where global scan requires no specific ID -> `"answerable": true`).
4. **RPO-DPO Preference Dataset (`~3,200` pairs)**:
   - `~1,400` **Direction-Flip Hard Pairs**: `chosen = valid directional Cypher`, `rejected = reversed arrow ->/<- Cypher`.
   - `~1,000` **Schema-Hallucination Pairs**: `chosen = schema-faithful property/rel`, `rejected = plausibly hallucinated property/rel`.
   - `~800` **Contrastive Refusal vs Hallucination Pairs**:
     - Missing-schema prompt: `chosen = refusal JSON`, `rejected = hallucinated property Cypher`;
     - Answerable prompt: `chosen = valid Cypher JSON`, `rejected = false refusal JSON`.

### 5.3 Modal Serverless CPU-First & GPU Architecture (`scripts/modal_pipeline.py`)

1. **`upload_and_verify_data` (CPU-only Modal Function, 8 vCPU, `0` GPU)**:
   - Receives pre-verified compressed dataset bundle from local build (or builds/verifies on Modal CPU), writes `train_sft.jsonl`, `val_sft.jsonl`, `train_dpo.jsonl`, `bench_2025v1.jsonl`, and `bench_kuzu_bilingual.jsonl` to `modal.Volume("swiftcypher-vol")`, verifies row counts, schema hashes, and `0` holdout leakage, and commits Volume before returning.
2. **`train_sft_and_dpo` (Modal `A100-80GB`, `scaledown_window=15`)**:
   - Loads `Qwen/Qwen3-4B-Instruct-2507` in pure `bf16` (`load_in_4bit=False`), LoRA `r=64, lora_alpha=128`, target all linear projections (`q_proj..down_proj`).
   - **Stage A (SFT)**: Unsloth sequence packing (`packing=True`, `max_seq_length=2048`), `lr=2e-4`, cosine schedule, `num_train_epochs=2` (with `eval_strategy="steps"`, `load_best_model_at_end=True`), wrapped in automatic OOM step-down loop (`bs=64, accum=1, ckpt=False` -> `bs=32, accum=2, ckpt=False` -> `bs=16, accum=4, ckpt="unsloth"`). Saves `sft_adapter`.
   - **Stage B (RPO-DPO)**: Reloads `sft_adapter` with `lora_` gradients explicitly enabled, trains `DPOTrainer` (`rpo_alpha=0.5`, `beta=0.20`, `lr=8e-6`, `max_grad_norm=0.5`, `1` epoch). Saves `dpo_adapter`.
   - **Stage C (`WARP` Merge)**: Interpolates `warp_adapter = 0.55 * sft_adapter + 0.45 * dpo_adapter` in `safetensors`.
3. **`benchmark_and_export_gguf` (Modal `A100-80GB`, `scaledown_window=15`)**:
   - Evaluates `SFT`, `DPO`, and `WARP` across full Suite A (500 `neo4j/text2cypher-2025v1` test) + Suite B (300 live `kuzu` execution + bilingual + direction-trap + contrastive refusal) + 20-sample `batch_size=1` `p50` latency probe; selects objective Pareto winner (`best_lora`), computing composite Pareto score prioritizing `kuzu EX` + `Direction Pass %` + `Refusal F1` + `2025v1 Structural F1` with `False Refusal <= 3%`.
   - Runs **Two-Track Market Competitor Benchmark** in length-sorted OOM-safe batches (parallelizing CPU `antlr4-cypher` + `kuzu` verification across worker processes) against:
     - `Qwen/Qwen3-4B-Instruct-2507` (Base)
     - `neo4j/text-to-cypher-Gemma-3-4B-Instruct-2025.04.0` (Neo4j Official 4B)
     - `ragraph-ai/stable-cypher-instruct-3b` (Community 3B)
     - `SwiftCypher-4B` (Standalone JSON + Full Guardrail + 1-Shot Self-Repair)
   - Exports canonical `SwiftCypher-4B-Q8_0.gguf` and `SwiftCypher-4B-Q4_K_M.gguf` + `checksums.json` (SHA-256 + byte size) to `modal.Volume`.
4. **`publish_to_hf` (CPU-only Modal Function, `0` GPU)**:
   - Uploads GGUFs + `Modelfile` + `checksums.json` to `xiain/SwiftCypher-4B-GGUF` and `best_lora` to `xiain/SwiftCypher-4B-LoRA` (`HF_XET_HIGH_PERFORMANCE=1`), verifies remote LFS `size` and `sha256` (`dict` + `BlobLfsInfo` safe), and renders `HF_MODEL_CARD.md` with real benchmark metrics.

---

## 6. What Is Left to the Builder

The following implementation details are delegated to engineering execution without needing further user input:
- Exact regex/state-machine parser in `src/swiftcypher/schema_parser.py` to normalize all 3 input schema formats (Neo4j Markdown, dict/JSON relationship lists, and compact arrow DDL) into a unified `GraphSchema` dataclass.
- Exact `antlr4-cypher` AST visitor implementation in `src/swiftcypher/guardrail.py` to resolve variable-to-label bindings (`(p:Person)` -> `p` has label `Person`) across `MATCH` / `OPTIONAL MATCH` / `WITH` clauses for precise `(StartLabel)-[:REL]->(EndLabel)` direction and `p.prop` whitelist verification.
- Exact schema design and deterministic synthetic seed data for the 6 `kuzu` property-graph databases in Suite B.
- CLI ergonomics (`swiftcypher` command with `--check` zero-LLM validator mode) and FastAPI gateway (`serve/api_gateway.py` with Bearer API keys, token-bucket rate limiting, Tier-1 AST/Direction guardrail, optional Tier-2 Neo4j Bolt `EXPLAIN`, and automatic 1-shot self-repair).
- Flagship bilingual repository documentation (`README.md`, `README_zh.md`, `templates/HF_MODEL_CARD.md`) following Qwen/Bartowski/SwiftSQL standards.
