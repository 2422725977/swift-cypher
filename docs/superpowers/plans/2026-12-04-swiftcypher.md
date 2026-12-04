# SwiftCypher-4B Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build, fine-tune, benchmark, and publish **SwiftCypher-4B** (`Qwen/Qwen3-4B-Instruct-2507`), a bilingual read-only Text-to-Cypher & GraphRAG model (70% generate / 20% 1-shot self-repair / 10% missing-schema refusal) paired with a `<5ms` deterministic openCypher AST + directional schema whitelist guardrail, FastAPI gateway, CPU-first parallel Modal Serverless pipeline, GGUF/LoRA Hugging Face release, and bilingual GitHub repository.

**Architecture:** A modular Python package (`src/swiftcypher/`) implements the Pydantic JSON contract, multi-format GraphRAG schema parser, two-tier `antlr4-cypher` AST + `(StartLabel)-[:REL]->(EndLabel)` directional whitelist + optional Neo4j Bolt `EXPLAIN` guardrail, embedded `kuzu` live-execution benchmark engine, CLI, and FastAPI 1-shot self-repair gateway. Offline multi-core `ProcessPoolExecutor` scripts curate and pre-validate ~20k SFT + ~3.2k RPO-DPO examples with `0` holdout leakage, upload them via a CPU-only Modal stage to `modal.Volume("swiftcypher-vol")`, run pure `bf16` LoRA SFT + RPO-DPO + `WARP` Pareto selection + Two-Track competitor benchmarking + GGUF export on Modal `A100-80GB`, and publish SHA-256-verified artifacts to Hugging Face and GitHub via CPU-only stages.

**Tech Stack:** Python 3.11+, `uv`, `pydantic>=2.7`, `antlr4-python3-runtime` + `antlr4-cypher`, `kuzu>=0.11`, `neo4j>=5.20`, `fastapi`, `uvicorn`, `httpx`, `datasets`, `pyarrow`, `modal`, `unsloth`, `trl`, `peft`, `safetensors`, `huggingface_hub`, `pytest`.

**Spec:** `/Users/xi/.gemini/antigravity/scratch/swift-cypher/docs/superpowers/specs/2026-12-04-swiftcypher-design.md`

## Global Constraints

- **Project Root:** `/Users/xi/.gemini/antigravity/scratch/swift-cypher`
- **Upstream Base Model:** `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0, pure ChatML, zero `<think>` tags)
- **System Prompt Budget:** `SYSTEM_PROMPT <= 220` tokens; `"plan"` field must be `""` on routine 1–2 hop queries and `<= 60` chars on 3+ hop pipelines, self-repairs, or refusals.
- **Task Mix & Zero Leakage:** ~70% Generation (EN + ZH across Neo4j Markdown, property-map, and compact arrow DDL) / ~20% 1-Shot Deterministic Self-Repair / ~10% Three-Way Contrastive Refusal; `0` exact or normalized overlap against all `4,438` `neo4j/text2cypher-2025v1` test rows and all `300` `kuzu` Suite-B benchmark rows.
- **Compute & Modal Hygiene:** Parallelize local dataset curation and AST/schema verification with `ProcessPoolExecutor`; upload/verify datasets on `modal.Volume("swiftcypher-vol")` via a **CPU-only** Modal function before invoking any GPU; set `scaledown_window=15` on GPU functions; upload HF artifacts via a **CPU-only** Modal function; wrap Modal CLI with `scripts/modal_cli.py` (`SSL_CERT_FILE` injection) and verify `0` active tasks after every stage.
- **Publishing Targets:** Hugging Face `xiain/SwiftCypher-4B-GGUF` (`SwiftCypher-4B-Q8_0.gguf`, `SwiftCypher-4B-Q4_K_M.gguf`, `checksums.json`, `Modelfile`) and `xiain/SwiftCypher-4B-LoRA` (`library_name: peft`); GitHub `2422725977/swift-cypher` (`README.md` + `README_zh.md` + tracked `outputs/*_report.json`).

## Review Focus

1. **Mutation keywords or arrows inside string literals/comments** (`WHERE m.note CONTAINS 'DELETE -> DROP'`): Read-only gate and directional pattern extractor must ignore string literals and comments instead of false-blocking safe read queries (tested in Task 2: `test_mutation_keywords_inside_string_literal_allowed`).
2. **Chained multi-hop reversed arrows vs valid self-loop endpoints** (`(a:Person)-[:KNOWS]->(b:Person)<-[:PURCHASED]-(p:Product)` where `(:Person)-[:PURCHASED]->(:Product)`): Static verifier must catch reversed distinct-label triplets inside multi-hop chains while permitting valid self-relations `(:Employee)-[:REPORTS_TO]->(:Employee)` (tested in Task 2: `test_chained_multi_hop_reversed_arrow_detected_while_self_rel_allowed`).
3. **Backtick-escaped identifiers and multi-label node patterns** (``MATCH (u:`User Account`:VIP) RETURN u.`full_name` ``): Verifier must unescape backticks and union allowed properties across all labels attached to variable `u` (tested in Task 2: `test_backtick_escaped_and_multi_label_node_properties`).
4. **Variable re-aliasing and aggregation aliases across `WITH` clauses** (`MATCH (p:Person)-[:ACTED_IN]->(m:Movie) WITH m AS film, count(p) AS cnt WHERE film.released > 2000 RETURN film.title ORDER BY cnt DESC`): Verifier must propagate `m -> film` label bindings across `WITH` and recognize projected aliases like `cnt` without flagging them as unknown schema properties (tested in Task 2: `test_with_alias_projection_and_aggregation_order_by`).
5. **Node-only schemas with empty relationships section** (`Node properties: - **Article** (`title`: STRING)` and blank `The relationships:`): Schema parser must return an empty `rels` set cleanly and allow single-node `MATCH (a:Article) RETURN a.title` while rejecting invented relationships (tested in Task 1: `test_parse_node_only_schema_without_relationships`).

---

### Task 1: Package Scaffold, JSON Contract & Multi-Format Graph Schema Parser

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `LICENSE`
- Create: `src/swiftcypher/__init__.py`
- Create: `src/swiftcypher/schema.py`
- Create: `src/swiftcypher/schema_parser.py`
- Test: `tests/test_schema_and_parser.py`

**Interfaces:**
- Consumes: Raw model strings and raw GraphRAG schema strings (Neo4j Markdown, property-map/dict format, compact arrow DDL).
- Produces:
  - `src/swiftcypher/schema.py`:
    - `SYSTEM_PROMPT: str`
    - `class CypherOutput(BaseModel)` with fields `plan: str = ""`, `answerable: bool = True`, `cypher: str = ""`, `labels: list[str] = []`, `rel_types: list[str] = []`, `missing_info: list[str] = []`
    - `export_json_schema() -> dict[str, Any]`
    - `parse_model_output(raw: str) -> CypherOutput` (strips `<think>...</think>`, markdown fences, trailing commas/control chars, recovers raw Cypher fallback only when explicitly requested via `allow_raw_fallback: bool = False`)
    - `build_generate_messages(schema_text: str, question: str) -> list[dict[str, str]]`
    - `build_repair_messages(schema_text: str, question: str, failed_output: str, error_msg: str) -> list[dict[str, str]]`
  - `src/swiftcypher/schema_parser.py`:
    - `@dataclass class GraphSchema`: `nodes: dict[str, set[str]]`, `rel_props: dict[str, set[str]]`, `triplets: set[tuple[str, str, str]]` (`(start_label, rel_type, end_label)`)
    - `parse_graph_schema(schema_text: str) -> GraphSchema`
    - `render_compact_ddl(schema: GraphSchema) -> str`
    - `render_property_map(schema: GraphSchema) -> str`

- [ ] **Step 1: Scaffold `pyproject.toml`, `.gitignore`, Apache-2.0 `LICENSE`, create `.venv` via `uv`, and write failing tests in `tests/test_schema_and_parser.py`**

```python
def test_system_prompt_budget_and_json_recovery():
    assert len(SYSTEM_PROMPT.split()) <= 165
    raw = "<think>noop</think>\n```json\n{\"plan\":\"\",\"answerable\":true,\"cypher\":\"MATCH (n:Movie) RETURN n.title\n\",\"labels\":[\"Movie\"],\"rel_types\":[],\"missing_info\":[]}\n```"
    out = parse_model_output(raw)
    assert out.answerable is True
    assert out.cypher.strip() == "MATCH (n:Movie) RETURN n.title"

def test_parse_all_three_schema_formats():
    md = "Node properties:\n- **Filing**\n  - `sar_id`: STRING\n- **Entity**\n  - `name`: STRING\nThe relationships:\n(:Filing)-[:BENEFITS]->(:Entity)"
    pm = "Graph schema: Relevant node labels and their properties (with datatypes) are:\nArticle {title: STRING}\nKeyword {}\nRelevant relationships are:\n{'start': Article, 'type': HAS_KEY, 'end': Keyword }"
    ddl = "(:Person {name: STRING, age: INT})-[:WORKS_AT {since: INT}]->(:Company {name: STRING})"
    s_md, s_pm, s_ddl = parse_graph_schema(md), parse_graph_schema(pm), parse_graph_schema(ddl)
    assert ("Filing", "BENEFITS", "Entity") in s_md.triplets and "sar_id" in s_md.nodes["Filing"]
    assert ("Article", "HAS_KEY", "Keyword") in s_pm.triplets and "title" in s_pm.nodes["Article"]
    assert ("Person", "WORKS_AT", "Company") in s_ddl.triplets and "since" in s_ddl.rel_props["WORKS_AT"]

def test_parse_node_only_schema_without_relationships():
    node_only = "Node properties:\n- **Article**\n  - `title`: STRING\nRelationship properties:\n\nThe relationships:\n"
    s = parse_graph_schema(node_only)
    assert s.nodes == {"Article": {"title"}}
    assert s.triplets == set()
```

- [ ] **Step 2: Run `pytest` to verify tests fail**

Run: `uv run pytest tests/test_schema_and_parser.py -v`
Expected: FAIL (`ModuleNotFoundError` / missing symbols)

- [ ] **Step 3: Implement `src/swiftcypher/schema.py` and `src/swiftcypher/schema_parser.py`**

Implement `CypherOutput`, control-char/fence/`<think>` stripping JSON recovery, message builders, and multi-format `parse_graph_schema` + format renderers (`render_compact_ddl`, `render_property_map`).

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_schema_and_parser.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml .gitignore LICENSE docs/superpowers/ src/swiftcypher/__init__.py src/swiftcypher/schema.py src/swiftcypher/schema_parser.py tests/test_schema_and_parser.py
git commit -m "feat: add SwiftCypher JSON contract and multi-format schema parser"
```

---

### Task 2: Two-Tier Deterministic Cypher Guardrail (AST + Directional Schema Whitelist + Read-Only + Optional Neo4j `EXPLAIN`)

**Files:**
- Create: `src/swiftcypher/guardrail.py`
- Test: `tests/test_guardrail.py`

**Interfaces:**
- Consumes: `GraphSchema`, `parse_graph_schema` from `src/swiftcypher/schema_parser.py`.
- Produces:
  - `@dataclass class GuardrailResult`:
    - `valid: bool`
    - `errors: list[str]`
    - `error_code: str | None` (`"EMPTY_CYPHER" | "READ_ONLY_VIOLATION" | "PLACEHOLDER_OR_DOS" | "SYNTAX_ERROR" | "UNKNOWN_LABEL" | "UNKNOWN_REL_TYPE" | "REVERSED_DIRECTION" | "UNKNOWN_PROPERTY" | "NEO4J_EXPLAIN_ERROR" | None`)
    - `extracted_labels: list[str]`
    - `extracted_rel_types: list[str]`
    - `latency_ms: float`
  - `validate_cypher(cypher: str, schema: GraphSchema | str | None = None, *, allow_mutations: bool = False, max_varlen_hops: int | None = 10, neo4j_uri: str | None = None, neo4j_auth: tuple[str, str] | None = None) -> GuardrailResult`

- [ ] **Step 1: Write failing guardrail tests in `tests/test_guardrail.py` (including Review Focus items 1–4)**

```python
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
The relationships:
(:Person)-[:KNOWS]->(:Person)
(:Person)-[:PURCHASED]->(:Product)
"""

def test_reversed_direction_caught_with_actionable_hint():
    res = validate_cypher("MATCH (p:Product)-[:PURCHASED]->(u:Person) RETURN u.name", SCHEMA)
    assert not res.valid and res.error_code == "REVERSED_DIRECTION"
    assert "(:Person)-[:PURCHASED]->(:Product)" in res.errors[0]

def test_unknown_label_rel_and_property_caught():
    assert validate_cypher("MATCH (c:Customer) RETURN c.name", SCHEMA).error_code == "UNKNOWN_LABEL"
    assert validate_cypher("MATCH (p:Person)-[:BOUGHT]->(pr:Product) RETURN pr.title", SCHEMA).error_code == "UNKNOWN_REL_TYPE"
    assert validate_cypher("MATCH (p:Person) RETURN p.salary", SCHEMA).error_code == "UNKNOWN_PROPERTY"

def test_mutation_keywords_inside_string_literal_allowed():
    res = validate_cypher("MATCH (p:Product) WHERE p.title CONTAINS 'DELETE -> DROP SET' RETURN p.title", SCHEMA)
    assert res.valid, res.errors
    bad = validate_cypher("MATCH (p:Product) DETACH DELETE p", SCHEMA)
    assert not bad.valid and bad.error_code == "READ_ONLY_VIOLATION"

def test_chained_multi_hop_reversed_arrow_detected_while_self_rel_allowed():
    ok = validate_cypher("MATCH (a:Person)<-[:KNOWS]-(b:Person) RETURN a.name", SCHEMA)
    assert ok.valid
    bad = validate_cypher("MATCH (a:Person)-[:KNOWS]->(b:Person)<-[:PURCHASED]-(p:Product) RETURN a.name", SCHEMA)
    assert not bad.valid and bad.error_code == "REVERSED_DIRECTION"

def test_backtick_escaped_and_multi_label_node_properties():
    q1 = "MATCH (u:`User Account`) RETURN u.`full_name`"
    q2 = "MATCH (p:Person:Actor) RETURN p.name, p.award"
    assert validate_cypher(q1, SCHEMA).valid
    assert validate_cypher(q2, SCHEMA).valid

def test_with_alias_projection_and_aggregation_order_by():
    q = "MATCH (p:Person)-[:PURCHASED]->(pr:Product) WITH pr AS item, count(p) AS buyers WHERE item.price > 10 RETURN item.title, buyers ORDER BY buyers DESC LIMIT 5"
    res = validate_cypher(q, SCHEMA)
    assert res.valid, res.errors
```

- [ ] **Step 2: Run `pytest` to verify tests fail**

Run: `uv run pytest tests/test_guardrail.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'swiftcypher.guardrail'`)

- [ ] **Step 3: Implement `src/swiftcypher/guardrail.py`**

Use `antlr4-cypher` (`CypherLexer`, `CypherParser`, custom `ErrorListener`) for `<5ms` openCypher syntax parsing, token-stream string/comment-aware read-only & placeholder/unbounded-varlen checks, `MATCH`/`OPTIONAL MATCH`/`WITH` variable-to-label propagation, `(StartLabel)-[:REL_TYPE]->(EndLabel)` direction checking with actionable fix hints, and optional Tier-2 `EXPLAIN` execution via `neo4j.GraphDatabase`.

- [ ] **Step 4: Run tests and verify `<10ms` average latency**

Run: `uv run pytest tests/test_guardrail.py -v`
Expected: PASS (all syntax, direction, whitelist, string-literal, multi-label, and `WITH` alias tests pass in `<10ms` per query)

- [ ] **Step 5: Commit**

```bash
git add src/swiftcypher/guardrail.py tests/test_guardrail.py
git commit -m "feat: implement two-tier openCypher AST and directional schema guardrail"
```

---

### Task 3: Embedded `kuzu` Live Graph Execution Benchmark & Two-Track Evaluation Engine

**Files:**
- Create: `src/swiftcypher/eval_metrics.py`
- Create: `src/swiftcypher/kuzu_bench.py`
- Test: `tests/test_eval_and_kuzu.py`

**Interfaces:**
- Consumes: `CypherOutput`, `parse_model_output` (`schema.py`), `validate_cypher` (`guardrail.py`).
- Produces:
  - `src/swiftcypher/eval_metrics.py`:
    - `extract_cypher_candidate(raw_text: str, track: Literal["native_raw", "structured_json"]) -> tuple[CypherOutput, bool]` (returns parsed output + `json_valid` flag; strips `<think>` and markdown code fences fairly in `native_raw` track)
    - `normalize_cypher(cypher: str) -> str`
    - `compute_structural_f1(gold_cypher: str, pred_cypher: str) -> float` (compares normalized labels, directed relationship patterns, `WHERE` operators, `RETURN`/`ORDER BY`/`LIMIT` clauses)
  - `src/swiftcypher/kuzu_bench.py`:
    - `@dataclass class KuzuBenchCase`: `case_id: str`, `domain: str`, `lang: Literal["en", "zh"]`, `category: Literal["standard", "direction_trap", "refusal_missing", "contrastive_valid", "implicit_global"]`, `schema_text: str`, `question: str`, `answerable: bool`, `gold_cypher: str`, `missing_info: list[str]`
    - `materialize_kuzu_databases(base_dir: Path) -> dict[str, Path]` (creates & seeds 6 deterministic property-graph `kuzu` DBs: `fincen`, `ecommerce`, `org_hr`, `biomed`, `social_movies`, `supply_chain`)
    - `build_kuzu_suite() -> list[KuzuBenchCase]` (300 deterministic cases: EN + ZH, asymmetric direction traps, and 3-way contrastive refusals)
    - `execute_kuzu_query(db_path: Path, cypher: str) -> tuple[bool, list[tuple[Any, ...]], str]`
    - `compare_kuzu_results(gold_rows: list[tuple[Any, ...]], pred_rows: list[tuple[Any, ...]], ordered: bool) -> bool`

- [ ] **Step 1: Write failing tests in `tests/test_eval_and_kuzu.py`**

```python
def test_kuzu_suite_100_percent_gold_executable_and_direction_trap_sensitive(tmp_path):
    dbs = materialize_kuzu_databases(tmp_path)
    suite = build_kuzu_suite()
    assert len(suite) == 300
    ans_cases = [c for c in suite if c.answerable]
    ref_cases = [c for c in suite if not c.answerable]
    assert len(ans_cases) >= 220 and len(ref_cases) >= 60
    for c in ans_cases:
        g = validate_cypher(c.gold_cypher, c.schema_text)
        assert g.valid, f"{c.case_id}: {g.errors}"
        ok, rows, err = execute_kuzu_query(dbs[c.domain], c.gold_cypher)
        assert ok and len(rows) > 0, f"{c.case_id} failed or empty: {err}"
    trap = next(c for c in ans_cases if c.category == "direction_trap")
    flipped = trap.gold_cypher.replace("->", "<__TMP__").replace("<-", "->").replace("<__TMP__", "<-")
    ok_g, rows_g, _ = execute_kuzu_query(dbs[trap.domain], trap.gold_cypher)
    ok_f, rows_f, _ = execute_kuzu_query(dbs[trap.domain], flipped)
    assert not ok_f or not compare_kuzu_results(rows_g, rows_f, ordered="ORDER BY" in trap.gold_cypher.upper())
```

- [ ] **Step 2: Run `pytest` to verify tests fail**

Run: `uv run pytest tests/test_eval_and_kuzu.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `src/swiftcypher/eval_metrics.py` and `src/swiftcypher/kuzu_bench.py`**

Implement fair `native_raw` vs `structured_json` extraction, structural Cypher F1, and the 6 populated `kuzu` property-graph databases + 300 bilingual/direction-trap/contrastive-refusal benchmark cases where every answerable gold query returns non-empty verified rows and asymmetric direction flips yield distinct/wrong results.

- [ ] **Step 4: Run tests to verify 100% of the 300-case `kuzu` benchmark suite passes**

Run: `uv run pytest tests/test_eval_and_kuzu.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/swiftcypher/eval_metrics.py src/swiftcypher/kuzu_bench.py tests/test_eval_and_kuzu.py
git commit -m "feat: add embedded Kuzu live-execution benchmark and two-track evaluator"
```

---

### Task 4: CLI (`--check` Zero-LLM Mode) & FastAPI 1-Shot Self-Repair Guardrail Gateway

**Files:**
- Create: `src/swiftcypher/engine.py`
- Create: `src/swiftcypher/cli.py`
- Create: `serve/__init__.py`
- Create: `serve/api_gateway.py`
- Test: `tests/test_engine_and_gateway.py`

**Interfaces:**
- Consumes: `schema.py`, `schema_parser.py`, `guardrail.py`.
- Produces:
  - `src/swiftcypher/engine.py`:
    - `class SwiftCypherEngine`: `generate_with_guardrail(schema_text: str, question: str, *, max_repairs: int = 1) -> dict[str, Any]` (calls OpenAI/Ollama-compatible backend with `response_format` JSON Schema, validates output via `validate_cypher`, and triggers 1-shot `build_repair_messages` retry if `answerable=True` fails validation)
  - `src/swiftcypher/cli.py`: `main(argv: list[str] | None = None) -> int` supporting `swiftcypher --check --schema ... --cypher ...` (zero-LLM `<5ms` check) and `swiftcypher --schema ... --question ...`
  - `serve/api_gateway.py`: `app: FastAPI` exposing `GET /health`, `POST /v1/validate`, and `POST /v1/text2cypher` (with `SWIFTCYPHER_API_KEYS` Bearer auth, rate limiter, read-only guardrail, optional `SWIFTCYPHER_NEO4J_URI` `EXPLAIN`, and 1-shot self-repair).

- [ ] **Step 1: Write failing mock-backend 1-shot self-repair, auth, and CLI `--check` tests in `tests/test_engine_and_gateway.py`**

```python
def test_one_shot_self_repair_fixes_reversed_arrow_via_gateway():
    # Mock backend returns reversed arrow on turn 1, then corrected arrow after receiving REVERSED_DIRECTION error on turn 2
    ...
    assert resp.status_code == 200
    body = resp.json()
    assert body["answerable"] is True
    assert body["repaired"] is True
    assert body["guardrail_valid"] is True
    assert "(:Person)-[:PURCHASED]->(:Product)" or "-[:PURCHASED]->" in body["cypher"]
```

- [ ] **Step 2: Run `pytest` to verify tests fail**

Run: `uv run pytest tests/test_engine_and_gateway.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `src/swiftcypher/engine.py`, `src/swiftcypher/cli.py`, and `serve/api_gateway.py`**

Implement `SwiftCypherEngine` with JSON Schema `response_format`, deterministic 1-shot self-repair loop, `swiftcypher --check` CLI, and FastAPI gateway with API key auth + sliding-window rate limiter.

- [ ] **Step 4: Run tests to verify CLI and FastAPI gateway pass**

Run: `uv run pytest tests/test_engine_and_gateway.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/swiftcypher/engine.py src/swiftcypher/cli.py serve/ tests/test_engine_and_gateway.py
git commit -m "feat: add SwiftCypher 1-shot repair engine, CLI, and FastAPI gateway"
```

---

### Task 5: Multi-Core Parallel Dataset Curation & Zero-Leakage Verification (`scripts/build_dataset.py`)

**Files:**
- Create: `scripts/build_dataset.py`
- Test: `tests/test_dataset_hygiene.py`

**Interfaces:**
- Consumes: `neo4j/text2cypher-2025v1` (via HF Parquet / `datasets`), `parse_graph_schema`, `render_compact_ddl`, `render_property_map`, `validate_cypher`, `build_kuzu_suite`.
- Produces:
  - `build_all_splits(out_dir: Path, *, max_workers: int | None = None, seed: int = 42) -> dict[str, Any]` writing:
    - `data/processed/train_sft.jsonl` (`~20,000` ChatML examples: ~70% EN+ZH multi-format generation, ~20% 1-shot AST/direction/schema repair, ~10% 3-way contrastive boundary & missing-schema refusal)
    - `data/processed/val_sft.jsonl` (`600` held-out validation examples)
    - `data/processed/train_dpo.jsonl` (`~3,200` RPO-DPO `{prompt, chosen, rejected, category}` pairs: reversed arrows, hallucinated props/labels, contrastive refusals)
    - `data/processed/bench_2025v1_test.jsonl` (`500` stratified held-out test rows from `neo4j/text2cypher-2025v1` `test` split)
    - `data/processed/bench_kuzu_300.jsonl` (`300` Suite-B live `kuzu` execution + bilingual + contrastive cases)
    - `data/processed/manifest.json` (counts, task ratios, SHA-256 hashes, `holdout_leak_count: 0`)

- [ ] **Step 1: Write failing dataset hygiene & zero-leakage tests in `tests/test_dataset_hygiene.py`**

```python
def test_zero_holdout_leakage_and_100_percent_contract_validity(built_dataset_manifest):
    assert built_dataset_manifest["holdout_leak_count"] == 0
    ratios = built_dataset_manifest["sft_task_ratios"]
    assert 0.67 <= ratios["generate"] <= 0.73
    assert 0.18 <= ratios["repair"] <= 0.22
    assert 0.09 <= ratios["refusal_and_contrastive"] <= 0.12
    assert built_dataset_manifest["invalid_assistant_json_count"] == 0
    assert built_dataset_manifest["invalid_answerable_cypher_count"] == 0
```

- [ ] **Step 2: Run `pytest` to verify tests fail**

Run: `uv run pytest tests/test_dataset_hygiene.py -v`
Expected: FAIL (`ModuleNotFoundError` / missing `scripts/build_dataset.py`)

- [ ] **Step 3: Implement `scripts/build_dataset.py` with `ProcessPoolExecutor` multi-core parallelism and run local dataset build**

Use `ProcessPoolExecutor` across all local CPU cores to parse & AST/direction-validate `neo4j/text2cypher-2025v1`, filter noisy synthetic rows, construct bilingual Chinese/English + 3-format schemas, synthesize realistic 1-shot self-repair errors + 3-way contrastive refusals + RPO-DPO hard-negative pairs, and emit `data/processed/*.jsonl` + `manifest.json`.

- [ ] **Step 4: Run `scripts/build_dataset.py` and full `pytest` suite to verify zero leakage and 100% valid gold Cypher**

Run: `uv run python scripts/build_dataset.py && uv run pytest -v`
Expected: Dataset built in `data/processed/` with `holdout_leak_count == 0` and all offline unit tests green.

- [ ] **Step 5: Commit**

```bash
git add scripts/build_dataset.py tests/test_dataset_hygiene.py
git commit -m "feat: add multi-core parallel dataset builder with zero-leakage verification"
```

---

### Task 6: CPU-First Modal Upload, A100-80GB `bf16` SFT + RPO-DPO + `WARP`, Two-Track Benchmark & GGUF Export

**Files:**
- Create: `scripts/modal_cli.py`
- Create: `scripts/modal_pipeline.py`
- Create: `outputs/` (artifacts synced back after run)

**Interfaces:**
- Consumes: `data/processed/*.jsonl`, `src/swiftcypher/*`.
- Produces on `modal.Volume("swiftcypher-vol")` and synced locally to `outputs/`:
  - CPU Stage 1 (`upload_and_verify_data`): uploads compressed dataset tar/zst to `/vol/data/` on CPU container (`0` GPU cost) and verifies SHA-256 + row counts before returning.
  - GPU Stage 2 (`train_sft_and_dpo`, `A100-80GB`, `scaledown_window=15`): trains pure `bf16` LoRA (`r=64, alpha=128`, Unsloth `packing=True`, OOM step-down `bs=64 -> 32 -> 16`) on `Qwen/Qwen3-4B-Instruct-2507`, runs RPO-DPO (`rpo_alpha=0.5, beta=0.20, lr=8e-6, 1 epoch`), and saves `sft_adapter`, `dpo_adapter`, and `warp_adapter (0.55*SFT + 0.45*DPO)`.
  - GPU Stage 3 (`benchmark_and_export`, `A100-80GB`, `scaledown_window=15`): evaluates `SFT` vs `DPO` vs `WARP` across Suite A (`500` `text2cypher-2025v1` test) + Suite B (`300` live `kuzu` execution + bilingual + direction-trap + contrastive refusal) + 20-sample `batch_size=1` `p50` latency probe using multi-core `ProcessPoolExecutor` CPU scoring alongside batched GPU generation; selects objective Pareto `best_lora`; benchmarks competitors (`Qwen/Qwen3-4B-Instruct-2507`, `neo4j/text-to-cypher-Gemma-3-4B-Instruct-2025.04.0`, `ragraph-ai/stable-cypher-instruct-3b`) fairly across Track 1 (`NativeRaw`) and Track 2 (`Structured JSON` + `1-Shot Guardrail`); exports `SwiftCypher-4B-Q8_0.gguf`, `SwiftCypher-4B-Q4_K_M.gguf`, and `checksums.json`.

- [ ] **Step 1: Implement `scripts/modal_cli.py` (TLS proxy `SSL_CERT_FILE` wrapper) and verify Modal connectivity & secrets**

Run: `uv run python scripts/modal_cli.py app list`
Expected: Exits `0` and lists Modal apps cleanly.

- [ ] **Step 2: Implement `scripts/modal_pipeline.py` with strict CPU-stage separation, OOM step-down loop, `WARP` merge, parallel benchmark scoring, and GGUF export**

Ensure `upload_and_verify_data` uses `cpu=8.0` (no GPU), `train_sft_and_dpo` and `benchmark_and_export` use `gpu="A100-80GB"` with `scaledown_window=15`, and `publish_to_hf` uses `cpu=4.0` (no GPU).

- [ ] **Step 3: Execute CPU Stage 1 (`upload_and_verify_data`) FIRST and confirm `0` GPU usage & verified dataset manifest on Volume**

Run: `uv run python scripts/modal_cli.py run scripts/modal_pipeline.py --stage upload`
Expected: `data/processed/*.jsonl` uploaded to `swiftcypher-vol` on CPU container, SHA-256 verified, `modal app list` shows `0` active tasks.

- [ ] **Step 4: Execute GPU Stage 2 (`train_sft_and_dpo`) & Stage 3 (`benchmark_and_export`), sync JSON reports locally, and verify zero residual containers**

Run: `uv run python scripts/modal_cli.py run scripts/modal_pipeline.py --stage train_and_bench && uv run python scripts/modal_cli.py app list`
Expected: `outputs/pareto_selection_report.json`, `outputs/benchmark_report.json`, and `outputs/checksums.json` saved locally; GGUFs (`Q8_0`, `Q4_K_M`) and `best_lora` verified on Volume; `modal app list` reports `Tasks: 0`.

- [ ] **Step 5: Commit Modal pipeline and tracked benchmark reports**

```bash
git add scripts/modal_cli.py scripts/modal_pipeline.py
git add -f outputs/pareto_selection_report.json outputs/benchmark_report.json outputs/checksums.json
git commit -m "feat: complete Modal CPU-first training, two-track benchmark, and GGUF export"
```

---

### Task 7: CPU-Only Hugging Face Publishing, Cryptographic LFS Check & Flagship Bilingual GitHub Release

**Files:**
- Create: `templates/HF_MODEL_CARD.md`
- Create: `Modelfile`
- Create: `README.md`
- Create: `README_zh.md`

**Interfaces:**
- Consumes: `outputs/pareto_selection_report.json`, `outputs/benchmark_report.json`, `outputs/checksums.json`, GGUF & `best_lora` on `modal.Volume("swiftcypher-vol")`.
- Produces:
  - Public HF repos `xiain/SwiftCypher-4B-GGUF` and `xiain/SwiftCypher-4B-LoRA` with verified LFS SHA-256 checksums, `base_model: [Qwen/Qwen3-4B-Instruct-2507]`, `model-index` evaluation badges, and `library_name: peft` on `-LoRA`.
  - Public GitHub repo `2422725977/swift-cypher` with bilingual `README.md` + `README_zh.md` (hero badges, `<a id="..."></a>` anchors, Before/After table, Mermaid guardrail diagram, Hardware & Quantization SHA-256 matrix, 5-ecosystem Quickstart, Two-Track Fair Leaderboard + Pareto ablation, Honest Trade-Offs, and BibTeX).

- [ ] **Step 1: Write `Modelfile`, `templates/HF_MODEL_CARD.md`, `README.md`, and `README_zh.md` populated with exact numbers from `outputs/*_report.json` and `outputs/checksums.json`**

Include exact benchmark scores, honest trade-offs, collapsible SHA-256 table, and 5-ecosystem quickstart (`Ollama`, `swiftcypher --check` CLI, `llama.cpp`, `FastAPI` gateway + `curl`, and Python `PEFT`).

- [ ] **Step 2: Run CPU-only Modal Stage 4 (`publish_to_hf`) and verify remote Hugging Face LFS `size` + `sha256` (`dict` + `BlobLfsInfo` safe)**

Run: `uv run python scripts/modal_cli.py run scripts/modal_pipeline.py --stage publish && uv run python scripts/modal_cli.py app list`
Expected: `xiain/SwiftCypher-4B-GGUF` and `xiain/SwiftCypher-4B-LoRA` live, all LFS SHA-256 assertions pass, `Tasks: 0` on Modal.

- [ ] **Step 3: Run full local `pytest` suite and verify README internal links/anchors**

Run: `uv run pytest -v`
Expected: 100% PASS, zero broken relative links in `README.md` and `README_zh.md`.

- [ ] **Step 4: Commit docs, create & push GitHub repo `2422725977/swift-cypher`, and configure repo metadata**

```bash
git add Modelfile templates/HF_MODEL_CARD.md README.md README_zh.md
git commit -m "docs: add bilingual READMEs, Ollama Modelfile, and HF model card"
gh repo create 2422725977/swift-cypher --public --source=. --remote=origin --push
gh repo edit 2422725977/swift-cypher \
  --homepage "https://huggingface.co/xiain/SwiftCypher-4B-GGUF" \
  --description "SwiftCypher-4B: Lightweight Bilingual Text-to-Cypher & GraphRAG Model (Qwen3-4B) with <5ms AST/Direction Guardrail, 1-Shot Self-Repair & Anti-Hallucination Refusal" \
  --add-topic text2cypher --add-topic neo4j --add-topic graphrag --add-topic cypher --add-topic qwen3 --add-topic gguf --add-topic ollama
```
