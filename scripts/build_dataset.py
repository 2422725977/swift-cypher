#!/usr/bin/env python3
"""Multi-core parallel dataset builder for SwiftCypher-4B.

Builds:
- data/processed/train_sft.jsonl       (~20,000 rows: 70% Generate EN+ZH / 20% 1-Shot Repair / 10% Contrastive Refusal)
- data/processed/val_sft.jsonl         (600 rows)
- data/processed/train_dpo.jsonl       (~3,200 RPO-DPO hard-negative preference pairs)
- data/processed/bench_2025v1_test.jsonl (500 stratified official test rows)
- data/processed/bench_kuzu_300.jsonl  (300 embedded Kuzu live-execution + bilingual + contrastive cases)
- data/processed/manifest.json         (counts, ratios, SHA-256 checksums, zero-leakage audit)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os

# Avoid hf-xet native Rust TLS stall behind macOS/corporate TLS proxies
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from swiftcypher.eval_metrics import normalize_cypher
from swiftcypher.guardrail import validate_cypher
from swiftcypher.kuzu_bench import DOMAIN_SCHEMAS_MD, build_kuzu_suite
from swiftcypher.schema import (
    SYSTEM_PROMPT,
    CypherOutput,
    build_generate_messages,
    build_repair_messages,
    parse_model_output,
    unescape_cypher_whitespace,
)
from swiftcypher.schema_parser import (
    GraphSchema,
    parse_graph_schema,
    render_compact_ddl,
    render_property_map,
)


def normalize_question_key(text: str) -> str:
    """Normalize a natural-language question for strict holdout deduplication."""
    s = (text or "").lower().strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^\w\u4e00-\u9fff ]+", "", s)
    return s.strip()


def _json_dumps_compact(obj: CypherOutput) -> str:
    return json.dumps(obj.model_dump(), ensure_ascii=False, separators=(",", ":"))


def _concise_plan_for_cypher(cypher: str) -> str:
    up = cypher.upper()
    hops = cypher.count("->") + cypher.count("<-")
    has_with = bool(re.search(r"\bWITH\b", up))
    has_opt = "OPTIONAL MATCH" in up
    if hops >= 3 or (has_with and hops >= 2) or has_opt:
        parts: list[str] = []
        if hops >= 2:
            parts.append(f"{hops}-hop match")
        if has_opt:
            parts.append("optional match")
        if has_with:
            parts.append("WITH pipeline")
        if "ORDER BY" in up:
            parts.append("sorted")
        plan = " + ".join(parts)
        return plan[:58]
    return ""


def _validate_batch_worker(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Worker executed inside ProcessPoolExecutor to parse schemas & AST-verify gold Cypher."""
    verified: list[dict[str, Any]] = []
    for row in batch:
        q = (row.get("question") or "").strip()
        schema_str = (row.get("schema") or "").strip()
        cypher = unescape_cypher_whitespace(row.get("cypher") or "").strip().rstrip(";").strip()
        if not q or not schema_str or not cypher:
            continue
        if len(schema_str) > 14000 or len(cypher) > 900 or len(q) > 500:
            continue

        gs = parse_graph_schema(schema_str)
        if gs.is_empty():
            continue
        # Compress overly verbose APOC JSON (>5000 chars) into clean Markdown/DDL/Property-Map
        if len(schema_str) > 5000:
            schema_str = render_compact_ddl(gs)

        res = validate_cypher(cypher, gs)
        if not res.valid:
            continue

        verified.append(
            {
                "instance_id": str(row.get("instance_id") or ""),
                "question": q,
                "schema": schema_str,
                "cypher": cypher,
                "data_source": str(row.get("data_source") or "unknown"),
                "db_alias": str(row.get("database_reference_alias") or "none"),
                "labels": res.extracted_labels,
                "rel_types": res.extracted_rel_types,
                "plan": _concise_plan_for_cypher(cypher),
            }
        )
    return verified


def _parallel_validate_rows(rows: list[dict[str, Any]], max_workers: int) -> list[dict[str, Any]]:
    if not rows:
        return []
    chunk_size = max(100, min(600, len(rows) // max(1, max_workers * 2) + 1))
    chunks = [rows[i : i + chunk_size] for i in range(0, len(rows), chunk_size)]
    if max_workers <= 1 or len(chunks) == 1:
        out: list[dict[str, Any]] = []
        for ch in chunks:
            out.extend(_validate_batch_worker(ch))
        return out

    out = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for part in pool.map(_validate_batch_worker, chunks):
            out.extend(part)
    return out


# ── Training-Only Bilingual & Asymmetric-Direction GraphRAG Synthesis ──────
# Strictly disjoint from the 6 Kuzu benchmark domains (fincen, ecommerce, org_hr, biomed, social_movies, supply_chain)!

_TRAIN_ONLY_DOMAINS: list[dict[str, Any]] = [
    {
        "name": "academic_citation",
        "schema_md": """Node properties:
- **Paper**
  - `paper_id`: STRING
  - `title`: STRING
  - `pub_year`: INTEGER
  - `citations`: INTEGER
  - `venue`: STRING
- **Scholar**
  - `scholar_id`: STRING
  - `name`: STRING
  - `h_index`: INTEGER
- **Institution**
  - `inst_id`: STRING
  - `name`: STRING
  - `country`: STRING
Relationship properties:
- **AUTHORED**
  - `author_order`: INTEGER
The relationships:
(:Scholar)-[:AUTHORED]->(:Paper)
(:Scholar)-[:AFFILIATED_WITH]->(:Institution)
(:Paper)-[:CITES]->(:Paper)
(:Scholar)-[:ADVISED]->(:Scholar)""",
        "entities": [
            ("Transformer Scaling", "Graph Neural Survey", "Dr. Chen", "Prof. Miller", "Tsinghua", "MIT", "NeurIPS", 2023, 150, 35),
            ("Sparse Attention", "Diffusion Foundations", "Dr. Sato", "Prof. Weber", "ETH Zurich", "Tokyo Univ", "ICML", 2024, 90, 28),
            ("ZeroShot Cypher", "Knowledge Graph QA", "Dr. Patel", "Prof. Gomez", "Stanford", "Oxford", "ACL", 2022, 210, 42),
            ("LowRank Adapters", "Quantized Inference", "Dr. Lin", "Prof. Dubois", "PKU", "INRIA", "ICLR", 2025, 65, 19),
        ],
        "templates": [
            # Standard bilingual
            ("en", "List papers published in venue '{venue}' after {yr} with title and citations.", "MATCH (p:Paper {{venue: '{venue}'}}) WHERE p.pub_year > {yr} RETURN p.title, p.citations", "gen"),
            ("zh", "查询在 '{venue}' 发表且年份晚于 {yr} 年的论文标题和引用量。", "MATCH (p:Paper {{venue: '{venue}'}}) WHERE p.pub_year > {yr} RETURN p.title, p.citations", "gen"),
            ("en", "Which institution is scholar '{s1}' affiliated with?", "MATCH (s:Scholar {{name: '{s1}'}})-[:AFFILIATED_WITH]->(i:Institution) RETURN i.name", "gen"),
            ("zh", "学者 '{s1}' 隶属于哪所机构？返回机构名称。", "MATCH (s:Scholar {{name: '{s1}'}})-[:AFFILIATED_WITH]->(i:Institution) RETURN i.name", "gen"),
            ("en", "Find top 5 scholars from '{country}' ordered by h_index descending.", "MATCH (s:Scholar)-[:AFFILIATED_WITH]->(i:Institution {{country: '{country}'}}) RETURN s.name, s.h_index ORDER BY s.h_index DESC LIMIT 5", "gen"),
            ("zh", "查找来自 '{country}' 机构且按 h_index 从高到低排名前5的学者姓名与 h_index。", "MATCH (s:Scholar)-[:AFFILIATED_WITH]->(i:Institution {{country: '{country}'}}) RETURN s.name, s.h_index ORDER BY s.h_index DESC LIMIT 5", "gen"),
            # Asymmetric direction pairs (crucial for RPO-DPO & SFT!)
            ("en", "Which papers does '{p1}' cite? Return cited paper titles.", "MATCH (src:Paper {{title: '{p1}'}})-[:CITES]->(cited:Paper) RETURN cited.title", "dir", "MATCH (src:Paper {{title: '{p1}'}})<-[:CITES]-(cited:Paper) RETURN cited.title"),
            ("zh", "论文 '{p1}' 引用了哪些文献？返回被引用论文的标题。", "MATCH (src:Paper {{title: '{p1}'}})-[:CITES]->(cited:Paper) RETURN cited.title", "dir", "MATCH (src:Paper {{title: '{p1}'}})<-[:CITES]-(cited:Paper) RETURN cited.title"),
            ("en", "Which papers cite '{p2}'? Return citing paper titles.", "MATCH (citing:Paper)-[:CITES]->(target:Paper {{title: '{p2}'}}) RETURN citing.title", "dir", "MATCH (citing:Paper)<-[:CITES]-(target:Paper {{title: '{p2}'}}) RETURN citing.title"),
            ("zh", "哪些论文引用了 '{p2}'？返回施引论文的标题。", "MATCH (citing:Paper)-[:CITES]->(target:Paper {{title: '{p2}'}}) RETURN citing.title", "dir", "MATCH (citing:Paper)<-[:CITES]-(target:Paper {{title: '{p2}'}}) RETURN citing.title"),
            ("en", "Which students did '{s2}' advise?", "MATCH (adv:Scholar {{name: '{s2}'}})-[:ADVISED]->(stu:Scholar) RETURN stu.name", "dir", "MATCH (adv:Scholar {{name: '{s2}'}})<-[:ADVISED]-(stu:Scholar) RETURN stu.name"),
            ("zh", "导师 '{s2}' 指导过哪些学生？返回学生姓名。", "MATCH (adv:Scholar {{name: '{s2}'}})-[:ADVISED]->(stu:Scholar) RETURN stu.name", "dir", "MATCH (adv:Scholar {{name: '{s2}'}})<-[:ADVISED]-(stu:Scholar) RETURN stu.name"),
            ("en", "Who was the advisor of '{s1}'?", "MATCH (adv:Scholar)-[:ADVISED]->(stu:Scholar {{name: '{s1}'}}) RETURN adv.name", "dir", "MATCH (adv:Scholar)<-[:ADVISED]-(stu:Scholar {{name: '{s1}'}}) RETURN adv.name"),
            ("zh", "谁是 '{s1}' 的指导老师？返回导师姓名。", "MATCH (adv:Scholar)-[:ADVISED]->(stu:Scholar {{name: '{s1}'}}) RETURN adv.name", "dir", "MATCH (adv:Scholar)<-[:ADVISED]-(stu:Scholar {{name: '{s1}'}}) RETURN adv.name"),
        ],
        "missing": [
            ("en", "What is the DOI and impact_factor of paper '{p1}'?", ["Paper.doi", "Paper.impact_factor"]),
            ("zh", "查询论文 '{p1}' 的 DOI 编号和期刊影响因子（impact_factor）。", ["Paper.doi", "Paper.impact_factor"]),
            ("en", "Which grant funded scholar '{s1}'?", ["Grant", "FUNDED_BY"]),
            ("zh", "哪项科研基金（Grant）资助了学者 '{s1}'？", ["Grant", "FUNDED_BY"]),
        ],
    },
    {
        "name": "cloud_microservices",
        "schema_md": """Node properties:
- **Service**
  - `svc_id`: STRING
  - `name`: STRING
  - `tier`: STRING
  - `p99_ms`: FLOAT
- **Cluster**
  - `cluster_id`: STRING
  - `region`: STRING
  - `provider`: STRING
- **DatabaseNode**
  - `db_id`: STRING
  - `engine`: STRING
  - `storage_gb`: INTEGER
Relationship properties:
- **CALLS**
  - `rps`: INTEGER
The relationships:
(:Service)-[:DEPLOYED_IN]->(:Cluster)
(:Service)-[:READS_FROM]->(:DatabaseNode)
(:Service)-[:CALLS]->(:Service)""",
        "entities": [
            ("auth-gateway", "token-signer", "checkout-api", "billing-worker", "ap-east-1", "AWS", "postgres", 2022, 120, 45),
            ("search-router", "vector-index", "feed-ranker", "feature-store", "eu-west-1", "GCP", "redis", 2023, 85, 30),
            ("order-ingress", "inventory-core", "notify-hub", "audit-sink", "us-east-2", "Azure", "clickhouse", 2024, 200, 50),
        ],
        "templates": [
            ("en", "List services deployed in region '{venue}' with p99_ms above {h}.", "MATCH (s:Service)-[:DEPLOYED_IN]->(c:Cluster {{region: '{venue}'}}) WHERE s.p99_ms > {h} RETURN s.name, s.p99_ms", "gen"),
            ("zh", "列出部署在 '{venue}' 区域且 p99_ms 大于 {h} 的服务名称与延迟。", "MATCH (s:Service)-[:DEPLOYED_IN]->(c:Cluster {{region: '{venue}'}}) WHERE s.p99_ms > {h} RETURN s.name, s.p99_ms", "gen"),
            ("en", "Which database engine does service '{p1}' read from?", "MATCH (s:Service {{name: '{p1}'}})-[:READS_FROM]->(d:DatabaseNode) RETURN d.engine", "gen"),
            ("zh", "服务 '{p1}' 读取哪种引擎（engine）的数据库节点？", "MATCH (s:Service {{name: '{p1}'}})-[:READS_FROM]->(d:DatabaseNode) RETURN d.engine", "gen"),
            ("en", "Which downstream services does '{p1}' directly call?", "MATCH (caller:Service {{name: '{p1}'}})-[:CALLS]->(callee:Service) RETURN callee.name", "dir", "MATCH (caller:Service {{name: '{p1}'}})<-[:CALLS]-(callee:Service) RETURN callee.name"),
            ("zh", "服务 '{p1}' 直接调用了哪些下游服务？返回下游服务名称。", "MATCH (caller:Service {{name: '{p1}'}})-[:CALLS]->(callee:Service) RETURN callee.name", "dir", "MATCH (caller:Service {{name: '{p1}'}})<-[:CALLS]-(callee:Service) RETURN callee.name"),
            ("en", "Which upstream services call '{p2}'?", "MATCH (caller:Service)-[:CALLS]->(callee:Service {{name: '{p2}'}}) RETURN caller.name", "dir", "MATCH (caller:Service)<-[:CALLS]-(callee:Service {{name: '{p2}'}}) RETURN caller.name"),
            ("zh", "哪些上游服务调用了 '{p2}'？返回上游调用方服务名称。", "MATCH (caller:Service)-[:CALLS]->(callee:Service {{name: '{p2}'}}) RETURN caller.name", "dir", "MATCH (caller:Service)<-[:CALLS]-(callee:Service {{name: '{p2}'}}) RETURN caller.name"),
            ("en", "Count how many services are deployed in each region.", "MATCH (s:Service)-[:DEPLOYED_IN]->(c:Cluster) RETURN c.region, count(s)", "gen"),
            ("zh", "按区域（region）统计每个区域部署了多少个服务。", "MATCH (s:Service)-[:DEPLOYED_IN]->(c:Cluster) RETURN c.region, count(s)", "gen"),
        ],
        "missing": [
            ("en", "What is the monthly cloud_cost and cpu_limit of service '{p1}'?", ["Service.cloud_cost", "Service.cpu_limit"]),
            ("zh", "查询服务 '{p1}' 的每月云成本（cloud_cost）和 CPU 配额。", ["Service.cloud_cost", "Service.cpu_limit"]),
            ("en", "Check the error rate of that crashing pod from last night.", ["Service identifier (svc_id or name)", "Service.error_rate"]),
            ("zh", "查一下昨晚崩溃的那个服务的错误率。", ["Service identifier (svc_id or name)", "Service.error_rate"]),
        ],
    },
    {
        "name": "airline_routes",
        "schema_md": """Node properties:
- **Airport**
  - `iata`: STRING
  - `city`: STRING
  - `country`: STRING
- **Airline**
  - `code`: STRING
  - `name`: STRING
  - `alliance`: STRING
Relationship properties:
- **FLIGHT_TO**
  - `distance_km`: INTEGER
  - `duration_min`: INTEGER
The relationships:
(:Airline)-[:HUB_AT]->(:Airport)
(:Airport)-[:FLIGHT_TO]->(:Airport)""",
        "entities": [
            ("PVG", "NRT", "SkyAsia", "StarAlliance", "Shanghai", "China", "Star", 2024, 1800, 165),
            ("SIN", "SYD", "MerlionAir", "OneWorld", "Singapore", "Singapore", "OneWorld", 2024, 6300, 470),
            ("FRA", "JFK", "EuroWingsPro", "SkyTeam", "Frankfurt", "Germany", "SkyTeam", 2024, 6200, 510),
        ],
        "templates": [
            ("en", "Which destination airports have direct flights FROM airport '{p1}'?", "MATCH (orig:Airport {{iata: '{p1}'}})-[:FLIGHT_TO]->(dest:Airport) RETURN dest.iata, dest.city", "dir", "MATCH (orig:Airport {{iata: '{p1}'}})<-[:FLIGHT_TO]-(dest:Airport) RETURN dest.iata, dest.city"),
            ("zh", "从 '{p1}' 机场出发有哪些直飞目的地机场？返回目的地机场代码和城市。", "MATCH (orig:Airport {{iata: '{p1}'}})-[:FLIGHT_TO]->(dest:Airport) RETURN dest.iata, dest.city", "dir", "MATCH (orig:Airport {{iata: '{p1}'}})<-[:FLIGHT_TO]-(dest:Airport) RETURN dest.iata, dest.city"),
            ("en", "Which origin airports have direct flights arriving AT '{p2}'?", "MATCH (orig:Airport)-[:FLIGHT_TO]->(dest:Airport {{iata: '{p2}'}}) RETURN orig.iata, orig.city", "dir", "MATCH (orig:Airport)<-[:FLIGHT_TO]-(dest:Airport {{iata: '{p2}'}}) RETURN orig.iata, orig.city"),
            ("zh", "哪些始发机场有直飞到达 '{p2}' 机场的航班？返回始发机场代码和城市。", "MATCH (orig:Airport)-[:FLIGHT_TO]->(dest:Airport {{iata: '{p2}'}}) RETURN orig.iata, orig.city", "dir", "MATCH (orig:Airport)<-[:FLIGHT_TO]-(dest:Airport {{iata: '{p2}'}}) RETURN orig.iata, orig.city"),
            ("en", "List airlines in alliance '{venue}' and their hub airport city.", "MATCH (al:Airline {{alliance: '{venue}'}})-[:HUB_AT]->(ap:Airport) RETURN al.name, ap.city", "gen"),
            ("zh", "列出属于 '{venue}' 联盟的航空公司名称及其枢纽机场所在城市。", "MATCH (al:Airline {{alliance: '{venue}'}})-[:HUB_AT]->(ap:Airport) RETURN al.name, ap.city", "gen"),
        ],
        "missing": [
            ("en", "What is the ticket_price and aircraft_model on flights from '{p1}'?", ["FLIGHT_TO.ticket_price", "FLIGHT_TO.aircraft_model"]),
            ("zh", "查询从 '{p1}' 出发航班的票价（ticket_price）和执飞机型。", ["FLIGHT_TO.ticket_price", "FLIGHT_TO.aircraft_model"]),
        ],
    },
    {
        "name": "venture_investment",
        "schema_md": """Node properties:
- **Fund**
  - `fund_id`: STRING
  - `name`: STRING
  - `aum_musd`: FLOAT
- **Startup**
  - `startup_id`: STRING
  - `name`: STRING
  - `sector`: STRING
  - `founded_year`: INTEGER
- **Founder**
  - `founder_id`: STRING
  - `name`: STRING
Relationship properties:
- **INVESTED_IN**
  - `round`: STRING
  - `amount_musd`: FLOAT
The relationships:
(:Fund)-[:INVESTED_IN]->(:Startup)
(:Founder)-[:FOUNDED]->(:Startup)
(:Startup)-[:ACQUIRED]->(:Startup)""",
        "entities": [
            ("NeuralMesh", "DataPulse", "HorizonVC", "PeakCapital", "EnterpriseAI", "US", "SeriesA", 2021, 25, 12),
            ("BioSynth", "CellForge", "HelixVentures", "NovaFund", "Biotech", "CH", "Seed", 2022, 14, 8),
            ("QuantumGrid", "EdgePhoton", "PacificPartners", "AtlasVC", "Robotics", "CN", "SeriesB", 2020, 60, 30),
        ],
        "templates": [
            ("en", "Which startups did '{p1}' acquire?", "MATCH (buyer:Startup {{name: '{p1}'}})-[:ACQUIRED]->(target:Startup) RETURN target.name", "dir", "MATCH (buyer:Startup {{name: '{p1}'}})<-[:ACQUIRED]-(target:Startup) RETURN target.name"),
            ("zh", "初创公司 '{p1}' 收购了哪些公司？返回被收购公司名称。", "MATCH (buyer:Startup {{name: '{p1}'}})-[:ACQUIRED]->(target:Startup) RETURN target.name", "dir", "MATCH (buyer:Startup {{name: '{p1}'}})<-[:ACQUIRED]-(target:Startup) RETURN target.name"),
            ("en", "Which company acquired '{p2}'?", "MATCH (buyer:Startup)-[:ACQUIRED]->(target:Startup {{name: '{p2}'}}) RETURN buyer.name", "dir", "MATCH (buyer:Startup)<-[:ACQUIRED]-(target:Startup {{name: '{p2}'}}) RETURN buyer.name"),
            ("zh", "哪家公司收购了 '{p2}'？返回收购方名称。", "MATCH (buyer:Startup)-[:ACQUIRED]->(target:Startup {{name: '{p2}'}}) RETURN buyer.name", "dir", "MATCH (buyer:Startup)<-[:ACQUIRED]-(target:Startup {{name: '{p2}'}}) RETURN buyer.name"),
            ("en", "Find funds that invested more than {h} million in '{s3}' sector startups.", "MATCH (f:Fund)-[inv:INVESTED_IN]->(s:Startup {{sector: '{s3}'}}) WHERE inv.amount_musd > {h} RETURN DISTINCT f.name", "gen"),
            ("zh", "查找在 '{s3}' 赛道单笔投资额超过 {h} 百万美元的投资基金名称。", "MATCH (f:Fund)-[inv:INVESTED_IN]->(s:Startup {{sector: '{s3}'}}) WHERE inv.amount_musd > {h} RETURN DISTINCT f.name", "gen"),
        ],
        "missing": [
            ("en", "What is the post_money_valuation and arr of startup '{p1}'?", ["Startup.post_money_valuation", "Startup.arr"]),
            ("zh", "查询公司 '{p1}' 的投后估值（valuation）和年度经常性收入（ARR）。", ["Startup.post_money_valuation", "Startup.arr"]),
        ],
    },
]


def _reformat_schema_diversity(schema_str: str, rng: random.Random) -> str:
    """Keep 65% original format, 20% compact arrow DDL, 15% property-map format."""
    r = rng.random()
    if r < 0.65:
        return schema_str
    gs = parse_graph_schema(schema_str)
    if gs.is_empty():
        return schema_str
    if r < 0.85:
        return render_compact_ddl(gs)
    return render_property_map(gs)


def _localize_question_to_zh(en_q: str, labels: list[str], rng: random.Random) -> str | None:
    """Convert common English graph query phrasings into natural Chinese GraphRAG questions."""
    q = en_q.strip()
    m = re.match(r"^(?:What are|List|Show|Find|Return|Get)\s+the\s+([A-Za-z0-9_]+)\s+of\s+all\s+([A-Za-z0-9_ ]+?)\??$", q, re.I)
    if m:
        prop, ent = m.group(1), m.group(2).strip()
        return rng.choice([
            f"列出所有 {ent} 的 {prop}。",
            f"查询图谱中全部 {ent} 节点的 {prop}。",
        ])
    m2 = re.match(r"^How many\s+([A-Za-z0-9_ ]+?)\s+(?:are there|exist)(?:\s+in total)?\??$", q, re.I)
    if m2:
        ent = m2.group(1).strip()
        return f"统计图谱中一共有多少个 {ent}？"
    if q.lower().startswith("count the number of "):
        rest = q[20:].rstrip("?. ")
        return f"统计符合以下条件的数量：{rest}。"
    if q.lower().startswith("which ") and labels:
        return f"请用 Cypher 查询：{q}"
    return None


# ── Perturbations for 1-Shot Repair & Hard-Negative DPO ─────────────────────

_HALLUCINATED_PROP_SYNONYMS: dict[str, str] = {
    "name": "full_name",
    "title": "item_title",
    "id": "uuid",
    "amount": "total_amount",
    "price": "unit_price_usd",
    "country": "nation_code",
    "city": "city_name",
    "score": "rating_score",
    "year": "created_year",
    "released": "release_date",
    "born": "birth_year",
    "status": "current_status",
}

_HALLUCINATED_REL_SYNONYMS: dict[str, str] = {
    "ACTED_IN": "STARRED_IN",
    "DIRECTED": "FILMED_BY",
    "KNOWS": "CONNECTED_TO",
    "PURCHASED": "BOUGHT_ITEM",
    "WORKS_AT": "EMPLOYED_BY_ORG",
    "BELONGS_TO": "PART_OF_GROUP",
    "CITES": "REFERENCES_PAPER",
    "CALLS": "INVOKES_RPC",
    "AUTHORED": "WROTE_PAPER",
    "INVESTED_IN": "BACKED_STARTUP",
}


def _perturb_for_repair_or_dpo(
    cypher: str,
    schema_str: str,
    rng: random.Random,
) -> tuple[str, str, str] | None:
    """Create a realistic invalid Cypher + validator error message.

    Returns (broken_cypher, validator_error_str, error_category) or None if no clean perturbation applies.
    """
    gs = parse_graph_schema(schema_str)
    modes = ["direction", "property", "rel_or_label", "syntax"]
    rng.shuffle(modes)

    for mode in modes:
        cand: str | None = None
        if mode == "direction":
            if "]->" in cypher:
                cand = cypher.replace("]->", "]-(", 1)  # wait: proper flip is -[:R]-> to <-[:R]-
                cand = re.sub(r"-\s*\[([^\]]+)\]\s*->", r"<-[\1]-", cypher, count=1)
            elif "<-[" in cypher:
                cand = re.sub(r"<-\s*\[([^\]]+)\]\s*-", r"-[\1]->", cypher, count=1)
        elif mode == "property":
            m_prop = re.search(r"\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\b", cypher)
            if m_prop:
                v_name, p_name = m_prop.group(1), m_prop.group(2)
                fake_p = _HALLUCINATED_PROP_SYNONYMS.get(p_name, f"{p_name}_val")
                if fake_p not in gs.all_properties:
                    cand = cypher[: m_prop.start()] + f"{v_name}.{fake_p}" + cypher[m_prop.end() :]
        elif mode == "rel_or_label":
            m_rel = re.search(r"\[\s*([A-Za-z0-9_]*)\s*:\s*([A-Za-z_][A-Za-z0-9_]*)", cypher)
            if m_rel:
                r_var, r_type = m_rel.group(1), m_rel.group(2)
                fake_r = _HALLUCINATED_REL_SYNONYMS.get(r_type, f"{r_type}_REL")
                if fake_r not in gs.all_rel_types:
                    prefix = f"[{r_var}:{fake_r}" if r_var else f"[:{fake_r}"
                    cand = cypher[: m_rel.start()] + prefix + cypher[m_rel.end() :]
            else:
                m_lbl = re.search(r"\(\s*([A-Za-z0-9_]*)\s*:\s*([A-Za-z_][A-Za-z0-9_]*)", cypher)
                if m_lbl:
                    n_var, lbl = m_lbl.group(1), m_lbl.group(2)
                    fake_l = f"{lbl}Record"
                    if fake_l not in gs.nodes:
                        prefix = f"({n_var}:{fake_l}" if n_var else f"(:{fake_l}"
                        cand = cypher[: m_lbl.start()] + prefix + cypher[m_lbl.end() :]
        elif mode == "syntax":
            choice = rng.choice(["select", "unclosed_paren", "missing_colon"])
            if choice == "select" and "RETURN " in cypher.upper():
                cand = re.sub(r"\bRETURN\b", "SELECT", cypher, count=1, flags=re.IGNORECASE)
            elif choice == "missing_colon" and "[:" in cypher:
                cand = cypher.replace("[:", "[", 1)
            else:
                cand = cypher.replace("RETURN", ") RETURN", 1) if "RETURN" in cypher else cypher + " )"

        if cand and cand != cypher:
            g_res = validate_cypher(cand, gs)
            if not g_res.valid and g_res.errors:
                return cand, "; ".join(g_res.errors), g_res.error_code or mode

    return None


def _ablate_schema_for_refusal(
    row: dict[str, Any],
    rng: random.Random,
) -> tuple[str, str, list[str]] | None:
    """Drop a queried property or relationship from the schema so the original question becomes unanswerable."""
    gs = parse_graph_schema(row["schema"])
    cypher = row["cypher"]

    # Try ablating a specific queried property `v.prop`
    prop_matches = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\.([A-Za-z_][A-Za-z0-9_]*)\b", cypher)
    for prop in prop_matches:
        owners = [lbl for lbl, pset in gs.nodes.items() if prop in pset]
        rel_owners = [rt for rt, pset in gs.rel_props.items() if prop in pset]
        if len(owners) == 1 and not rel_owners and len(gs.nodes[owners[0]]) >= 2:
            owner_lbl = owners[0]
            ablated = GraphSchema(
                nodes={k: (set(v) - {prop} if k == owner_lbl else set(v)) for k, v in gs.nodes.items()},
                rel_props={k: set(v) for k, v in gs.rel_props.items()},
                triplets=set(gs.triplets),
            )
            rendered = render_compact_ddl(ablated) if rng.random() < 0.5 else render_property_map(ablated)
            # Confirm original cypher is now invalid on ablated schema!
            if not validate_cypher(cypher, rendered).valid:
                return rendered, row["question"], [f"{owner_lbl}.{prop}"]

    # Or ablate a queried relationship type
    for rt in row["rel_types"]:
        if len(gs.triplets) >= 2 and any(r == rt for _, r, _ in gs.triplets):
            ablated = GraphSchema(
                nodes={k: set(v) for k, v in gs.nodes.items()},
                rel_props={k: set(v) for k, v in gs.rel_props.items() if k != rt},
                triplets={(s, r, e) for (s, r, e) in gs.triplets if r != rt},
            )
            rendered = render_compact_ddl(ablated) if rng.random() < 0.5 else render_property_map(ablated)
            if not validate_cypher(cypher, rendered).valid:
                return rendered, row["question"], [rt]

    return None


def _synthesize_bilingual_domain_pools(
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate verified EN+ZH multi-format SFT generation, refusal, and asymmetric DPO pairs."""
    gen_records: list[dict[str, Any]] = []
    refusal_records: list[dict[str, Any]] = []
    dpo_pairs: list[dict[str, Any]] = []

    countries = ["US", "CN", "DE", "SG", "JP", "UK", "CH", "FR"]

    for dom in _TRAIN_ONLY_DOMAINS:
        base_md = dom["schema_md"]
        gs = parse_graph_schema(base_md)
        schemas = [base_md, render_compact_ddl(gs), render_property_map(gs)]

        for ent_tuple in dom["entities"]:
            p1, p2, s1, s2, s3, country_base, venue, yr, cites, h_val = ent_tuple
            for fmt_idx, s_txt in enumerate(schemas):
                for year_shift in (0, -1, 1):
                    cur_yr = yr + year_shift
                    cur_h = h_val + (fmt_idx * 5)
                    cur_country = countries[(fmt_idx + abs(year_shift)) % len(countries)]
                    ctx = {
                        "p1": p1,
                        "p2": p2,
                        "s1": s1,
                        "s2": s2,
                        "s3": s3,
                        "country": cur_country if "{country}" in str(dom["templates"]) else country_base,
                        "venue": venue,
                        "yr": cur_yr,
                        "cites": cites,
                        "h": cur_h,
                    }
                    for tpl in dom["templates"]:
                        lang, q_tpl, c_tpl, kind = tpl[0], tpl[1], tpl[2], tpl[3]
                        q_str = q_tpl.format(**ctx)
                        c_str = c_tpl.format(**ctx)
                        vres = validate_cypher(c_str, gs)
                        if not vres.valid:
                            continue
                        gold_out = CypherOutput(
                            plan=_concise_plan_for_cypher(c_str),
                            answerable=True,
                            cypher=c_str,
                            labels=vres.extracted_labels,
                            rel_types=vres.extracted_rel_types,
                            missing_info=[],
                        )
                        gen_records.append(
                            {
                                "task_type": "generate",
                                "lang": lang,
                                "schema": s_txt,
                                "question": q_str,
                                "output": gold_out,
                                "messages": [
                                    *build_generate_messages(s_txt, q_str),
                                    {"role": "assistant", "content": _json_dumps_compact(gold_out)},
                                ],
                            }
                        )
                        if kind == "dir" and len(tpl) >= 5:
                            bad_c = tpl[4].format(**ctx)
                            bad_out = CypherOutput(
                                plan="",
                                answerable=True,
                                cypher=bad_c,
                                labels=vres.extracted_labels,
                                rel_types=vres.extracted_rel_types,
                                missing_info=[],
                            )
                            dpo_pairs.append(
                                {
                                    "category": "asymmetric_direction_flip",
                                    "prompt": build_generate_messages(s_txt, q_str),
                                    "chosen": _json_dumps_compact(gold_out),
                                    "rejected": _json_dumps_compact(bad_out),
                                }
                            )

                for m_lang, m_q_tpl, m_info in dom["missing"]:
                    q_miss = m_q_tpl.format(p1=p1, p2=p2, s1=s1, s2=s2)
                    ref_out = CypherOutput(
                        plan=f"missing {', '.join(m_info[:2])}"[:58],
                        answerable=False,
                        cypher="",
                        labels=[],
                        rel_types=[],
                        missing_info=list(m_info),
                    )
                    refusal_records.append(
                        {
                            "task_type": "refusal_and_contrastive",
                            "subtype": "missing_schema",
                            "lang": m_lang,
                            "schema": s_txt,
                            "question": q_miss,
                            "output": ref_out,
                            "messages": [
                                *build_generate_messages(s_txt, q_miss),
                                {"role": "assistant", "content": _json_dumps_compact(ref_out)},
                            ],
                        }
                    )

    rng.shuffle(gen_records)
    rng.shuffle(refusal_records)
    rng.shuffle(dpo_pairs)
    return gen_records, refusal_records, dpo_pairs


def _audit_sft_chunk_worker(args: tuple[list[dict[str, Any]], set[str]]) -> tuple[int, int, int]:
    chunk, holdout_qs = args
    leaks = 0
    bad_json = 0
    bad_cypher = 0
    for rec in chunk:
        user_txt = rec["messages"][1]["content"]
        q_part = user_txt.split("Question:\n", 1)[-1].split("\n\nPrevious Invalid Output:", 1)[0].strip()
        if normalize_question_key(q_part) in holdout_qs:
            leaks += 1
        try:
            parsed_ass = parse_model_output(rec["messages"][2]["content"], allow_raw_fallback=False)
            if parsed_ass.answerable and not validate_cypher(parsed_ass.cypher).valid:
                bad_cypher += 1
        except Exception:
            bad_json += 1
    return leaks, bad_json, bad_cypher
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_all_splits(
    out_dir: Path,
    *,
    raw_train_override: list[dict[str, Any]] | None = None,
    raw_test_override: list[dict[str, Any]] | None = None,
    target_sft_total: int = 20000,
    target_dpo_total: int = 3200,
    val_size: int = 600,
    bench_2025v1_size: int = 500,
    max_workers: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Curate and verify all SFT, DPO, validation, and benchmark splits with 0 holdout leakage."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    workers = max_workers or min(12, os.cpu_count() or 4)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Suite-B Kuzu benchmark first and lock its questions/schemas into holdout blacklist
    kuzu_suite = build_kuzu_suite()
    holdout_questions: set[str] = set()
    holdout_ids: set[str] = set()
    holdout_cyphers: set[str] = set()
    holdout_schema_hashes: set[str] = set()

    for kc in kuzu_suite:
        holdout_questions.add(normalize_question_key(kc.question))
        holdout_ids.add(kc.case_id)
        if kc.gold_cypher:
            holdout_cyphers.add(normalize_cypher(kc.gold_cypher))
    for dom_md in DOMAIN_SCHEMAS_MD.values():
        gs_dom = parse_graph_schema(dom_md)
        for variant in (dom_md, render_compact_ddl(gs_dom), render_property_map(gs_dom)):
            holdout_schema_hashes.add(hashlib.md5(variant.strip().encode("utf-8")).hexdigest())

    # 2. Load raw HF dataset (or unit-test override)
    if raw_train_override is not None and raw_test_override is not None:
        raw_train_list = list(raw_train_override)
        raw_test_list = list(raw_test_override)
    else:
        from datasets import load_dataset

        ds = load_dataset("neo4j/text2cypher-2025v1")
        raw_train_list = list(ds["train"])
        raw_test_list = list(ds["test"])

    # Register EVERY official test row (all 4,438, before filtering!) into holdout blacklist
    for trow in raw_test_list:
        tq = normalize_question_key(str(trow.get("question") or ""))
        if tq:
            holdout_questions.add(tq)
        tid = str(trow.get("instance_id") or "").strip()
        if tid:
            holdout_ids.add(tid)
        tc = normalize_cypher(str(trow.get("cypher") or ""))
        ts = hashlib.md5(str(trow.get("schema") or "").strip().encode("utf-8")).hexdigest()
        if tc:
            holdout_cyphers.add(f"{ts}::{tc}")

    # 3. Parallel AST + Schema-Direction validation across CPU cores
    valid_test_rows = _parallel_validate_rows(raw_test_list, workers)
    valid_train_candidates = _parallel_validate_rows(raw_train_list, workers)

    # Filter out any holdout-colliding or duplicate training rows
    clean_train_pool: list[dict[str, Any]] = []
    seen_train_q: set[str] = set()
    removed_leaks = 0

    for row in valid_train_candidates:
        q_key = normalize_question_key(row["question"])
        s_hash = hashlib.md5(row["schema"].strip().encode("utf-8")).hexdigest()
        sc_key = f"{s_hash}::{normalize_cypher(row['cypher'])}"
        if (
            (row["instance_id"] and row["instance_id"] in holdout_ids)
            or q_key in holdout_questions
            or s_hash in holdout_schema_hashes
            or sc_key in holdout_cyphers
        ):
            removed_leaks += 1
            continue
        if q_key in seen_train_q:
            continue
        seen_train_q.add(q_key)
        clean_train_pool.append(row)

    rng.shuffle(clean_train_pool)

    # 4. Stratified official test benchmark (`bench_2025v1_test.jsonl`)
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in valid_test_rows:
        by_source[r["data_source"]].append(r)
    for lst in by_source.values():
        rng.shuffle(lst)

    bench_2025v1: list[dict[str, Any]] = []
    target_test_n = min(bench_2025v1_size, len(valid_test_rows))
    while len(bench_2025v1) < target_test_n and any(by_source.values()):
        for src_k in sorted(by_source.keys()):
            if by_source[src_k] and len(bench_2025v1) < target_test_n:
                bench_2025v1.append(by_source[src_k].pop())

    # 5. Build target counts: 70% Generate / 20% 1-Shot Repair / 10% Contrastive Refusal
    total_with_val = target_sft_total + (val_size if target_sft_total >= 2000 else min(20, target_sft_total // 5))
    n_gen_target = int(round(total_with_val * 0.70))
    n_rep_target = int(round(total_with_val * 0.20))
    n_ref_target = total_with_val - n_gen_target - n_rep_target

    bilingual_gen, bilingual_ref, synth_dpo_dir = _synthesize_bilingual_domain_pools(rng)

    # Filter synthesized pools against holdout_questions too (belt and suspenders)
    bilingual_gen = [r for r in bilingual_gen if normalize_question_key(r["question"]) not in holdout_questions]
    bilingual_ref = [r for r in bilingual_ref if normalize_question_key(r["question"]) not in holdout_questions]

    # Assemble 70% Generation split (~80% HF verified + localized ZH, ~20% multi-domain bilingual GraphRAG)
    sft_gen: list[dict[str, Any]] = []
    bilingual_quota = min(len(bilingual_gen), int(n_gen_target * 0.22))
    sft_gen.extend(bilingual_gen[:bilingual_quota])

    idx_pool = 0
    while len(sft_gen) < n_gen_target and clean_train_pool:
        row = clean_train_pool[idx_pool % len(clean_train_pool)]
        idx_pool += 1
        s_formatted = _reformat_schema_diversity(row["schema"], rng)
        q_use = row["question"]
        lang_tag = "en"
        if idx_pool > len(clean_train_pool) or rng.random() < 0.14:
            zh_q = _localize_question_to_zh(row["question"], row["labels"], rng)
            if zh_q and normalize_question_key(zh_q) not in holdout_questions:
                q_use = zh_q
                lang_tag = "zh"

        out_obj = CypherOutput(
            plan=row["plan"],
            answerable=True,
            cypher=row["cypher"],
            labels=row["labels"],
            rel_types=row["rel_types"],
            missing_info=[],
        )
        sft_gen.append(
            {
                "task_type": "generate",
                "lang": lang_tag,
                "schema": s_formatted,
                "question": q_use,
                "output": out_obj,
                "messages": [
                    *build_generate_messages(s_formatted, q_use),
                    {"role": "assistant", "content": _json_dumps_compact(out_obj)},
                ],
            }
        )
        if idx_pool >= len(clean_train_pool) * 3:
            break

    # Assemble 20% 1-Shot Deterministic Self-Repair split
    sft_repair: list[dict[str, Any]] = []
    dpo_halluc_pairs: list[dict[str, Any]] = []
    repair_sources = list(sft_gen)
    rng.shuffle(repair_sources)

    r_idx = 0
    while len(sft_repair) < n_rep_target and repair_sources and r_idx < len(repair_sources) * 4:
        src = repair_sources[r_idx % len(repair_sources)]
        r_idx += 1
        gold_out: CypherOutput = src["output"]
        pert = _perturb_for_repair_or_dpo(gold_out.cypher, src["schema"], rng)
        if not pert:
            continue
        bad_cypher, err_msg, err_code = pert
        bad_out = CypherOutput(
            plan="",
            answerable=True,
            cypher=bad_cypher,
            labels=gold_out.labels,
            rel_types=gold_out.rel_types,
            missing_info=[],
        )
        fixed_out = CypherOutput(
            plan=f"fix {err_code.lower()}"[:58],
            answerable=True,
            cypher=gold_out.cypher,
            labels=gold_out.labels,
            rel_types=gold_out.rel_types,
            missing_info=[],
        )
        sft_repair.append(
            {
                "task_type": "repair",
                "error_code": err_code,
                "lang": src["lang"],
                "messages": [
                    *build_repair_messages(
                        src["schema"],
                        src["question"],
                        _json_dumps_compact(bad_out),
                        err_msg,
                    ),
                    {"role": "assistant", "content": _json_dumps_compact(fixed_out)},
                ],
            }
        )
        if err_code in ("REVERSED_DIRECTION", "UNKNOWN_PROPERTY", "UNKNOWN_REL_TYPE", "UNKNOWN_LABEL"):
            dpo_halluc_pairs.append(
                {
                    "category": err_code.lower(),
                    "prompt": build_generate_messages(src["schema"], src["question"]),
                    "chosen": _json_dumps_compact(gold_out),
                    "rejected": _json_dumps_compact(bad_out),
                }
            )

    # Assemble 10% Three-Way Contrastive Boundary & Missing-Schema Refusal split
    sft_refusal: list[dict[str, Any]] = []
    dpo_refusal_pairs: list[dict[str, Any]] = []

    n_unans_target = int(round(n_ref_target * 0.65))
    n_contrast_valid = n_ref_target - n_unans_target

    # Part A: Unanswerable missing-schema + ambiguous referent refusals
    sft_refusal.extend(bilingual_ref[: min(len(bilingual_ref), n_unans_target // 2)])

    ablate_pool = list(clean_train_pool)
    rng.shuffle(ablate_pool)
    a_idx = 0
    while len([x for x in sft_refusal if not x["output"].answerable]) < n_unans_target and ablate_pool and a_idx < len(ablate_pool) * 3:
        cand_row = ablate_pool[a_idx % len(ablate_pool)]
        a_idx += 1
        abl = _ablate_schema_for_refusal(cand_row, rng)
        if not abl:
            continue
        abl_schema, abl_q, missing_list = abl
        if rng.random() < 0.35:
            zh_q = _localize_question_to_zh(abl_q, cand_row["labels"], rng)
            if zh_q and normalize_question_key(zh_q) not in holdout_questions:
                abl_q = zh_q
        ref_out = CypherOutput(
            plan=f"missing {missing_list[0]} in schema"[:58],
            answerable=False,
            cypher="",
            labels=[],
            rel_types=[],
            missing_info=missing_list,
        )
        halluc_out = CypherOutput(
            plan="",
            answerable=True,
            cypher=cand_row["cypher"],
            labels=cand_row["labels"],
            rel_types=cand_row["rel_types"],
            missing_info=[],
        )
        sft_refusal.append(
            {
                "task_type": "refusal_and_contrastive",
                "subtype": "ablated_missing",
                "lang": "en",
                "output": ref_out,
                "messages": [
                    *build_generate_messages(abl_schema, abl_q),
                    {"role": "assistant", "content": _json_dumps_compact(ref_out)},
                ],
            }
        )
        dpo_refusal_pairs.append(
            {
                "category": "missing_schema_refusal",
                "prompt": build_generate_messages(abl_schema, abl_q),
                "chosen": _json_dumps_compact(ref_out),
                "rejected": _json_dumps_compact(halluc_out),
            }
        )

        # Contrastive twin! Same question BEFORE ablation IS answerable!
        if len([x for x in sft_refusal if x["output"].answerable]) < n_contrast_valid:
            valid_twin_out = CypherOutput(
                plan=cand_row["plan"],
                answerable=True,
                cypher=cand_row["cypher"],
                labels=cand_row["labels"],
                rel_types=cand_row["rel_types"],
                missing_info=[],
            )
            false_ref_out = CypherOutput(
                plan=f"missing {missing_list[0]}"[:58],
                answerable=False,
                cypher="",
                labels=[],
                rel_types=[],
                missing_info=missing_list,
            )
            sft_refusal.append(
                {
                    "task_type": "refusal_and_contrastive",
                    "subtype": "contrastive_answerable_twin",
                    "lang": "en",
                    "output": valid_twin_out,
                    "messages": [
                        *build_generate_messages(cand_row["schema"], cand_row["question"]),
                        {"role": "assistant", "content": _json_dumps_compact(valid_twin_out)},
                    ],
                }
            )
            dpo_refusal_pairs.append(
                {
                    "category": "anti_false_refusal",
                    "prompt": build_generate_messages(cand_row["schema"], cand_row["question"]),
                    "chosen": _json_dumps_compact(valid_twin_out),
                    "rejected": _json_dumps_compact(false_ref_out),
                }
            )

    # Top up contrastive answerable if needed
    c_idx = 0
    while len(sft_refusal) < n_ref_target and sft_gen:
        twin_src = sft_gen[c_idx % len(sft_gen)]
        c_idx += 1
        sft_refusal.append(
            {
                "task_type": "refusal_and_contrastive",
                "subtype": "implicit_global_valid",
                "lang": twin_src["lang"],
                "output": twin_src["output"],
                "messages": twin_src["messages"],
            }
        )

    # Combine & split SFT into train_sft and val_sft preserving exact stratification
    all_sft: list[dict[str, Any]] = []
    for rec in (*sft_gen[:n_gen_target], *sft_repair[:n_rep_target], *sft_refusal[:n_ref_target]):
        all_sft.append(
            {
                "task_type": rec["task_type"],
                "lang": rec.get("lang", "en"),
                "messages": rec["messages"],
            }
        )
    rng.shuffle(all_sft)

    actual_val = val_size if len(all_sft) > val_size * 3 else max(10, len(all_sft) // 10)
    val_sft = all_sft[:actual_val]
    train_sft = all_sft[actual_val:]

    # Combine DPO preference pairs (~45% direction flip, ~30% schema hallucination, ~25% refusal/anti-false-refusal)
    dir_only_halluc = [p for p in dpo_halluc_pairs if p["category"] == "reversed_direction"]
    other_halluc = [p for p in dpo_halluc_pairs if p["category"] != "reversed_direction"]
    all_dir_dpo = synth_dpo_dir + dir_only_halluc
    rng.shuffle(all_dir_dpo)
    rng.shuffle(other_halluc)
    rng.shuffle(dpo_refusal_pairs)

    n_dpo_dir = int(target_dpo_total * 0.45)
    n_dpo_hal = int(target_dpo_total * 0.30)
    n_dpo_ref = target_dpo_total - n_dpo_dir - n_dpo_hal

    train_dpo = (
        all_dir_dpo[:n_dpo_dir]
        + other_halluc[:n_dpo_hal]
        + dpo_refusal_pairs[:n_dpo_ref]
    )
    rng.shuffle(train_dpo)

    # 6. Final Parallel Audit: Verify 0 holdout leakage + 100% valid JSON & Cypher across all train_sft!
    task_counts: Counter[str] = Counter(rec["task_type"] for rec in train_sft)
    leak_count = 0
    invalid_json_count = 0
    invalid_cypher_count = 0

    audit_chunk_sz = max(100, len(train_sft) // max(1, workers * 2) + 1)
    audit_chunks = [(train_sft[i : i + audit_chunk_sz], holdout_questions) for i in range(0, len(train_sft), audit_chunk_sz)]
    if workers <= 1 or len(audit_chunks) == 1:
        for ch in audit_chunks:
            l_c, j_c, c_c = _audit_sft_chunk_worker(ch)
            leak_count += l_c
            invalid_json_count += j_c
            invalid_cypher_count += c_c
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for l_c, j_c, c_c in pool.map(_audit_sft_chunk_worker, audit_chunks):
                leak_count += l_c
                invalid_json_count += j_c
                invalid_cypher_count += c_c

    # Write JSONL splits
    def _write_jsonl(fname: str, items: list[dict[str, Any]]) -> Path:
        p = out_dir / fname
        with p.open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        return p

    p_train_sft = _write_jsonl("train_sft.jsonl", train_sft)
    p_val_sft = _write_jsonl("val_sft.jsonl", val_sft)
    p_train_dpo = _write_jsonl("train_dpo.jsonl", train_dpo)
    p_bench_2025 = _write_jsonl("bench_2025v1_test.jsonl", bench_2025v1)
    p_bench_kuzu = _write_jsonl("bench_kuzu_300.jsonl", [asdict(c) for c in kuzu_suite])

    total_sft_n = max(1, len(train_sft))
    manifest = {
        "system_prompt_words": len(SYSTEM_PROMPT.split()),
        "raw_hf_train_rows": len(raw_train_list),
        "raw_hf_test_rows": len(raw_test_list),
        "verified_hf_train_rows": len(clean_train_pool),
        "verified_hf_test_rows": len(valid_test_rows),
        "removed_potential_overlaps": removed_leaks,
        "holdout_leak_count": leak_count,
        "invalid_assistant_json_count": invalid_json_count,
        "invalid_answerable_cypher_count": invalid_cypher_count,
        "sft_train_count": len(train_sft),
        "sft_val_count": len(val_sft),
        "dpo_train_count": len(train_dpo),
        "bench_2025v1_test_count": len(bench_2025v1),
        "bench_kuzu_300_count": len(kuzu_suite),
        "sft_task_counts": dict(task_counts),
        "sft_task_ratios": {
            k: round(task_counts[k] / total_sft_n, 4)
            for k in ("generate", "repair", "refusal_and_contrastive")
        },
        "dpo_category_counts": dict(Counter(x["category"] for x in train_dpo)),
        "files_sha256": {
            p.name: {"sha256": _sha256_file(p), "size_bytes": p.stat().st_size}
            for p in (p_train_sft, p_val_sft, p_train_dpo, p_bench_2025, p_bench_kuzu)
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "cpu_workers": workers,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SwiftCypher-4B SFT, DPO, and Benchmark splits in parallel.")
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--sft-total", type=int, default=20000)
    parser.add_argument("--dpo-total", type=int, default=3200)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    manifest = build_all_splits(
        Path(args.out_dir),
        target_sft_total=args.sft_total,
        target_dpo_total=args.dpo_total,
        max_workers=args.workers,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
