"""Embedded Kuzu live-execution benchmark suite (6 multi-domain property graphs, 300 EN+ZH cases)."""

from __future__ import annotations

import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import kuzu

from swiftcypher.schema_parser import parse_graph_schema, render_compact_ddl, render_property_map

CategoryType = Literal[
    "standard",
    "direction_trap",
    "refusal_missing",
    "contrastive_valid",
    "implicit_global",
]


@dataclass
class KuzuBenchCase:
    """Single live-execution or contrastive refusal benchmark item."""

    case_id: str
    domain: str
    lang: Literal["en", "zh"]
    category: CategoryType
    schema_text: str
    question: str
    answerable: bool
    gold_cypher: str = ""
    missing_info: list[str] = field(default_factory=list)


# ── Canonical Markdown Schemas for the 6 Benchmark Domains ─────────────────

DOMAIN_SCHEMAS_MD: dict[str, str] = {
    "fincen": """Node properties:
- **Account**
  - `acc_id`: STRING
  - `holder`: STRING
  - `country`: STRING
  - `risk_score`: INTEGER
  - `balance`: FLOAT
- **Bank**
  - `bank_id`: STRING
  - `name`: STRING
  - `country`: STRING
  - `tier`: STRING
Relationship properties:
- **TRANSFERRED_TO**
  - `amount`: FLOAT
  - `tx_year`: INTEGER
The relationships:
(:Account)-[:HELD_AT]->(:Bank)
(:Account)-[:TRANSFERRED_TO]->(:Account)""",
    "ecommerce": """Node properties:
- **Customer**
  - `cust_id`: STRING
  - `name`: STRING
  - `city`: STRING
  - `vip_level`: INTEGER
- **Item**
  - `item_id`: STRING
  - `title`: STRING
  - `category`: STRING
  - `price`: FLOAT
- **Merchant**
  - `merch_id`: STRING
  - `shop_name`: STRING
  - `rating`: FLOAT
Relationship properties:
- **ORDERED**
  - `qty`: INTEGER
  - `order_year`: INTEGER
The relationships:
(:Customer)-[:ORDERED]->(:Item)
(:Item)-[:SOLD_BY]->(:Merchant)
(:Customer)-[:REFERRED]->(:Customer)""",
    "org_hr": """Node properties:
- **Employee**
  - `emp_id`: STRING
  - `name`: STRING
  - `dept`: STRING
  - `level`: INTEGER
  - `hire_year`: INTEGER
- **Skill**
  - `skill_id`: STRING
  - `name`: STRING
  - `category`: STRING
- **Project**
  - `proj_id`: STRING
  - `title`: STRING
  - `budget`: FLOAT
  - `status`: STRING
Relationship properties:
- **HAS_SKILL**
  - `years`: INTEGER
The relationships:
(:Employee)-[:REPORTS_TO]->(:Employee)
(:Employee)-[:HAS_SKILL]->(:Skill)
(:Employee)-[:LEADS]->(:Project)""",
    "biomed": """Node properties:
- **Drug**
  - `drug_id`: STRING
  - `name`: STRING
  - `phase`: INTEGER
  - `oral`: INTEGER
- **Gene**
  - `gene_id`: STRING
  - `symbol`: STRING
  - `chromosome`: STRING
- **Disease**
  - `dis_id`: STRING
  - `name`: STRING
  - `area`: STRING
Relationship properties:
- **TARGETS**
  - `action`: STRING
- **ASSOCIATED_WITH**
  - `score`: FLOAT
The relationships:
(:Drug)-[:TARGETS]->(:Gene)
(:Drug)-[:TREATS]->(:Disease)
(:Gene)-[:ASSOCIATED_WITH]->(:Disease)
(:Gene)-[:REGULATES]->(:Gene)""",
    "social_movies": """Node properties:
- **User**
  - `user_id`: STRING
  - `handle`: STRING
  - `country`: STRING
  - `followers`: INTEGER
- **Film**
  - `film_id`: STRING
  - `title`: STRING
  - `release_year`: INTEGER
  - `score`: FLOAT
  - `genre`: STRING
Relationship properties:
- **RATED**
  - `stars`: INTEGER
The relationships:
(:User)-[:FOLLOWS]->(:User)
(:User)-[:RATED]->(:Film)
(:Film)-[:SEQUEL_OF]->(:Film)""",
    "supply_chain": """Node properties:
- **Plant**
  - `plant_id`: STRING
  - `name`: STRING
  - `country`: STRING
  - `capacity`: INTEGER
- **Part**
  - `part_id`: STRING
  - `sku`: STRING
  - `category`: STRING
  - `unit_cost`: FLOAT
Relationship properties:
- **SUPPLIES_PART_TO**
  - `lead_days`: INTEGER
- **DEPENDS_ON**
  - `qty_needed`: INTEGER
The relationships:
(:Plant)-[:PRODUCES]->(:Part)
(:Plant)-[:SUPPLIES_PART_TO]->(:Plant)
(:Part)-[:DEPENDS_ON]->(:Part)""",
}


def _schema_variant(domain: str, idx: int) -> str:
    base_md = DOMAIN_SCHEMAS_MD[domain]
    mod = idx % 3
    if mod == 0:
        return base_md
    parsed = parse_graph_schema(base_md)
    if mod == 1:
        return render_compact_ddl(parsed)
    return render_property_map(parsed)


# ── Database Seeding ───────────────────────────────────────────────────────

def materialize_kuzu_databases(base_dir: Path) -> dict[str, Path]:
    """Create and deterministically populate all 6 embedded Kuzu databases."""
    base_dir = Path(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    for domain, statements in _DOMAIN_SEED_SQL.items():
        db_path = base_dir / f"{domain}.kuzu"
        if db_path.exists():
            if db_path.is_dir():
                shutil.rmtree(db_path)
            else:
                db_path.unlink()
        db = kuzu.Database(str(db_path))
        conn = kuzu.Connection(db)
        for stmt in statements:
            conn.execute(stmt)
        paths[domain] = db_path

    return paths


_DOMAIN_SEED_SQL: dict[str, list[str]] = {
    "fincen": [
        "CREATE NODE TABLE Account(acc_id STRING, holder STRING, country STRING, risk_score INT64, balance DOUBLE, PRIMARY KEY (acc_id))",
        "CREATE NODE TABLE Bank(bank_id STRING, name STRING, country STRING, tier STRING, PRIMARY KEY (bank_id))",
        "CREATE REL TABLE HELD_AT(FROM Account TO Bank)",
        "CREATE REL TABLE TRANSFERRED_TO(FROM Account TO Account, amount DOUBLE, tx_year INT64)",
        "CREATE (:Bank {bank_id: 'B1', name: 'Pacific Trust', country: 'SG', tier: 'Tier1'})",
        "CREATE (:Bank {bank_id: 'B2', name: 'Alpine Vault', country: 'CH', tier: 'Tier1'})",
        "CREATE (:Bank {bank_id: 'B3', name: 'Harbor Commercial', country: 'HK', tier: 'Tier2'})",
        "CREATE (:Account {acc_id: 'A1', holder: 'Apex Holdings', country: 'SG', risk_score: 85, balance: 920000.0})",
        "CREATE (:Account {acc_id: 'A2', holder: 'Bluewater Ltd', country: 'HK', risk_score: 45, balance: 310000.0})",
        "CREATE (:Account {acc_id: 'A3', holder: 'Cedar Trading', country: 'CH', risk_score: 92, balance: 1500000.0})",
        "CREATE (:Account {acc_id: 'A4', holder: 'Delta Logistics', country: 'US', risk_score: 20, balance: 180000.0})",
        "MATCH (a:Account {acc_id: 'A1'}), (b:Bank {bank_id: 'B1'}) CREATE (a)-[:HELD_AT]->(b)",
        "MATCH (a:Account {acc_id: 'A2'}), (b:Bank {bank_id: 'B3'}) CREATE (a)-[:HELD_AT]->(b)",
        "MATCH (a:Account {acc_id: 'A3'}), (b:Bank {bank_id: 'B2'}) CREATE (a)-[:HELD_AT]->(b)",
        "MATCH (a:Account {acc_id: 'A4'}), (b:Bank {bank_id: 'B1'}) CREATE (a)-[:HELD_AT]->(b)",
        # Asymmetric directed transfers: A1 -> A2 -> A3, A1 -> A3, A4 -> A1
        "MATCH (s:Account {acc_id: 'A1'}), (t:Account {acc_id: 'A2'}) CREATE (s)-[:TRANSFERRED_TO {amount: 250000.0, tx_year: 2024}]->(t)",
        "MATCH (s:Account {acc_id: 'A2'}), (t:Account {acc_id: 'A3'}) CREATE (s)-[:TRANSFERRED_TO {amount: 190000.0, tx_year: 2024}]->(t)",
        "MATCH (s:Account {acc_id: 'A1'}), (t:Account {acc_id: 'A3'}) CREATE (s)-[:TRANSFERRED_TO {amount: 480000.0, tx_year: 2025}]->(t)",
        "MATCH (s:Account {acc_id: 'A4'}), (t:Account {acc_id: 'A1'}) CREATE (s)-[:TRANSFERRED_TO {amount: 60000.0, tx_year: 2025}]->(t)",
    ],
    "ecommerce": [
        "CREATE NODE TABLE Customer(cust_id STRING, name STRING, city STRING, vip_level INT64, PRIMARY KEY (cust_id))",
        "CREATE NODE TABLE Item(item_id STRING, title STRING, category STRING, price DOUBLE, PRIMARY KEY (item_id))",
        "CREATE NODE TABLE Merchant(merch_id STRING, shop_name STRING, rating DOUBLE, PRIMARY KEY (merch_id))",
        "CREATE REL TABLE ORDERED(FROM Customer TO Item, qty INT64, order_year INT64)",
        "CREATE REL TABLE SOLD_BY(FROM Item TO Merchant)",
        "CREATE REL TABLE REFERRED(FROM Customer TO Customer)",
        "CREATE (:Merchant {merch_id: 'M1', shop_name: 'NovaTech Store', rating: 4.9})",
        "CREATE (:Merchant {merch_id: 'M2', shop_name: 'CozyHome Official', rating: 4.5})",
        "CREATE (:Item {item_id: 'I1', title: 'ProBook 14', category: 'Electronics', price: 1299.0})",
        "CREATE (:Item {item_id: 'I2', title: 'NoiseCancel Buds', category: 'Electronics', price: 199.0})",
        "CREATE (:Item {item_id: 'I3', title: 'ErgoChair Mesh', category: 'Furniture', price: 450.0})",
        "CREATE (:Customer {cust_id: 'C1', name: 'Lin Wei', city: 'Shanghai', vip_level: 3})",
        "CREATE (:Customer {cust_id: 'C2', name: 'Sara Chen', city: 'Shenzhen', vip_level: 2})",
        "CREATE (:Customer {cust_id: 'C3', name: 'Liam Park', city: 'Shanghai', vip_level: 1})",
        "CREATE (:Customer {cust_id: 'C4', name: 'Emma Zhou', city: 'Beijing', vip_level: 3})",
        "MATCH (i:Item {item_id: 'I1'}), (m:Merchant {merch_id: 'M1'}) CREATE (i)-[:SOLD_BY]->(m)",
        "MATCH (i:Item {item_id: 'I2'}), (m:Merchant {merch_id: 'M1'}) CREATE (i)-[:SOLD_BY]->(m)",
        "MATCH (i:Item {item_id: 'I3'}), (m:Merchant {merch_id: 'M2'}) CREATE (i)-[:SOLD_BY]->(m)",
        "MATCH (c:Customer {cust_id: 'C1'}), (i:Item {item_id: 'I1'}) CREATE (c)-[:ORDERED {qty: 1, order_year: 2025}]->(i)",
        "MATCH (c:Customer {cust_id: 'C1'}), (i:Item {item_id: 'I2'}) CREATE (c)-[:ORDERED {qty: 2, order_year: 2025}]->(i)",
        "MATCH (c:Customer {cust_id: 'C2'}), (i:Item {item_id: 'I3'}) CREATE (c)-[:ORDERED {qty: 1, order_year: 2024}]->(i)",
        "MATCH (c:Customer {cust_id: 'C3'}), (i:Item {item_id: 'I2'}) CREATE (c)-[:ORDERED {qty: 3, order_year: 2025}]->(i)",
        "MATCH (c:Customer {cust_id: 'C4'}), (i:Item {item_id: 'I1'}) CREATE (c)-[:ORDERED {qty: 1, order_year: 2024}]->(i)",
        # Asymmetric referrals: C1 referred C2 & C3; C2 referred C4
        "MATCH (a:Customer {cust_id: 'C1'}), (b:Customer {cust_id: 'C2'}) CREATE (a)-[:REFERRED]->(b)",
        "MATCH (a:Customer {cust_id: 'C1'}), (b:Customer {cust_id: 'C3'}) CREATE (a)-[:REFERRED]->(b)",
        "MATCH (a:Customer {cust_id: 'C2'}), (b:Customer {cust_id: 'C4'}) CREATE (a)-[:REFERRED]->(b)",
    ],
    "org_hr": [
        "CREATE NODE TABLE Employee(emp_id STRING, name STRING, dept STRING, level INT64, hire_year INT64, PRIMARY KEY (emp_id))",
        "CREATE NODE TABLE Skill(skill_id STRING, name STRING, category STRING, PRIMARY KEY (skill_id))",
        "CREATE NODE TABLE Project(proj_id STRING, title STRING, budget DOUBLE, status STRING, PRIMARY KEY (proj_id))",
        "CREATE REL TABLE REPORTS_TO(FROM Employee TO Employee)",
        "CREATE REL TABLE HAS_SKILL(FROM Employee TO Skill, years INT64)",
        "CREATE REL TABLE LEADS(FROM Employee TO Project)",
        "CREATE (:Employee {emp_id: 'E1', name: 'Grace Liu', dept: 'Platform', level: 8, hire_year: 2019})",
        "CREATE (:Employee {emp_id: 'E2', name: 'Victor Sun', dept: 'Platform', level: 6, hire_year: 2021})",
        "CREATE (:Employee {emp_id: 'E3', name: 'Nora Xu', dept: 'AI', level: 7, hire_year: 2020})",
        "CREATE (:Employee {emp_id: 'E4', name: 'Leo Zhang', dept: 'AI', level: 5, hire_year: 2023})",
        "CREATE (:Skill {skill_id: 'S1', name: 'Rust', category: 'Systems'})",
        "CREATE (:Skill {skill_id: 'S2', name: 'Cypher', category: 'Graph'})",
        "CREATE (:Skill {skill_id: 'S3', name: 'PyTorch', category: 'ML'})",
        "CREATE (:Project {proj_id: 'P1', title: 'GraphCore', budget: 800000.0, status: 'Active'})",
        "CREATE (:Project {proj_id: 'P2', title: 'AutoRAG', budget: 500000.0, status: 'Active'})",
        "CREATE (:Project {proj_id: 'P3', title: 'LegacySync', budget: 120000.0, status: 'Completed'})",
        # Asymmetric hierarchy: E2 -> E1, E3 -> E1, E4 -> E3
        "MATCH (sub:Employee {emp_id: 'E2'}), (mgr:Employee {emp_id: 'E1'}) CREATE (sub)-[:REPORTS_TO]->(mgr)",
        "MATCH (sub:Employee {emp_id: 'E3'}), (mgr:Employee {emp_id: 'E1'}) CREATE (sub)-[:REPORTS_TO]->(mgr)",
        "MATCH (sub:Employee {emp_id: 'E4'}), (mgr:Employee {emp_id: 'E3'}) CREATE (sub)-[:REPORTS_TO]->(mgr)",
        "MATCH (e:Employee {emp_id: 'E1'}), (s:Skill {skill_id: 'S1'}) CREATE (e)-[:HAS_SKILL {years: 6}]->(s)",
        "MATCH (e:Employee {emp_id: 'E2'}), (s:Skill {skill_id: 'S1'}) CREATE (e)-[:HAS_SKILL {years: 3}]->(s)",
        "MATCH (e:Employee {emp_id: 'E2'}), (s:Skill {skill_id: 'S2'}) CREATE (e)-[:HAS_SKILL {years: 4}]->(s)",
        "MATCH (e:Employee {emp_id: 'E3'}), (s:Skill {skill_id: 'S2'}) CREATE (e)-[:HAS_SKILL {years: 5}]->(s)",
        "MATCH (e:Employee {emp_id: 'E4'}), (s:Skill {skill_id: 'S3'}) CREATE (e)-[:HAS_SKILL {years: 2}]->(s)",
        "MATCH (e:Employee {emp_id: 'E2'}), (p:Project {proj_id: 'P1'}) CREATE (e)-[:LEADS]->(p)",
        "MATCH (e:Employee {emp_id: 'E3'}), (p:Project {proj_id: 'P2'}) CREATE (e)-[:LEADS]->(p)",
        "MATCH (e:Employee {emp_id: 'E1'}), (p:Project {proj_id: 'P3'}) CREATE (e)-[:LEADS]->(p)",
    ],
    "biomed": [
        "CREATE NODE TABLE Drug(drug_id STRING, name STRING, phase INT64, oral INT64, PRIMARY KEY (drug_id))",
        "CREATE NODE TABLE Gene(gene_id STRING, symbol STRING, chromosome STRING, PRIMARY KEY (gene_id))",
        "CREATE NODE TABLE Disease(dis_id STRING, name STRING, area STRING, PRIMARY KEY (dis_id))",
        "CREATE REL TABLE TARGETS(FROM Drug TO Gene, action STRING)",
        "CREATE REL TABLE TREATS(FROM Drug TO Disease)",
        "CREATE REL TABLE ASSOCIATED_WITH(FROM Gene TO Disease, score DOUBLE)",
        "CREATE REL TABLE REGULATES(FROM Gene TO Gene)",
        "CREATE (:Drug {drug_id: 'D1', name: 'Gefitinib', phase: 4, oral: 1})",
        "CREATE (:Drug {drug_id: 'D2', name: 'Osimertinib', phase: 4, oral: 1})",
        "CREATE (:Drug {drug_id: 'D3', name: 'Trastuzumab', phase: 4, oral: 0})",
        "CREATE (:Drug {drug_id: 'D4', name: 'Capmatinib', phase: 3, oral: 1})",
        "CREATE (:Gene {gene_id: 'G1', symbol: 'EGFR', chromosome: 'chr7'})",
        "CREATE (:Gene {gene_id: 'G2', symbol: 'ERBB2', chromosome: 'chr17'})",
        "CREATE (:Gene {gene_id: 'G3', symbol: 'MET', chromosome: 'chr7'})",
        "CREATE (:Gene {gene_id: 'G4', symbol: 'STAT3', chromosome: 'chr17'})",
        "CREATE (:Disease {dis_id: 'DS1', name: 'NSCLC', area: 'Oncology'})",
        "CREATE (:Disease {dis_id: 'DS2', name: 'BreastCancer', area: 'Oncology'})",
        "MATCH (d:Drug {drug_id: 'D1'}), (g:Gene {gene_id: 'G1'}) CREATE (d)-[:TARGETS {action: 'inhibitor'}]->(g)",
        "MATCH (d:Drug {drug_id: 'D2'}), (g:Gene {gene_id: 'G1'}) CREATE (d)-[:TARGETS {action: 'inhibitor'}]->(g)",
        "MATCH (d:Drug {drug_id: 'D3'}), (g:Gene {gene_id: 'G2'}) CREATE (d)-[:TARGETS {action: 'antagonist'}]->(g)",
        "MATCH (d:Drug {drug_id: 'D4'}), (g:Gene {gene_id: 'G3'}) CREATE (d)-[:TARGETS {action: 'inhibitor'}]->(g)",
        "MATCH (d:Drug {drug_id: 'D1'}), (ds:Disease {dis_id: 'DS1'}) CREATE (d)-[:TREATS]->(ds)",
        "MATCH (d:Drug {drug_id: 'D2'}), (ds:Disease {dis_id: 'DS1'}) CREATE (d)-[:TREATS]->(ds)",
        "MATCH (d:Drug {drug_id: 'D3'}), (ds:Disease {dis_id: 'DS2'}) CREATE (d)-[:TREATS]->(ds)",
        "MATCH (g:Gene {gene_id: 'G1'}), (ds:Disease {dis_id: 'DS1'}) CREATE (g)-[:ASSOCIATED_WITH {score: 0.96}]->(ds)",
        "MATCH (g:Gene {gene_id: 'G3'}), (ds:Disease {dis_id: 'DS1'}) CREATE (g)-[:ASSOCIATED_WITH {score: 0.84}]->(ds)",
        "MATCH (g:Gene {gene_id: 'G2'}), (ds:Disease {dis_id: 'DS2'}) CREATE (g)-[:ASSOCIATED_WITH {score: 0.93}]->(ds)",
        # Asymmetric gene regulation: EGFR -> STAT3, MET -> STAT3, ERBB2 -> EGFR
        "MATCH (u:Gene {gene_id: 'G1'}), (v:Gene {gene_id: 'G4'}) CREATE (u)-[:REGULATES]->(v)",
        "MATCH (u:Gene {gene_id: 'G3'}), (v:Gene {gene_id: 'G4'}) CREATE (u)-[:REGULATES]->(v)",
        "MATCH (u:Gene {gene_id: 'G2'}), (v:Gene {gene_id: 'G1'}) CREATE (u)-[:REGULATES]->(v)",
    ],
    "social_movies": [
        "CREATE NODE TABLE User(user_id STRING, handle STRING, country STRING, followers INT64, PRIMARY KEY (user_id))",
        "CREATE NODE TABLE Film(film_id STRING, title STRING, release_year INT64, score DOUBLE, genre STRING, PRIMARY KEY (film_id))",
        "CREATE REL TABLE FOLLOWS(FROM User TO User)",
        "CREATE REL TABLE RATED(FROM User TO Film, stars INT64)",
        "CREATE REL TABLE SEQUEL_OF(FROM Film TO Film)",
        "CREATE (:User {user_id: 'U1', handle: 'cinephile_kai', country: 'CN', followers: 18000})",
        "CREATE (:User {user_id: 'U2', handle: 'maya_reviews', country: 'US', followers: 42000})",
        "CREATE (:User {user_id: 'U3', handle: 'jun_frames', country: 'JP', followers: 9500})",
        "CREATE (:User {user_id: 'U4', handle: 'lena_cut', country: 'DE', followers: 5200})",
        "CREATE (:Film {film_id: 'F1', title: 'Dune Part One', release_year: 2021, score: 8.0, genre: 'SciFi'})",
        "CREATE (:Film {film_id: 'F2', title: 'Dune Part Two', release_year: 2024, score: 8.6, genre: 'SciFi'})",
        "CREATE (:Film {film_id: 'F3', title: 'Past Lives', release_year: 2023, score: 7.9, genre: 'Drama'})",
        # Asymmetric FOLLOWS: U1->U2, U3->U2, U4->U1
        "MATCH (a:User {user_id: 'U1'}), (b:User {user_id: 'U2'}) CREATE (a)-[:FOLLOWS]->(b)",
        "MATCH (a:User {user_id: 'U3'}), (b:User {user_id: 'U2'}) CREATE (a)-[:FOLLOWS]->(b)",
        "MATCH (a:User {user_id: 'U4'}), (b:User {user_id: 'U1'}) CREATE (a)-[:FOLLOWS]->(b)",
        "MATCH (u:User {user_id: 'U1'}), (f:Film {film_id: 'F2'}) CREATE (u)-[:RATED {stars: 5}]->(f)",
        "MATCH (u:User {user_id: 'U2'}), (f:Film {film_id: 'F2'}) CREATE (u)-[:RATED {stars: 5}]->(f)",
        "MATCH (u:User {user_id: 'U3'}), (f:Film {film_id: 'F1'}) CREATE (u)-[:RATED {stars: 4}]->(f)",
        "MATCH (u:User {user_id: 'U4'}), (f:Film {film_id: 'F3'}) CREATE (u)-[:RATED {stars: 5}]->(f)",
        # Asymmetric SEQUEL_OF: F2 -> F1
        "MATCH (s:Film {film_id: 'F2'}), (o:Film {film_id: 'F1'}) CREATE (s)-[:SEQUEL_OF]->(o)",
    ],
    "supply_chain": [
        "CREATE NODE TABLE Plant(plant_id STRING, name STRING, country STRING, capacity INT64, PRIMARY KEY (plant_id))",
        "CREATE NODE TABLE Part(part_id STRING, sku STRING, category STRING, unit_cost DOUBLE, PRIMARY KEY (part_id))",
        "CREATE REL TABLE PRODUCES(FROM Plant TO Part)",
        "CREATE REL TABLE SUPPLIES_PART_TO(FROM Plant TO Plant, lead_days INT64)",
        "CREATE REL TABLE DEPENDS_ON(FROM Part TO Part, qty_needed INT64)",
        "CREATE (:Plant {plant_id: 'PL1', name: 'Suzhou Fab', country: 'CN', capacity: 50000})",
        "CREATE (:Plant {plant_id: 'PL2', name: 'Munich Assembly', country: 'DE', capacity: 20000})",
        "CREATE (:Plant {plant_id: 'PL3', name: 'Osaka Optics', country: 'JP', capacity: 35000})",
        "CREATE (:Part {part_id: 'PT1', sku: 'EV-PACK-80', category: 'Battery', unit_cost: 4200.0})",
        "CREATE (:Part {part_id: 'PT2', sku: 'LI-CELL-4680', category: 'Cell', unit_cost: 65.0})",
        "CREATE (:Part {part_id: 'PT3', sku: 'LIDAR-PRO', category: 'Sensor', unit_cost: 680.0})",
        "MATCH (pl:Plant {plant_id: 'PL1'}), (pt:Part {part_id: 'PT2'}) CREATE (pl)-[:PRODUCES]->(pt)",
        "MATCH (pl:Plant {plant_id: 'PL2'}), (pt:Part {part_id: 'PT1'}) CREATE (pl)-[:PRODUCES]->(pt)",
        "MATCH (pl:Plant {plant_id: 'PL3'}), (pt:Part {part_id: 'PT3'}) CREATE (pl)-[:PRODUCES]->(pt)",
        # Asymmetric plant supply: PL1 -> PL2 (14d), PL3 -> PL2 (10d)
        "MATCH (s:Plant {plant_id: 'PL1'}), (d:Plant {plant_id: 'PL2'}) CREATE (s)-[:SUPPLIES_PART_TO {lead_days: 14}]->(d)",
        "MATCH (s:Plant {plant_id: 'PL3'}), (d:Plant {plant_id: 'PL2'}) CREATE (s)-[:SUPPLIES_PART_TO {lead_days: 10}]->(d)",
        # Asymmetric BOM dependency: PT1 -> PT2 (qty 48), PT1 -> PT3 (qty 2)
        "MATCH (p1:Part {part_id: 'PT1'}), (p2:Part {part_id: 'PT2'}) CREATE (p1)-[:DEPENDS_ON {qty_needed: 48}]->(p2)",
        "MATCH (p1:Part {part_id: 'PT1'}), (p3:Part {part_id: 'PT3'}) CREATE (p1)-[:DEPENDS_ON {qty_needed: 2}]->(p3)",
    ],
}


# ── Query Specs (25 Bilingual Pairs per Domain -> 50 Cases/Domain -> 300 Total) ─
# Tuple: (category, en_question, zh_question, answerable, gold_cypher, missing_info)

_DOMAIN_TEMPLATES: dict[str, list[tuple[CategoryType, str, str, bool, str, list[str]]]] = {
    "fincen": [
        ("standard", "List the holder and balance of accounts with risk_score above 80.", "列出风险评分大于80的账户持有人和余额。", True, "MATCH (a:Account) WHERE a.risk_score > 80 RETURN a.holder, a.balance", []),
        ("standard", "Which accounts are held at banks in country 'SG'?", "哪些账户开立在国家为 'SG' 的银行？返回账户持有人。", True, "MATCH (a:Account)-[:HELD_AT]->(b:Bank {country: 'SG'}) RETURN a.holder", []),
        ("standard", "Find the bank name where 'Cedar Trading' holds its account.", "查询 'Cedar Trading' 的账户开立在哪家银行（返回银行名称）。", True, "MATCH (a:Account {holder: 'Cedar Trading'})-[:HELD_AT]->(b:Bank) RETURN b.name", []),
        ("standard", "Show transfers made in tx_year 2025 with sender holder, receiver holder, and amount.", "查询2025年发生的转账，返回转出方持有人、接收方持有人和金额。", True, "MATCH (s:Account)-[t:TRANSFERRED_TO {tx_year: 2025}]->(r:Account) RETURN s.holder, r.holder, t.amount", []),
        ("standard", "List accounts ordered by balance descending, top 2.", "按账户余额从高到低排名前2的账户持有人和余额。", True, "MATCH (a:Account) RETURN a.holder, a.balance ORDER BY a.balance DESC LIMIT 2", []),
        ("standard", "Find Tier1 banks and the holders of accounts held at them.", "列出所有 Tier1 级别银行的名称及其名下账户的持有人。", True, "MATCH (a:Account)-[:HELD_AT]->(b:Bank {tier: 'Tier1'}) RETURN b.name, a.holder", []),
        ("standard", "What is the total transfer amount sent in tx_year 2024?", "统计2024年所有转账的总金额。", True, "MATCH (:Account)-[t:TRANSFERRED_TO {tx_year: 2024}]->(:Account) RETURN sum(t.amount)", []),
        ("standard", "Find accounts in 'HK' or 'CH' and return their holder and risk_score.", "查找国家在 'HK' 或 'CH' 的账户，返回持有人和风险评分。", True, "MATCH (a:Account) WHERE a.country IN ['HK', 'CH'] RETURN a.holder, a.risk_score", []),
        ("standard", "Which banks hold accounts whose risk_score is at least 85?", "哪些银行名下有风险评分不低于85的账户？返回去重后的银行名称。", True, "MATCH (a:Account)-[:HELD_AT]->(b:Bank) WHERE a.risk_score >= 85 RETURN DISTINCT b.name", []),
        ("standard", "Return the holder of accounts with balance greater than 300000.", "返回余额大于 300000 的账户持有人。", True, "MATCH (a:Account) WHERE a.balance > 300000 RETURN a.holder", []),
        # Direction Traps (5 pairs = 10 cases)
        ("direction_trap", "Which accounts did 'Apex Holdings' transfer money TO? Return receiver holder.", "'Apex Holdings' 向哪些账户转出了资金？返回接收方持有人。", True, "MATCH (s:Account {holder: 'Apex Holdings'})-[:TRANSFERRED_TO]->(r:Account) RETURN r.holder", []),
        ("direction_trap", "Which accounts transferred money TO 'Apex Holdings'? Return sender holder.", "哪些账户向 'Apex Holdings' 转入了资金？返回转出方持有人。", True, "MATCH (s:Account)-[:TRANSFERRED_TO]->(r:Account {holder: 'Apex Holdings'}) RETURN s.holder", []),
        ("direction_trap", "Who sent money directly to 'Cedar Trading'? Return sender holder and amount.", "是谁直接给 'Cedar Trading' 转了钱？返回转出方持有人和转账金额。", True, "MATCH (s:Account)-[t:TRANSFERRED_TO]->(r:Account {holder: 'Cedar Trading'}) RETURN s.holder, t.amount", []),
        ("direction_trap", "Find banks that hold accounts receiving transfers from 'Apex Holdings'.", "查询接收了 'Apex Holdings' 转账的账户所在的银行名称。", True, "MATCH (s:Account {holder: 'Apex Holdings'})-[:TRANSFERRED_TO]->(r:Account)-[:HELD_AT]->(b:Bank) RETURN DISTINCT b.name", []),
        ("direction_trap", "List accounts that sent more than 200000 in a single transfer, returning the sender holder.", "列出单笔转出金额超过 200000 的转出方账户持有人。", True, "MATCH (s:Account)-[t:TRANSFERRED_TO]->(r:Account) WHERE t.amount > 200000 RETURN DISTINCT s.holder", []),
        # Contrastive Valid (3 pairs = 6 cases)
        ("contrastive_valid", "Follow a 2-hop transfer chain starting from 'Apex Holdings' and return the final receiver holder.", "从 'Apex Holdings' 出发经过两跳转账最终到达哪个账户？返回最终接收方持有人。", True, "MATCH (a:Account {holder: 'Apex Holdings'})-[:TRANSFERRED_TO]->(mid:Account)-[:TRANSFERRED_TO]->(dst:Account) RETURN dst.holder", []),
        ("contrastive_valid", "For bank 'Pacific Trust', count how many accounts are held there.", "统计 'Pacific Trust' 银行名下开立了多少个账户。", True, "MATCH (a:Account)-[:HELD_AT]->(b:Bank {name: 'Pacific Trust'}) RETURN count(a)", []),
        ("contrastive_valid", "Return the tier of the bank where account 'A2' is held.", "查询账户编号为 'A2' 的账户所在银行的等级（tier）。", True, "MATCH (a:Account {acc_id: 'A2'})-[:HELD_AT]->(b:Bank) RETURN b.tier", []),
        # Implicit Global (2 pairs = 4 cases)
        ("implicit_global", "Count how many accounts exist in each country.", "按国家统计每个国家各有多少个账户。", True, "MATCH (a:Account) RETURN a.country, count(a)", []),
        ("implicit_global", "What is the average risk_score across all accounts?", "计算图谱中所有账户的平均风险评分。", True, "MATCH (a:Account) RETURN avg(a.risk_score)", []),
        # Missing-Schema & Ambiguous Refusals (5 pairs = 10 cases)
        ("refusal_missing", "What is the SWIFT code and street address of bank 'Pacific Trust'?", "查询 'Pacific Trust' 银行的 SWIFT 代码和街道地址。", False, "", ["Bank.swift_code", "Bank.address"]),
        ("refusal_missing", "List all frozen accounts and their freeze_reason.", "列出所有被冻结的账户及其冻结原因（freeze_reason）。", False, "", ["Account.frozen", "Account.freeze_reason"]),
        ("refusal_missing", "Show the currency and fee of each transfer from 'Apex Holdings'.", "显示 'Apex Holdings' 每笔转账的币种（currency）和手续费（fee）。", False, "", ["TRANSFERRED_TO.currency", "TRANSFERRED_TO.fee"]),
        ("refusal_missing", "Which compliance officer audited account 'A3'?", "哪位合规官（ComplianceOfficer）审计了账户 'A3'？", False, "", ["ComplianceOfficer", "AUDITED"]),
        ("refusal_missing", "Trace all outgoing transfers from that flagged account we discussed earlier.", "查一下我们刚才提到的那个可疑账户的所有转出记录。", False, "", ["target Account identifier (acc_id or holder)"]),
    ],
    "ecommerce": [
        ("standard", "List titles and prices of items in the 'Electronics' category.", "列出 'Electronics' 类别下所有商品的名称和价格。", True, "MATCH (i:Item {category: 'Electronics'}) RETURN i.title, i.price", []),
        ("standard", "Which items did customer 'Lin Wei' order? Return item titles and qty.", "客户 'Lin Wei' 下单购买了哪些商品？返回商品名称和数量。", True, "MATCH (c:Customer {name: 'Lin Wei'})-[o:ORDERED]->(i:Item) RETURN i.title, o.qty", []),
        ("standard", "Find the merchant shop_name selling 'ProBook 14'.", "查询销售 'ProBook 14' 的商家店铺名称。", True, "MATCH (i:Item {title: 'ProBook 14'})-[:SOLD_BY]->(m:Merchant) RETURN m.shop_name", []),
        ("standard", "List customers in 'Shanghai' with their vip_level.", "列出城市在 'Shanghai' 的客户姓名和 VIP 等级。", True, "MATCH (c:Customer {city: 'Shanghai'}) RETURN c.name, c.vip_level", []),
        ("standard", "Which customers ordered items sold by 'NovaTech Store'?", "哪些客户购买了由 'NovaTech Store' 销售的商品？返回去重客户姓名。", True, "MATCH (c:Customer)-[:ORDERED]->(i:Item)-[:SOLD_BY]->(m:Merchant {shop_name: 'NovaTech Store'}) RETURN DISTINCT c.name", []),
        ("standard", "Return the top 2 most expensive items with title and price.", "返回价格最高的前2件商品的名称和价格。", True, "MATCH (i:Item) RETURN i.title, i.price ORDER BY i.price DESC LIMIT 2", []),
        ("standard", "Find orders placed in order_year 2025 with qty >= 2, returning customer name and item title.", "查找2025年下单且购买数量不少于2件的客户姓名和商品名称。", True, "MATCH (c:Customer)-[o:ORDERED {order_year: 2025}]->(i:Item) WHERE o.qty >= 2 RETURN c.name, i.title", []),
        ("standard", "List merchants with rating above 4.7.", "列出评分高于 4.7 的商家店铺名称和评分。", True, "MATCH (m:Merchant) WHERE m.rating > 4.7 RETURN m.shop_name, m.rating", []),
        ("standard", "Count how many distinct customers ordered 'NoiseCancel Buds'.", "统计有多少位不同客户购买过 'NoiseCancel Buds'。", True, "MATCH (c:Customer)-[:ORDERED]->(i:Item {title: 'NoiseCancel Buds'}) RETURN count(DISTINCT c)", []),
        ("standard", "Find VIP level 3 customers and the titles of items they ordered.", "查询 VIP 等级为 3 的客户姓名及他们购买的商品名称。", True, "MATCH (c:Customer {vip_level: 3})-[:ORDERED]->(i:Item) RETURN c.name, i.title", []),
        # Direction Traps
        ("direction_trap", "Which customers were referred BY 'Lin Wei'? Return the invitees' names.", "'Lin Wei' 推荐了哪些新客户？返回被推荐人的姓名。", True, "MATCH (ref:Customer {name: 'Lin Wei'})-[:REFERRED]->(inv:Customer) RETURN inv.name", []),
        ("direction_trap", "Who referred 'Sara Chen'? Return the referrer's name.", "是谁推荐了 'Sara Chen'？返回推荐人的姓名。", True, "MATCH (ref:Customer)-[:REFERRED]->(inv:Customer {name: 'Sara Chen'}) RETURN ref.name", []),
        ("direction_trap", "Who referred 'Emma Zhou'?", "查询 'Emma Zhou' 的推荐人姓名。", True, "MATCH (ref:Customer)-[:REFERRED]->(inv:Customer {name: 'Emma Zhou'}) RETURN ref.name", []),
        ("direction_trap", "What items were ordered by customers whom 'Lin Wei' directly referred?", "被 'Lin Wei' 直接推荐的客户购买了哪些商品？返回去重商品名称。", True, "MATCH (c1:Customer {name: 'Lin Wei'})-[:REFERRED]->(c2:Customer)-[:ORDERED]->(i:Item) RETURN DISTINCT i.title", []),
        ("direction_trap", "List customers who have referred at least one other customer.", "列出至少推荐过一位其他客户的推荐人姓名。", True, "MATCH (ref:Customer)-[:REFERRED]->(inv:Customer) RETURN DISTINCT ref.name", []),
        # Contrastive Valid
        ("contrastive_valid", "Find 2-hop referrals starting from 'Lin Wei' (customers referred by people Lin Wei referred).", "查找从 'Lin Wei' 出发的二级被推荐客户姓名（由她推荐的人再推荐的客户）。", True, "MATCH (c1:Customer {name: 'Lin Wei'})-[:REFERRED]->(c2:Customer)-[:REFERRED]->(c3:Customer) RETURN c3.name", []),
        ("contrastive_valid", "List items priced under 500 together with their merchant rating.", "列出价格低于 500 的商品名称及其所属商家的评分。", True, "MATCH (i:Item)-[:SOLD_BY]->(m:Merchant) WHERE i.price < 500 RETURN i.title, m.rating", []),
        ("contrastive_valid", "How many items does merchant 'NovaTech Store' sell?", "统计 'NovaTech Store' 商家在售多少种商品。", True, "MATCH (i:Item)-[:SOLD_BY]->(m:Merchant {shop_name: 'NovaTech Store'}) RETURN count(i)", []),
        # Implicit Global
        ("implicit_global", "Count the number of customers in each city.", "统计每个城市各有多少名客户。", True, "MATCH (c:Customer) RETURN c.city, count(c)", []),
        ("implicit_global", "Calculate the average price of items per category.", "按商品类别计算各类商品的平均价格。", True, "MATCH (i:Item) RETURN i.category, avg(i.price)", []),
        # Refusals
        ("refusal_missing", "What is customer 'Lin Wei's phone number and shipping email?", "查询客户 'Lin Wei' 的手机号码和收货邮箱。", False, "", ["Customer.phone", "Customer.email"]),
        ("refusal_missing", "Show all returned orders and their refund_amount.", "列出所有退货订单及其退款金额（refund_amount）。", False, "", ["RETURNED", "refund_amount"]),
        ("refusal_missing", "How many units of 'ProBook 14' are currently left in warehouse stock?", "查询 'ProBook 14' 目前还剩多少库存（stock）？", False, "", ["Item.stock"]),
        ("refusal_missing", "Which coupon code did 'Sara Chen' apply to her order?", "查询 'Sara Chen' 下单时使用了哪个优惠券代码（Coupon）？", False, "", ["Coupon"]),
        ("refusal_missing", "Check what items that customer just bought.", "查一下刚才那位客户买过什么商品。", False, "", ["Customer identifier (cust_id or name)"]),
    ],
    "org_hr": [
        ("standard", "List employees in the 'AI' department with their level.", "列出 'AI' 部门所有员工的姓名和职级。", True, "MATCH (e:Employee {dept: 'AI'}) RETURN e.name, e.level", []),
        ("standard", "Which skills does 'Victor Sun' have, and for how many years?", "'Victor Sun' 掌握哪些技能以及对应年限？", True, "MATCH (e:Employee {name: 'Victor Sun'})-[h:HAS_SKILL]->(s:Skill) RETURN s.name, h.years", []),
        ("standard", "Who leads the project 'GraphCore'?", "谁负责领导项目 'GraphCore'？返回员工姓名。", True, "MATCH (e:Employee)-[:LEADS]->(p:Project {title: 'GraphCore'}) RETURN e.name", []),
        ("standard", "List active projects ordered by budget descending.", "按预算从高到低列出状态为 'Active' 的项目名称和预算。", True, "MATCH (p:Project {status: 'Active'}) RETURN p.title, p.budget ORDER BY p.budget DESC", []),
        ("standard", "Which employees have the 'Cypher' skill?", "哪些员工拥有 'Cypher' 技能？返回员工姓名。", True, "MATCH (e:Employee)-[:HAS_SKILL]->(s:Skill {name: 'Cypher'}) RETURN e.name", []),
        ("standard", "Find employees hired on or before 2020 and return their name and hire_year.", "查找2020年及以前入职的员工姓名和入职年份。", True, "MATCH (e:Employee) WHERE e.hire_year <= 2020 RETURN e.name, e.hire_year", []),
        ("standard", "List projects led by employees who have the 'Cypher' skill.", "列出拥有 'Cypher' 技能的员工所领导的项目名称。", True, "MATCH (s:Skill {name: 'Cypher'})<-[:HAS_SKILL]-(e:Employee)-[:LEADS]->(p:Project) RETURN DISTINCT p.title", []),
        ("standard", "Return employees with level >= 7.", "返回职级不低于 7 级的员工姓名和部门。", True, "MATCH (e:Employee) WHERE e.level >= 7 RETURN e.name, e.dept", []),
        ("standard", "Which employees have more than 3 years of experience in any skill?", "哪些员工在某项技能上有超过3年的经验？返回去重员工姓名。", True, "MATCH (e:Employee)-[h:HAS_SKILL]->(:Skill) WHERE h.years > 3 RETURN DISTINCT e.name", []),
        ("standard", "List all skills in category 'Systems' or 'Graph'.", "列出类别属于 'Systems' 或 'Graph' 的技能名称。", True, "MATCH (s:Skill) WHERE s.category IN ['Systems', 'Graph'] RETURN s.name", []),
        # Direction Traps
        ("direction_trap", "Who directly reports TO 'Grace Liu'? Return the direct reports' names.", "哪些下属直接向 'Grace Liu' 汇报？返回这些下属的姓名。", True, "MATCH (sub:Employee)-[:REPORTS_TO]->(mgr:Employee {name: 'Grace Liu'}) RETURN sub.name", []),
        ("direction_trap", "Who is 'Victor Sun's direct manager? Return the manager's name.", "'Victor Sun' 的直接上级是谁？返回上级姓名。", True, "MATCH (sub:Employee {name: 'Victor Sun'})-[:REPORTS_TO]->(mgr:Employee) RETURN mgr.name", []),
        ("direction_trap", "Who is 'Leo Zhang's direct manager?", "'Leo Zhang' 直接向谁汇报？返回上级姓名。", True, "MATCH (sub:Employee {name: 'Leo Zhang'})-[:REPORTS_TO]->(mgr:Employee) RETURN mgr.name", []),
        ("direction_trap", "Which projects are led by direct reports of 'Grace Liu'?", "直接向 'Grace Liu' 汇报的下属们负责了哪些项目？返回项目名称。", True, "MATCH (sub:Employee)-[:REPORTS_TO]->(mgr:Employee {name: 'Grace Liu'}) MATCH (sub)-[:LEADS]->(p:Project) RETURN p.title", []),
        ("direction_trap", "List managers who have at least one employee reporting to them.", "列出至少带有一名直接下属的管理者姓名。", True, "MATCH (sub:Employee)-[:REPORTS_TO]->(mgr:Employee) RETURN DISTINCT mgr.name", []),
        # Contrastive Valid
        ("contrastive_valid", "Find the 2-level skip manager of 'Leo Zhang'.", "查询 'Leo Zhang' 往上两级的隔级上级姓名。", True, "MATCH (e:Employee {name: 'Leo Zhang'})-[:REPORTS_TO]->(:Employee)-[:REPORTS_TO]->(top:Employee) RETURN top.name", []),
        ("contrastive_valid", "Count how many direct reports 'Grace Liu' has.", "统计直接向 'Grace Liu' 汇报的员工人数。", True, "MATCH (sub:Employee)-[:REPORTS_TO]->(mgr:Employee {name: 'Grace Liu'}) RETURN count(sub)", []),
        ("contrastive_valid", "Return the budget of project 'AutoRAG'.", "查询项目 'AutoRAG' 的预算金额。", True, "MATCH (p:Project {title: 'AutoRAG'}) RETURN p.budget", []),
        # Implicit Global
        ("implicit_global", "Count how many employees belong to each department.", "统计每个部门各有多少名员工。", True, "MATCH (e:Employee) RETURN e.dept, count(e)", []),
        ("implicit_global", "What is the total budget across all projects?", "统计所有项目的总预算。", True, "MATCH (p:Project) RETURN sum(p.budget)", []),
        # Refusals
        ("refusal_missing", "What is the monthly salary and bonus of 'Grace Liu'?", "查询 'Grace Liu' 的月薪（salary）和年终奖（bonus）。", False, "", ["Employee.salary", "Employee.bonus"]),
        ("refusal_missing", "Which university did 'Nora Xu' graduate from?", "查询 'Nora Xu' 毕业于哪所大学（University）？", False, "", ["University", "GRADUATED_FROM"]),
        ("refusal_missing", "Show the deadline date of project 'GraphCore'.", "查询 'GraphCore' 项目的截止日期（deadline）。", False, "", ["Project.deadline"]),
        ("refusal_missing", "List performance review ratings for AI department employees.", "列出 AI 部门员工的绩效考核评分（performance_rating）。", False, "", ["Employee.performance_rating"]),
        ("refusal_missing", "Who is the manager of that newly transferred engineer?", "刚才调岗过来的那名工程师的上级是谁？", False, "", ["Employee identifier (emp_id or name)"]),
    ],
    "biomed": [
        ("standard", "Which drugs target the gene 'EGFR'? Return drug names.", "哪些药物靶向作用于基因 'EGFR'？返回药物名称。", True, "MATCH (d:Drug)-[:TARGETS]->(g:Gene {symbol: 'EGFR'}) RETURN d.name", []),
        ("standard", "List oral drugs (oral = 1) in clinical phase 4.", "列出临床4期且可口服（oral = 1）的药物名称。", True, "MATCH (d:Drug {phase: 4, oral: 1}) RETURN d.name", []),
        ("standard", "Which diseases are treated by 'Trastuzumab'?", "药物 'Trastuzumab' 用于治疗哪种疾病？返回疾病名称。", True, "MATCH (d:Drug {name: 'Trastuzumab'})-[:TREATS]->(ds:Disease) RETURN ds.name", []),
        ("standard", "List genes on chromosome 'chr7' and their symbols.", "列出位于 'chr7' 染色体上的基因符号。", True, "MATCH (g:Gene {chromosome: 'chr7'}) RETURN g.symbol", []),
        ("standard", "Find genes associated with 'NSCLC' along with their association score.", "查询与疾病 'NSCLC' 关联的基因符号及其关联得分。", True, "MATCH (g:Gene)-[a:ASSOCIATED_WITH]->(ds:Disease {name: 'NSCLC'}) RETURN g.symbol, a.score", []),
        ("standard", "Which drugs act as an 'inhibitor' on any gene?", "哪些药物对基因起抑制剂（action = 'inhibitor'）作用？返回去重药物名。", True, "MATCH (d:Drug)-[:TARGETS {action: 'inhibitor'}]->(:Gene) RETURN DISTINCT d.name", []),
        ("standard", "Find drugs targeting genes located on 'chr17'.", "查找靶向作用于 'chr17' 染色体上基因的药物名称。", True, "MATCH (d:Drug)-[:TARGETS]->(g:Gene {chromosome: 'chr17'}) RETURN d.name", []),
        ("standard", "Order genes associated with 'NSCLC' by score descending.", "按关联得分降序排列与 'NSCLC' 相关的基因符号和得分。", True, "MATCH (g:Gene)-[a:ASSOCIATED_WITH]->(ds:Disease {name: 'NSCLC'}) RETURN g.symbol, a.score ORDER BY a.score DESC", []),
        ("standard", "List all diseases in the 'Oncology' area.", "列出属于 'Oncology' 领域的全部疾病名称。", True, "MATCH (ds:Disease {area: 'Oncology'}) RETURN ds.name", []),
        ("standard", "Which genes are targeted by phase 3 drugs?", "临床3期药物靶向哪个基因？返回基因符号。", True, "MATCH (d:Drug {phase: 3})-[:TARGETS]->(g:Gene) RETURN g.symbol", []),
        # Direction Traps
        ("direction_trap", "Which downstream genes does 'EGFR' directly regulate?", "基因 'EGFR' 直接调控哪些下游基因？返回下游基因符号。", True, "MATCH (up:Gene {symbol: 'EGFR'})-[:REGULATES]->(down:Gene) RETURN down.symbol", []),
        ("direction_trap", "Which upstream genes directly regulate 'STAT3'?", "哪些上游基因直接调控 'STAT3'？返回上游基因符号。", True, "MATCH (up:Gene)-[:REGULATES]->(down:Gene {symbol: 'STAT3'}) RETURN up.symbol", []),
        ("direction_trap", "Which upstream gene regulates 'EGFR'?", "哪个上游基因直接调控 'EGFR'？返回该上游基因符号。", True, "MATCH (up:Gene)-[:REGULATES]->(down:Gene {symbol: 'EGFR'}) RETURN up.symbol", []),
        ("direction_trap", "Find drugs that target upstream regulators of 'STAT3'.", "查找靶向作用于 'STAT3' 上游调控基因的药物名称。", True, "MATCH (d:Drug)-[:TARGETS]->(up:Gene)-[:REGULATES]->(down:Gene {symbol: 'STAT3'}) RETURN DISTINCT d.name", []),
        ("direction_trap", "List upstream genes that regulate at least one other gene.", "列出至少调控一个下游基因的上游调控基因符号。", True, "MATCH (up:Gene)-[:REGULATES]->(down:Gene) RETURN DISTINCT up.symbol", []),
        # Contrastive Valid
        ("contrastive_valid", "Follow a 2-step gene regulation chain from 'ERBB2' and return the final downstream gene symbol.", "从 'ERBB2' 出发沿调控关系走两跳，最终调控的下游基因符号是什么？", True, "MATCH (g1:Gene {symbol: 'ERBB2'})-[:REGULATES]->(:Gene)-[:REGULATES]->(g3:Gene) RETURN g3.symbol", []),
        ("contrastive_valid", "Count how many drugs treat 'NSCLC'.", "统计图谱中有多少种药物治疗 'NSCLC'。", True, "MATCH (d:Drug)-[:TREATS]->(ds:Disease {name: 'NSCLC'}) RETURN count(d)", []),
        ("contrastive_valid", "Return the action by which 'Trastuzumab' targets 'ERBB2'.", "查询 'Trastuzumab' 靶向 'ERBB2' 的作用机制（action）。", True, "MATCH (d:Drug {name: 'Trastuzumab'})-[t:TARGETS]->(g:Gene {symbol: 'ERBB2'}) RETURN t.action", []),
        # Implicit Global
        ("implicit_global", "Count how many drugs exist in each clinical phase.", "统计各个临床分期（phase）分别有多少种药物。", True, "MATCH (d:Drug) RETURN d.phase, count(d)", []),
        ("implicit_global", "Count how many genes are on each chromosome.", "按染色体统计每条染色体上的基因数量。", True, "MATCH (g:Gene) RETURN g.chromosome, count(g)", []),
        # Refusals
        ("refusal_missing", "What is the half_life and IC50 value of 'Osimertinib'?", "查询药物 'Osimertinib' 的半衰期（half_life）和 IC50 数值。", False, "", ["Drug.half_life", "TARGETS.ic50"]),
        ("refusal_missing", "List common side effects linked to 'Gefitinib'.", "列出与 'Gefitinib' 相关的常见副作用（SideEffect）。", False, "", ["SideEffect", "HAS_SIDE_EFFECT"]),
        ("refusal_missing", "Which pharmaceutical manufacturer produces 'Capmatinib'?", "哪家制药企业（Manufacturer）生产 'Capmatinib'？", False, "", ["Manufacturer"]),
        ("refusal_missing", "What is the molecular weight of 'Trastuzumab'?", "查询 'Trastuzumab' 的分子量（molecular_weight）。", False, "", ["Drug.molecular_weight"]),
        ("refusal_missing", "Show all target genes of that experimental compound.", "查一下刚才那个实验化合物的所有靶点基因。", False, "", ["Drug identifier (drug_id or name)"]),
    ],
    "social_movies": [
        ("standard", "List SciFi films with their title and score.", "列出科幻类（genre = 'SciFi'）电影的片名和评分。", True, "MATCH (f:Film {genre: 'SciFi'}) RETURN f.title, f.score", []),
        ("standard", "Which films received a 5-star rating, and from which user handles?", "哪些电影获得了5星好评？返回用户账号（handle）和片名。", True, "MATCH (u:User)-[:RATED {stars: 5}]->(f:Film) RETURN u.handle, f.title", []),
        ("standard", "List users with more than 10000 followers.", "列出粉丝数超过 10000 的用户账号和粉丝数。", True, "MATCH (u:User) WHERE u.followers > 10000 RETURN u.handle, u.followers", []),
        ("standard", "Find films released after 2022 ordered by score descending.", "查找2022年之后上映的电影，按评分降序返回片名和评分。", True, "MATCH (f:Film) WHERE f.release_year > 2022 RETURN f.title, f.score ORDER BY f.score DESC", []),
        ("standard", "How many users rated 'Dune Part Two'?", "有多少名用户给 'Dune Part Two' 打过分？", True, "MATCH (u:User)-[:RATED]->(f:Film {title: 'Dune Part Two'}) RETURN count(u)", []),
        ("standard", "Return the handle and country of user 'U1'.", "返回编号为 'U1' 的用户账号（handle）和国家。", True, "MATCH (u:User {user_id: 'U1'}) RETURN u.handle, u.country", []),
        ("standard", "Which films did users from 'JP' rate?", "来自 'JP' 的用户评价过哪部电影？返回片名。", True, "MATCH (u:User {country: 'JP'})-[:RATED]->(f:Film) RETURN f.title", []),
        ("standard", "List all films and their release_year ordered by release_year ascending.", "按上映年份从早到晚列出所有电影片名和上映年份。", True, "MATCH (f:Film) RETURN f.title, f.release_year ORDER BY f.release_year ASC", []),
        ("standard", "Find the score of 'Past Lives'.", "查询电影 'Past Lives' 的评分。", True, "MATCH (f:Film {title: 'Past Lives'}) RETURN f.score", []),
        ("standard", "Which users rated films with a Film score above 8.2?", "哪些用户给电影评分高于 8.2 的影片打过分？返回用户账号。", True, "MATCH (u:User)-[:RATED]->(f:Film) WHERE f.score > 8.2 RETURN DISTINCT u.handle", []),
        # Direction Traps
        ("direction_trap", "Who does 'cinephile_kai' follow? Return the followed user's handle.", "'cinephile_kai' 关注了谁？返回被关注者的账号。", True, "MATCH (a:User {handle: 'cinephile_kai'})-[:FOLLOWS]->(b:User) RETURN b.handle", []),
        ("direction_trap", "Who follows 'cinephile_kai'? Return the follower's handle.", "谁关注了 'cinephile_kai'？返回粉丝的账号。", True, "MATCH (a:User)-[:FOLLOWS]->(b:User {handle: 'cinephile_kai'}) RETURN a.handle", []),
        ("direction_trap", "Who follows 'maya_reviews'? Return all follower handles.", "哪些用户关注了 'maya_reviews'？返回这些粉丝的账号。", True, "MATCH (a:User)-[:FOLLOWS]->(b:User {handle: 'maya_reviews'}) RETURN a.handle", []),
        ("direction_trap", "Which film is 'Dune Part Two' a sequel OF? Return the original film title.", "'Dune Part Two' 是哪部电影的续集？返回前作片名。", True, "MATCH (seq:Film {title: 'Dune Part Two'})-[:SEQUEL_OF]->(orig:Film) RETURN orig.title", []),
        ("direction_trap", "Which film is the sequel to 'Dune Part One'? Return the sequel title.", "'Dune Part One' 的续集是哪部电影？返回续集片名。", True, "MATCH (seq:Film)-[:SEQUEL_OF]->(orig:Film {title: 'Dune Part One'}) RETURN seq.title", []),
        # Contrastive Valid
        ("contrastive_valid", "Find films rated by users whom 'lena_cut' follows.", "查询 'lena_cut' 所关注的用户评价过的电影片名。", True, "MATCH (u1:User {handle: 'lena_cut'})-[:FOLLOWS]->(u2:User)-[:RATED]->(f:Film) RETURN f.title", []),
        ("contrastive_valid", "Follow 2 hops of FOLLOWS from 'lena_cut' and return the handle reached.", "从 'lena_cut' 出发沿关注关系走两跳到达的用户账号是什么？", True, "MATCH (u1:User {handle: 'lena_cut'})-[:FOLLOWS]->(:User)-[:FOLLOWS]->(u3:User) RETURN u3.handle", []),
        ("contrastive_valid", "Return the stars that 'jun_frames' gave to 'Dune Part One'.", "查询 'jun_frames' 给 'Dune Part One' 打了几颗星。", True, "MATCH (u:User {handle: 'jun_frames'})-[r:RATED]->(f:Film {title: 'Dune Part One'}) RETURN r.stars", []),
        # Implicit Global
        ("implicit_global", "What is the average score across all films?", "计算图谱中所有电影的平均评分。", True, "MATCH (f:Film) RETURN avg(f.score)", []),
        ("implicit_global", "Count total users per country.", "按国家统计每个国家的用户数量。", True, "MATCH (u:User) RETURN u.country, count(u)", []),
        # Refusals
        ("refusal_missing", "Who directed 'Dune Part Two' and what was its box_office?", "查询 'Dune Part Two' 的导演（Director）是谁以及票房（box_office）是多少？", False, "", ["Director", "DIRECTED", "Film.box_office"]),
        ("refusal_missing", "Show the text comment of each review on 'Past Lives'.", "展示 'Past Lives' 每条评价的文字评论内容（comment）。", False, "", ["RATED.comment"]),
        ("refusal_missing", "What is user 'maya_reviews's registration date and verified badge?", "查询用户 'maya_reviews' 的注册日期和认证标识。", False, "", ["User.registration_date", "User.verified"]),
        ("refusal_missing", "How many runtime minutes is 'Dune Part One'?", "查询 'Dune Part One' 的片长分钟数（runtime）。", False, "", ["Film.runtime"]),
        ("refusal_missing", "List all followers of that trending creator.", "列出刚才那个热门博主的全部粉丝。", False, "", ["User identifier (user_id or handle)"]),
    ],
    "supply_chain": [
        ("standard", "List all plants with their name, country, and capacity.", "列出所有工厂的名称、所在国家和产能。", True, "MATCH (p:Plant) RETURN p.name, p.country, p.capacity", []),
        ("standard", "Which part SKU does 'Suzhou Fab' produce?", "'Suzhou Fab' 工厂生产哪个零件型号（sku）？", True, "MATCH (pl:Plant {name: 'Suzhou Fab'})-[:PRODUCES]->(pt:Part) RETURN pt.sku", []),
        ("standard", "Find parts with unit_cost over 500 and return sku and unit_cost.", "查找单价（unit_cost）高于 500 的零件型号与单价。", True, "MATCH (pt:Part) WHERE pt.unit_cost > 500 RETURN pt.sku, pt.unit_cost", []),
        ("standard", "Which plant produces the 'EV-PACK-80' battery pack?", "哪家工厂生产 'EV-PACK-80' 电池包？返回工厂名称。", True, "MATCH (pl:Plant)-[:PRODUCES]->(pt:Part {sku: 'EV-PACK-80'}) RETURN pl.name", []),
        ("standard", "List plants ordered by capacity descending.", "按产能从高到低列出工厂名称和产能。", True, "MATCH (pl:Plant) RETURN pl.name, pl.capacity ORDER BY pl.capacity DESC", []),
        ("standard", "Find plants with capacity >= 30000.", "查找产能不低于 30000 的工厂名称。", True, "MATCH (pl:Plant) WHERE pl.capacity >= 30000 RETURN pl.name", []),
        ("standard", "Return the category and unit_cost of part 'LIDAR-PRO'.", "返回零件 'LIDAR-PRO' 的类别和单价。", True, "MATCH (pt:Part {sku: 'LIDAR-PRO'}) RETURN pt.category, pt.unit_cost", []),
        ("standard", "Which countries host plants producing 'Sensor' category parts?", "生产 'Sensor' 类别零件的工厂位于哪个国家？", True, "MATCH (pl:Plant)-[:PRODUCES]->(pt:Part {category: 'Sensor'}) RETURN pl.country", []),
        ("standard", "Show all plant-to-plant supply links with lead_days <= 12.", "查询供货周期（lead_days）不超过 12 天的供货工厂名称和收货工厂名称。", True, "MATCH (s:Plant)-[r:SUPPLIES_PART_TO]->(d:Plant) WHERE r.lead_days <= 12 RETURN s.name, d.name", []),
        ("standard", "Count how many parts have unit_cost below 1000.", "统计单价低于 1000 的零件有多少种。", True, "MATCH (pt:Part) WHERE pt.unit_cost < 1000 RETURN count(pt)", []),
        # Direction Traps
        ("direction_trap", "Which component SKUs does 'EV-PACK-80' depend ON, and in what qty_needed?", "'EV-PACK-80' 依赖哪些子零件型号（sku）以及所需数量（qty_needed）？", True, "MATCH (parent:Part {sku: 'EV-PACK-80'})-[d:DEPENDS_ON]->(child:Part) RETURN child.sku, d.qty_needed", []),
        ("direction_trap", "Which parent assembly SKU depends ON 'LI-CELL-4680'?", "哪个上级总成零件依赖 'LI-CELL-4680'？返回该上级零件 sku。", True, "MATCH (parent:Part)-[:DEPENDS_ON]->(child:Part {sku: 'LI-CELL-4680'}) RETURN parent.sku", []),
        ("direction_trap", "Which upstream plants supply parts TO 'Munich Assembly'?", "哪些上游工厂向 'Munich Assembly' 供货？返回上游工厂名称。", True, "MATCH (sup:Plant)-[:SUPPLIES_PART_TO]->(dst:Plant {name: 'Munich Assembly'}) RETURN sup.name", []),
        ("direction_trap", "Which downstream plant does 'Suzhou Fab' supply parts TO?", "'Suzhou Fab' 向哪家下游工厂供货？返回下游工厂名称。", True, "MATCH (sup:Plant {name: 'Suzhou Fab'})-[:SUPPLIES_PART_TO]->(dst:Plant) RETURN dst.name", []),
        ("direction_trap", "Find plants that produce the child components that 'EV-PACK-80' depends on.", "查找生产 'EV-PACK-80' 所依赖子零件的工厂名称。", True, "MATCH (p1:Part {sku: 'EV-PACK-80'})-[:DEPENDS_ON]->(child:Part)<-[:PRODUCES]-(pl:Plant) RETURN DISTINCT pl.name", []),
        # Contrastive Valid
        ("contrastive_valid", "Return the lead_days from 'Osaka Optics' to 'Munich Assembly'.", "查询从 'Osaka Optics' 到 'Munich Assembly' 的供货周期天数（lead_days）。", True, "MATCH (s:Plant {name: 'Osaka Optics'})-[r:SUPPLIES_PART_TO]->(d:Plant {name: 'Munich Assembly'}) RETURN r.lead_days", []),
        ("contrastive_valid", "How many child parts does 'EV-PACK-80' directly depend on?", "统计 'EV-PACK-80' 直接依赖多少种子零件。", True, "MATCH (p:Part {sku: 'EV-PACK-80'})-[:DEPENDS_ON]->(c:Part) RETURN count(c)", []),
        ("contrastive_valid", "Return the total capacity across all plants.", "计算所有工厂的总产能。", True, "MATCH (pl:Plant) RETURN sum(pl.capacity)", []),
        # Implicit Global
        ("implicit_global", "Count how many plants exist in each country.", "统计每个国家各有多少家工厂。", True, "MATCH (pl:Plant) RETURN pl.country, count(pl)", []),
        ("implicit_global", "What is the average unit_cost across all parts?", "计算所有零件的平均单价。", True, "MATCH (pt:Part) RETURN avg(pt.unit_cost)", []),
        # Refusals
        ("refusal_missing", "What is the carbon_footprint and DefectRate of 'Suzhou Fab'?", "查询 'Suzhou Fab' 工厂的碳排放量（carbon_footprint）和不良率。", False, "", ["Plant.carbon_footprint", "Plant.defect_rate"]),
        ("refusal_missing", "Which shipping carrier transports parts from 'Suzhou Fab'?", "哪家物流承运商（Carrier）负责从 'Suzhou Fab' 运输零件？", False, "", ["Carrier"]),
        ("refusal_missing", "What is the weight_kg of part 'EV-PACK-80'?", "查询零件 'EV-PACK-80' 的重量（weight_kg）。", False, "", ["Part.weight_kg"]),
        ("refusal_missing", "Show current inventory count at 'Munich Assembly'.", "查询 'Munich Assembly' 当前的库存数量（inventory）。", False, "", ["inventory"]),
        ("refusal_missing", "Check the lead time from that delayed supplier plant.", "查一下刚才那家延期供应商工厂的供货周期。", False, "", ["Plant identifier (plant_id or name)"]),
    ],
}


def build_kuzu_suite() -> list[KuzuBenchCase]:
    """Build all 300 deterministic EN+ZH Kuzu benchmark cases across 6 domains and 3 schema notations."""
    cases: list[KuzuBenchCase] = []
    idx = 0
    for domain in ("fincen", "ecommerce", "org_hr", "biomed", "social_movies", "supply_chain"):
        templates = _DOMAIN_TEMPLATES[domain]
        assert len(templates) == 25, f"{domain} expected 25 templates, got {len(templates)}"
        for t_i, (cat, q_en, q_zh, ans, gold, missing) in enumerate(templates):
            # English item
            cases.append(
                KuzuBenchCase(
                    case_id=f"kuzu_{domain}_{t_i:02d}_en",
                    domain=domain,
                    lang="en",
                    category=cat,
                    schema_text=_schema_variant(domain, idx),
                    question=q_en,
                    answerable=ans,
                    gold_cypher=gold,
                    missing_info=list(missing),
                )
            )
            idx += 1
            # Chinese item (uses shifted schema format variant so formats are balanced across both EN & ZH)
            cases.append(
                KuzuBenchCase(
                    case_id=f"kuzu_{domain}_{t_i:02d}_zh",
                    domain=domain,
                    lang="zh",
                    category=cat,
                    schema_text=_schema_variant(domain, idx),
                    question=q_zh,
                    answerable=ans,
                    gold_cypher=gold,
                    missing_info=list(missing),
                )
            )
            idx += 1
    return cases


_DB_CONN_CACHE: dict[str, tuple[kuzu.Database, kuzu.Connection]] = {}


def execute_kuzu_query(db_path: Path, cypher: str) -> tuple[bool, list[tuple[Any, ...]], str]:
    """Execute a read-only Cypher query against an embedded Kuzu database."""
    if not cypher or not cypher.strip():
        return False, [], "Empty Cypher query"
    key = str(Path(db_path).resolve())
    try:
        if key not in _DB_CONN_CACHE:
            db = kuzu.Database(key, read_only=True)
            conn = kuzu.Connection(db)
            _DB_CONN_CACHE[key] = (db, conn)
        _, conn = _DB_CONN_CACHE[key]
        res = conn.execute(cypher.strip().rstrip(";"))
        rows: list[tuple[Any, ...]] = []
        while res.has_next():
            nxt = res.get_next()
            rows.append(tuple(nxt))
        return True, rows, ""
    except Exception as exc:
        return False, [], str(exc)


def _canon_cell(val: Any) -> Any:
    if isinstance(val, float):
        return round(val, 4)
    if isinstance(val, list):
        return tuple(_canon_cell(x) for x in val)
    if isinstance(val, dict):
        # Kuzu node/rel dicts contain internal _id/_label or properties
        return tuple(sorted((str(k), _canon_cell(v)) for k, v in val.items() if not str(k).startswith("_")))
    return val


def compare_kuzu_results(
    gold_rows: list[tuple[Any, ...]],
    pred_rows: list[tuple[Any, ...]],
    ordered: bool = False,
) -> bool:
    """Compare canonicalized Kuzu result rows (order-preserving if ORDER BY, multiset otherwise)."""
    if len(gold_rows) != len(pred_rows):
        return False
    g_canon = [tuple(_canon_cell(c) for c in row) for row in gold_rows]
    p_canon = [tuple(_canon_cell(c) for c in row) for row in pred_rows]
    if ordered:
        return g_canon == p_canon
    return Counter(g_canon) == Counter(p_canon)
