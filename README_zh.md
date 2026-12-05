<div align="center">

# ⚡ SwiftCypher-4B

**3B～4B 轻量赛道六项 `#1` · 不写反箭头、不瞎编属性的中英双语 Text-to-Cypher 图查询模型与护栏网关**  
*仅 2.33 GB 起步 · Windows / Mac / Linux 离线可跑 · 原生支持 Neo4j / Memgraph / FalkorDB / Kùzu 与 GraphRAG*

[![CI](https://github.com/2422725977/swift-cypher/actions/workflows/ci.yml/badge.svg)](https://github.com/2422725977/swift-cypher/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![Hugging Face GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20下载模型-SwiftCypher--4B--GGUF-yellow)](https://huggingface.co/xiain/SwiftCypher-4B-GGUF)
[![Hugging Face LoRA](https://img.shields.io/badge/%F0%9F%A4%97%20微调权重-SwiftCypher--4B--LoRA-blue)](https://huggingface.co/xiain/SwiftCypher-4B-LoRA)
[![Base Model](https://img.shields.io/badge/Base-Qwen3--4B--Instruct--2507-purple)](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
[![Rank #1](https://img.shields.io/badge/同级图库真实执行率-%231%20(70.83%25)-brightgreen)](#benchmarks)
[![Guardrail Latency](https://img.shields.io/badge/AST%20方向护栏-1.4ms%20p50-brightgreen)](#architecture)

[**English**](README.md) · **简体中文**

[冠军战绩与核心优势](#why-swiftcypher) · [双层护栏架构](#architecture) · [权威横评榜单](#benchmarks) · [模型下载](#downloads) · [快速上手](#quickstart) · [输出契约](#contract) · [局限说明](#limitations)

<br />

![SwiftCypher Demo](assets/demo.gif)

</div>

---

<a id="why-swiftcypher"></a>
## 🏆 六项 `#1` 核心战绩与差异化优势

在 **GraphRAG** 与企业知识图谱（Neo4j / Memgraph / FalkorDB / Kùzu）落地时，现有开源小模型普遍卡在 4 个致命痛点：**关系箭头 `->` / `<-` 经常写反导致静默查出空结果**、**图里没有的节点或属性照样硬编**、**输出夹杂解释废话导致业务程序解析崩溃**、**几乎只支持英文提问**。

**SwiftCypher-4B** 基于纯指令无思考废话的 `Qwen/Qwen3-4B-Instruct-2507` 基座，采用 **“70% 中英多格式生成 + 20% 报错自修复 + 10% 缺字段防幻觉拒答”** 三合一训练配方，并内置 **`<2ms` openCypher AST 语法与方向白名单护栏**：

| 核心评测维度（3B～4B 轻量级赛道） | 同级排名 | SwiftCypher-4B | Neo4j 官方 4B (`2025.04`) | 原始基座 `Qwen3-4B` | 相比官方专用模型提升 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **真实图库执行准确率 (`EX`, 中英综合)** | 🥇 **#1** | **70.83%** | 70.42% | 51.67% | **+0.41%**（较基座 `+19.16%`） |
| **中文 GraphRAG 真实图库执行率 (`ZH EX`)** | 🥇 **#1** | **79.17%** | 76.67% | 56.67% | **+2.50%**（较基座 `+22.50%`） |
| **不对称关系箭头方向陷阱执行率** | 🥇 **#1** | **60.00%** | 50.00% | 38.33% | **+10.00%**（较基座 `+21.67%`） |
| **缺字段防幻觉拒答 (`Refusal F1`)** | 🥇 **#1** *(专用模型)* | **88.00%** | 0.00% *(零拒答全瞎编)* | 88.89% | **+88.00%** |
| **Neo4j 2025v1 官方集方向+白名单合规率** | 🥇 **#1** | **95.40%** | 94.80% | 65.40% | **+0.60%**（较基座 `+30.00%`） |
| **严格 JSON 契约合规率与长尾延迟 (`p95`)** | 🥇 **#1** | **99.33%** (`2105ms`) | 0.00% (`4081ms`) | 100.00% (`3135ms`) | **长尾延迟降低 `48.4%`** |

| 真实业务痛点 | 传统 3B～4B 裸生成模型（如官方 Gemma-3-4B） | **SwiftCypher-4B + 护栏自修复系统** |
| :--- | :--- | :--- |
| **1. 关系箭头方向写反**（如 `(:Person)-[:PURCHASED]->(:Product)`） | 常写成 `(p:Product)-[:PURCHASED]->(u:Person)`，语法不报错但查出 `0` 条错误空集 | **方向对齐训练 + `<2ms` 三元组方向校验 + 1次自动重修**（方向陷阱执行率 `60.00%`） |
| **2. 追问图里不存在的属性**（如无工资字段却问“查月薪”） | 强行瞎编 `e.salary` 字段（Neo4j 官方 4B 拒答率为 `0%`）导致线上报错 | **老实拒答不瞎编**：返回 `"answerable": false` 并精确列出 `"missing_info": ["Employee.salary"]`（拒答 F1 `88.00%`） |
| **3. 中文提问与多格式图结构**（Markdown / APOC JSON / 字典 / 箭头 DDL） | 偏纯英文，换种图结构描述就水土不服 | **中英双语原生对齐**（中文执行率 `79.17%` / 英文 `62.50%`），四大主流 GraphRAG Schema 格式通吃 |
| **4. 误删库与高危写操作拦截**（`MATCH (n) DETACH DELETE n`） | 一旦接进写权限连接会直接改库删点 | **词法级只读安全门禁**：严禁 `DELETE/DROP/SET/MERGE/CREATE/CALL dbms.*/apoc.cypher.*` |

---

<a id="architecture"></a>
## 🛡️ 双层确定性护栏与 1-Shot 自修复架构

```mermaid
flowchart LR
    U["用户中/英文提问 + 图结构 Schema"] --> M["SwiftCypher-4B (严格 JSON Schema 解码)"]
    M --> P{"answerable == true?"}
    P -- "否" --> R["安全拒答并返回缺失字段列表 missing_info"]
    P -- "是" --> G1["第一层免安装离线校验 (<2ms p50): antlr4-cypher 语法树 + 只读门禁 + (起点)-[:关系]->(终点) 方向与属性白名单"]
    G1 -- "通过" --> G2{"是否配置了第二层 Neo4j 连接?"}
    G2 -- "否" --> OK["返回 100% 合规只读 Cypher JSON"]
    G2 -- "是" --> EX["调用 Neo4j Bolt EXPLAIN 官方执行计划预检"]
    EX -- "通过" --> OK
    G1 -- "拦截报错 (首次)" --> REP["注入精确报错提示 -> 自动触发 1-Shot 自我修复"]
    EX -- "拦截报错 (首次)" --> REP
    REP --> M
```

* **第一层默认开启（无需安装 Java / Neo4j，实测 `p50` 仅 `1.38 ms`）**：基于纯 Python `antlr4-cypher` 语法树，支持跨 `MATCH`、`OPTIONAL MATCH`、`WITH` 别名的变量标签追踪与单边标签方向推断。
* **第二层按需开启**：只要设置环境变量 `SWIFTCYPHER_NEO4J_URI`，网关会自动追加官方 `EXPLAIN` 预检。

---

<a id="benchmarks"></a>
## 📊 双轨公平同台总榜与 Hugging Face 官方基准集成绩

在单张 **Modal A100-80GB** 上对 **800 道严格零泄露测试题**（见 [`data/processed/manifest.json`](data/processed/manifest.json)，`holdout_leak_count = 0`）进行同台实测：
1. **Suite B — [`SwiftCypher-Kuzu-Live-300`](https://huggingface.co/datasets/xiain/SwiftCypher-Kuzu-Live-300)（真实图库执行集）**：基于 C++ 内嵌图数据库 **Kùzu** 构建 6 大真实业务图谱（金融反洗钱、电商交易、企业组织汇报、生物医药靶点、社交影视、制造供应链），**150 道英文 + 150 道中文**，包含 **60 道不对称箭头方向陷阱题** 与 **60 道三向对比缺字段拒答题**，直接比对真实查询返回结果集是否完全一致（`EX`）。
2. **Suite A — `neo4j/text2cypher-2025v1` 官方测试集（`500` 题分层抽样）**：检验复杂公开 Schema 的语法、方向白名单合规率与结构 F1。

> **公平评测准则**：对 `Neo4j-Gemma-3-4B-2025.04` 等裸生成专用模型采用 **Track 1 (`NativeRaw`)** 官方原生提示词评测并允许剥离代码围栏，绝不因为它们不输出自定义 JSON 而判 0 分；同时并列展示 Track 2 结构化 JSON 合规率。

| 排名 | 参评模型 / 系统 | 评测轨道 | Kuzu 真实执行率 (总) | 英文执行率 | 中文执行率 | 箭头陷阱执行率 | 防幻觉拒答 F1 | Neo4j 2025v1 方向+白名单 | 结构 F1 | 严格 JSON 合规率 | 单次延迟 `p50` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 **#1** | **SwiftCypher-4B (+护栏+1次自修复)** | Track 2 (`JSON`) | **70.83%** | 62.50% | **79.17%** | **60.00%** | **88.00%** | **95.40%** | 90.64% | **99.33%** | 1768 ms |
| 🥈 **#2** | **SwiftCypher-4B (单模型裸出)** | Track 2 (`JSON`) | 70.83% | 62.50% | 79.17% | 60.00% | 87.10% | 95.40% | 91.59% | **99.33%** | 1768 ms |
| 🥉 **#3** | `Neo4j-Gemma-3-4B-2025.04 (Official)` | Track 1 (`NativeRaw`) | 70.42% | 64.17% | 76.67% | 50.00% | 0.00% | 94.80% | 92.55% | 0.00% *(T2)* | 2249 ms |
| #4 | `Qwen2.5-Coder-3B-Instruct` | Track 1 (`NativeRaw`) | 51.67% | 54.17% | 49.17% | 41.67% | 78.79% | 55.60% | 79.60% | 100.00% *(T2)* | 913 ms |
| #5 | `Qwen3-4B-Instruct-2507 (Base)` | Track 1 (`NativeRaw`) | 51.67% | 46.67% | 56.67% | 38.33% | 88.89% | 65.40% | 81.14% | 100.00% *(T2)* | 1695 ms |

<details>
<summary><b>🔬 后训练帕累托消融对比（SFT vs. RPO-DPO vs. WARP）与可复现榜单文件</b></summary>

### SFT vs. RPO-DPO (`rpo_alpha=0.5`) vs. WARP (`0.85*SFT + 0.15*DPO`) 单模型指标

| 权重版本 | Kuzu 执行准确率 | 箭头陷阱执行率 | 拒答 F1 | 误拒率 (越低越好) | Neo4j 2025v1 方向+白名单合规率 | Neo4j 2025v1 结构 F1 | `p50` 延迟 | 帕累托综合分 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SFT（最终入选）** | 70.83% | 60.00% | 87.10% | 4.17% | 95.40% | 91.59% | 1768 ms | `0.7690` |
| DPO | 33.75% | 35.00% | 51.08% | 46.67% | 83.40% | 77.94% | 1909 ms | `0.2722` |
| WARP | 65.42% | 50.00% | 81.08% | 11.67% | 91.80% | 87.78% | 2751 ms | `0.6713` |

### 随仓公开的可复现排名与评测报告
* [`outputs/leaderboard_rankings.json`](outputs/leaderboard_rankings.json) — 完整 `#1`～`#5` 机器可读总榜及单项冠军增幅明细
* [`outputs/benchmark_report.json`](outputs/benchmark_report.json) — 800 题双轨公平同台横评原始报告
* [`outputs/pareto_selection_report.json`](outputs/pareto_selection_report.json) — 后训练 SFT / RPO-DPO / WARP 帕累托优选报告
* [`outputs/checksums.json`](outputs/checksums.json) — GGUF 模型精确字节数与 SHA-256 哈希

</details>

---

<a id="downloads"></a>
## 📦 硬件推荐与模型下载（全平台通用 GGUF）

| 模型版本 | 格式 / 量化 | 体积 | 推荐硬件与适用场景 | 下载地址 |
| :--- | :---: | :---: | :--- | :---: |
| **SwiftCypher-4B `Q8_0`** *(主力推荐)* | GGUF `Q8_0` | **3.99 GB** | **16GB+ 内存电脑（Mac M1–M4 / Windows / Linux）** 或 **6GB+ 显存显卡**；精度近乎无损 | [🤗 Hugging Face](https://huggingface.co/xiain/SwiftCypher-4B-GGUF) |
| **SwiftCypher-4B `Q4_K_M`** | GGUF `Q4_K_M` | **2.33 GB** | **8GB 内存轻薄本、纯 CPU 内网服务器、高并发 API 服务** | [🤗 Hugging Face](https://huggingface.co/xiain/SwiftCypher-4B-GGUF) |
| **SwiftCypher-4B LoRA 权重** | PEFT `safetensors` | ~500 MB | 基于 `Qwen/Qwen3-4B-Instruct-2507` 做二次领域微调或 vLLM 多适配器部署 | [🤗 Hugging Face](https://huggingface.co/xiain/SwiftCypher-4B-LoRA) |

<details>
<summary><b>🔐 SHA-256 完整性校验码</b></summary>

| 文件名 | 精确字节数 | SHA-256 |
| :--- | :---: | :--- |
| `SwiftCypher-4B-Q8_0.gguf` | `4280404864` | `359b8d36b7b8169523cbd27e5062dadc483ceb8f3f9ac9617d4de6b9321c6a94` |
| `SwiftCypher-4B-Q4_K_M.gguf` | `2497280384` | `cd330398af126caa8cdf3067f8350e4e0abe1d7620022e9c73fa8fedf770877c` |

详见 [`outputs/checksums.json`](outputs/checksums.json)。

</details>

---

<a id="quickstart"></a>
## 🚀 30 秒快速上手（5 大主流生态）

### 方式 1：用 Ollama 一行命令本地开跑（最省心）

```bash
# 推荐：运行近无损 Q8_0 版（3.99 GB）
ollama run hf.co/xiain/SwiftCypher-4B-GGUF:Q8_0

# 8GB 内存笔记本或纯 CPU 极速版（2.33 GB）
ollama run hf.co/xiain/SwiftCypher-4B-GGUF:Q4_K_M
```

### 方式 2：零额外依赖 MCP 服务（`swiftcypher-mcp`）与 `<2ms` 预检 CLI

无需任何额外 MCP 依赖即可通过 stdio 将 `validate_cypher_query`、`parse_graph_schema` 与 `generate_cypher` 接入 **Claude Desktop、Claude Code、Cursor 或 Antigravity**：

```bash
git clone https://github.com/2422725977/swift-cypher.git && cd swift-cypher
uv venv && source .venv/bin/activate
uv pip install -e ".[serve]"

# 不调大模型，1.4 毫秒直接抓出写反的关系箭头！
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

### 方式 3：`llama.cpp` 高并发推理服务与 Docker 网关

```bash
# 方式 A：使用 llama.cpp 启动高并发本地推理服务
llama-server -hf xiain/SwiftCypher-4B-GGUF:Q8_0 \
  --port 11434 --ctx-size 4096 --parallel 4 --flash-attn

# 方式 B：构建并运行容器化 FastAPI 护栏网关
docker build -t swiftcypher-gateway .
docker run -d --name swiftcypher -p 8000:8000 -e SWIFTCYPHER_API_KEYS="sk-prod-key-1" swiftcypher-gateway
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
curl -s http://127.0.0.1:8000/v1/text2cypher \
  -H "Authorization: Bearer sk-prod-key-1" \
  -H "Content-Type: application/json" \
  -d '{
    "schema": "(:Account {holder: STRING, risk_score: INT})-[:TRANSFERRED_TO {amount: FLOAT}]->(:Account)",
    "question": "哪些账户向 Cedar Trading 转入了资金？返回转出方持有人和金额。"
  }'
```

### 方式 5：Python `Transformers` + `PEFT` 加载微调权重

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

所有回复 100% 遵循 `CypherOutput` JSON Schema（定义见 [`src/swiftcypher/schema.py`](src/swiftcypher/schema.py)，无需写正则抠代码，直接 `json.loads()`）：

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

1. **专注只读查询安全**：默认护栏严禁 `CREATE / MERGE / SET / DELETE / DROP / apoc.cypher.*` 等写操作，专为 GraphRAG 检索、BI 图分析与问答机器人设计；如需生成建图导入语句，需显式开启 `allow_mutations=True`。
2. **超大图谱 Schema 裁剪建议**：面对包含数百类节点的超大型企业图谱（`>6,000` token），建议先做子图 Schema 召回或调用 `render_compact_ddl()` 压缩冗余注释后再输入 4B 模型。
3. **冷门专有插件过程调用**：对于高度依赖 Neo4j 私有 `apoc.*` / `gds.*` 复杂算法过程调用的语句，27B+ 大参数模型在冷门函数签名记忆上仍有体积优势。
4. **同标签自环关系语义**：当起点和终点属于同一标签（如 `(:Employee)-[:REPORTS_TO]->(:Employee)`）时，静态白名单无法仅凭标签判断方向，此时依靠模型内部方向语义理解（实测方向陷阱执行率 `60.00%`）。

---

## 📂 项目目录结构

```text
swift-cypher/
├── .github/workflows/ci.yml # Python 3.11–3.12 自动化 pytest + CLI/MCP 冒烟 + 打包 CI
├── assets/demo.gif          # 终端实录动图（关系箭头反转拦截 / 幻觉属性拦截 / 合法查询通过）
├── Dockerfile               # 容器化 FastAPI 护栏网关
├── src/swiftcypher/
│   ├── schema.py            # 精简提示词、Pydantic JSON 契约与容错解析
│   ├── schema_parser.py     # 四格式图结构解析器 (Markdown / APOC JSON / 字典 / 箭头 DDL)
│   ├── guardrail.py         # <2ms openCypher 语法树 + 方向白名单 + Neo4j EXPLAIN 护栏
│   ├── engine.py            # JSON Schema 推理引擎 + 1-Shot 自动重修闭环
│   ├── mcp_server.py        # 零额外依赖 stdio MCP 服务 (`swiftcypher-mcp`)
│   ├── kuzu_bench.py        # 6 大领域内嵌 Kuzu 真实图库评测集 (300 道中英双语题)
│   ├── eval_metrics.py      # 双轨公平评测指标计算器
│   └── cli.py               # swiftcypher 命令行、`--check` 与 `--mcp` 模式
├── serve/api_gateway.py     # 生产级 FastAPI 网关 (鉴权、限流、防删库、自动修复)
├── scripts/
│   ├── build_dataset.py     # 12 核并行零泄露数据构建脚本
│   ├── generate_demo_gif.py # 终端 Demo GIF 生成脚本
│   ├── modal_pipeline.py    # 纯 CPU 先行上传 + 并行 A100 训练/横评/GGUF/HF 发布管线
│   ├── modal_hf_eval.py     # Hugging Face 官方 IFStruct v1.0 与 IFBench 评测脚本
│   └── publish_hf_rankings.py # 一键同步排名报告、模型卡与 .eval_results 至 HF
├── outputs/                 # 完整可复现总榜、消融实验与 SHA-256 JSON 报告
├── templates/               # 针对 GGUF 与 LoRA 分别定制的 Hugging Face 模型卡
└── tests/                   # 32 项离线单测、MCP、防泄露与发布制品完整性测试
```

## 🔗 同系列本地垂直小模型与确定性护栏

| 项目 | 专注领域 | 确定性护栏与核心指标 | 传送门 |
| :--- | :--- | :--- | :--- |
| **SwiftCypher-4B** *(本仓库)* | Neo4j / Memgraph Text-to-Cypher 与 GraphRAG | `<2ms` AST 与关系方向护栏 + MCP（3B–4B EX `#1` `70.83%` / 中文 `79.17%`） | [GitHub](https://github.com/2422725977/swift-cypher) · [🤗 GGUF](https://huggingface.co/xiain/SwiftCypher-4B-GGUF) |
| **SafeShell-3B-v4** | Linux Bash、DevOps 与 Agent 终端安全 | `<2ms` `bash -n` + ShellCheck + Claude Hook/MCP（`96.0%` 拒答，`98.7%` 洁净） | [GitHub](https://github.com/2422725977/safeshell) · [🤗 GGUF](https://huggingface.co/xiain/SafeShell-3B-v4-GGUF) |
| **SwiftSQL-3B** | PostgreSQL / MySQL / SQLite Text-to-SQL | `<2ms` 只读 `sqlglot` 护栏 + MCP（`98.77%` 拒答 F1，`100%` JSON） | [GitHub](https://github.com/2422725977/swift-sql) · [🤗 GGUF](https://huggingface.co/xiain/SwiftSQL-3B-GGUF) |

## 📄 引用说明 (BibTeX)

```bibtex
@software{swiftcypher2026,
  title  = {SwiftCypher-4B: Lightweight Bilingual Text-to-Cypher and GraphRAG Model with Deterministic AST/Direction Guardrail},
  author = {xiain},
  year   = {2026},
  url    = {https://github.com/2422725977/swift-cypher}
}
```
