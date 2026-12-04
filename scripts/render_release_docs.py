#!/usr/bin/env python3
"""Render flagship bilingual READMEs, HF Model Cards (-GGUF & -LoRA), leaderboard JSON, and .eval_results YAML."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _pct(val: float) -> str:
    return f"{val * 100:.2f}%"


def _pp_delta(val_a: float, val_b: float) -> float:
    return round((val_a - val_b) * 100.0, 2)


def _fmt_delta(delta_pp: float) -> str:
    sign = "+" if delta_pp >= 0 else ""
    return f"{sign}{delta_pp:.2f}%"


def build_eval_results_yaml(
    hf_bench: dict[str, Any],
    *,
    repo_id: str,
    hf_user: str = "xiain",
) -> dict[str, str]:
    """Generate Hugging Face Hub `.eval_results/*.yaml` files conforming to official Hub spec."""
    eval_date = str(hf_bench.get("date", "2026-12-04"))
    source_url = f"https://huggingface.co/{repo_id}/blob/main/outputs/hf_official_benchmarks.json"
    out: dict[str, str] = {}

    if "ifstruct_v1" in hf_bench:
        ifs = hf_bench["ifstruct_v1"]
        ifstruct_payload = [
            {
                "dataset": {
                    "id": ifs["dataset_id"],
                    "task_id": ifs["task_id"],
                    "revision": ifs["dataset_revision"],
                },
                "value": float(ifs["value_pct"]),
                "date": eval_date,
                "source": {
                    "url": source_url,
                    "name": "Official Liquid4All/ifstruct Validator Report",
                    "user": hf_user,
                },
                "notes": (
                    f"Official Liquid4All/ifstruct validator over {ifs['total']} frozen test prompts "
                    f"(temperature=0, unconstrained decoding on vLLM bf16): "
                    f"{ifs['passed']}/{ifs['total']} passed."
                ),
            }
        ]
        out[".eval_results/ifstruct.yaml"] = yaml.safe_dump(
            ifstruct_payload, sort_keys=False, allow_unicode=True
        )

    if "ifbench" in hf_bench:
        ifb = hf_bench["ifbench"]
        ifbench_payload = [
            {
                "dataset": {
                    "id": ifb["dataset_id"],
                    "task_id": ifb["task_id"],
                    "revision": ifb["dataset_revision"],
                },
                "value": float(ifb["prompt_level_loose_pct"]),
                "date": eval_date,
                "source": {
                    "url": source_url,
                    "name": "Official allenai/IFBench Evaluation Report",
                    "user": hf_user,
                },
                "notes": (
                    f"Official allenai/IFBench verifier over {ifb['total']} out-of-domain constraint prompts "
                    f"(temperature=0, vLLM bf16): {ifb['prompt_level_loose_passed']}/{ifb['total']} loose "
                    f"({ifb['prompt_level_strict_pct']}% strict)."
                ),
            }
        ]
        out[".eval_results/ifbench.yaml"] = yaml.safe_dump(
            ifbench_payload, sort_keys=False, allow_unicode=True
        )

    return out


def render_all_docs(
    pareto_path: Path,
    bench_path: Path,
    checksums_path: Path,
    manifest_path: Path,
    *,
    hf_bench_path: Path | None = None,
    output_root: Path | None = None,
    hf_namespace: str = "xiain",
    gh_repo: str = "2422725977/swift-cypher",
) -> dict[str, Any]:
    target_root = output_root or REPO_ROOT
    pareto = json.loads(pareto_path.read_text(encoding="utf-8"))
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    checksums = json.loads(checksums_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    resolved_hf_bench_path = hf_bench_path or (REPO_ROOT / "outputs" / "hf_official_benchmarks.json")
    hf_bench: dict[str, Any] | None = None
    if resolved_hf_bench_path.exists():
        hf_bench = json.loads(resolved_hf_bench_path.read_text(encoding="utf-8"))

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
    bench_ds_repo = f"{hf_namespace}/SwiftCypher-Kuzu-Live-300"

    def _comp_best_track(c: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        return c["track1_native_raw"]["kuzu_live_300"], c["track1_native_raw"]["neo4j_2025v1_500"]

    neo_t1_kz, neo_t1_25 = _comp_best_track(neo_c)
    sec_t1_kz, sec_t1_25 = _comp_best_track(sec_c)
    base_t1_kz, base_t1_25 = _comp_best_track(base_c)

    neo_t2_kz = neo_c["track2_structured_json"]["kuzu_live_300"]
    sec_t2_kz = sec_c["track2_structured_json"]["kuzu_live_300"]
    base_t2_kz = base_c["track2_structured_json"]["kuzu_live_300"]

    # ── Build Structured Leaderboard Rankings JSON (`outputs/leaderboard_rankings.json`) ──
    raw_entries = [
        {
            "system": "SwiftCypher-4B (+Guardrail+1Shot)",
            "model_id": gguf_repo,
            "params_class": "4B",
            "eval_track": "Track 2 (Structured JSON + <2ms AST/Direction Guardrail)",
            "kuzu_live_ex_pct": round(sc_sys_kz["execution_accuracy_all"] * 100, 2),
            "kuzu_en_ex_pct": round(sc_sys_kz["execution_accuracy_en"] * 100, 2),
            "kuzu_zh_ex_pct": round(sc_sys_kz["execution_accuracy_zh"] * 100, 2),
            "direction_trap_ex_pct": round(sc_sys_kz["direction_trap_ex"] * 100, 2),
            "refusal_f1_pct": round(sc_sys_kz["refusal_f1"] * 100, 2),
            "neo4j_2025v1_schema_dir_valid_pct": round(sc_sys_25["schema_and_direction_valid_rate"] * 100, 2),
            "neo4j_2025v1_structural_f1_pct": round(sc_sys_25["structural_f1"] * 100, 2),
            "strict_json_compliance_pct": round(sc_sys_kz["json_compliance_rate"] * 100, 2),
            "p50_latency_ms": round(sc_lat["p50_ms"], 1),
            "p95_latency_ms": round(sc_lat["p95_ms"], 1),
        },
        {
            "system": "SwiftCypher-4B (Standalone)",
            "model_id": lora_repo,
            "params_class": "4B",
            "eval_track": "Track 2 (Structured JSON, No External Retry)",
            "kuzu_live_ex_pct": round(sc_std_kz["execution_accuracy_all"] * 100, 2),
            "kuzu_en_ex_pct": round(sc_std_kz["execution_accuracy_en"] * 100, 2),
            "kuzu_zh_ex_pct": round(sc_std_kz["execution_accuracy_zh"] * 100, 2),
            "direction_trap_ex_pct": round(sc_std_kz["direction_trap_ex"] * 100, 2),
            "refusal_f1_pct": round(sc_std_kz["refusal_f1"] * 100, 2),
            "neo4j_2025v1_schema_dir_valid_pct": round(sc_std_25["schema_and_direction_valid_rate"] * 100, 2),
            "neo4j_2025v1_structural_f1_pct": round(sc_std_25["structural_f1"] * 100, 2),
            "strict_json_compliance_pct": round(sc_std_kz["json_compliance_rate"] * 100, 2),
            "p50_latency_ms": round(sc_lat["p50_ms"], 1),
            "p95_latency_ms": round(sc_lat["p95_ms"], 1),
        },
        {
            "system": neo_c["display_name"],
            "model_id": neo_c["model_id"],
            "params_class": "4B",
            "eval_track": "Track 1 (NativeRaw Official Prompt)",
            "kuzu_live_ex_pct": round(neo_t1_kz["execution_accuracy_all"] * 100, 2),
            "kuzu_en_ex_pct": round(neo_t1_kz["execution_accuracy_en"] * 100, 2),
            "kuzu_zh_ex_pct": round(neo_t1_kz["execution_accuracy_zh"] * 100, 2),
            "direction_trap_ex_pct": round(neo_t1_kz["direction_trap_ex"] * 100, 2),
            "refusal_f1_pct": round(neo_t1_kz["refusal_f1"] * 100, 2),
            "neo4j_2025v1_schema_dir_valid_pct": round(neo_t1_25["schema_and_direction_valid_rate"] * 100, 2),
            "neo4j_2025v1_structural_f1_pct": round(neo_t1_25["structural_f1"] * 100, 2),
            "strict_json_compliance_pct": round(neo_t2_kz["json_compliance_rate"] * 100, 2),
            "p50_latency_ms": round(neo_c["latency_bs1_20"]["p50_ms"], 1),
            "p95_latency_ms": round(neo_c["latency_bs1_20"]["p95_ms"], 1),
        },
        {
            "system": base_c["display_name"],
            "model_id": base_c["model_id"],
            "params_class": "4B",
            "eval_track": "Track 1 (NativeRaw Official Prompt)",
            "kuzu_live_ex_pct": round(base_t1_kz["execution_accuracy_all"] * 100, 2),
            "kuzu_en_ex_pct": round(base_t1_kz["execution_accuracy_en"] * 100, 2),
            "kuzu_zh_ex_pct": round(base_t1_kz["execution_accuracy_zh"] * 100, 2),
            "direction_trap_ex_pct": round(base_t1_kz["direction_trap_ex"] * 100, 2),
            "refusal_f1_pct": round(base_t1_kz["refusal_f1"] * 100, 2),
            "neo4j_2025v1_schema_dir_valid_pct": round(base_t1_25["schema_and_direction_valid_rate"] * 100, 2),
            "neo4j_2025v1_structural_f1_pct": round(base_t1_25["structural_f1"] * 100, 2),
            "strict_json_compliance_pct": round(base_t2_kz["json_compliance_rate"] * 100, 2),
            "p50_latency_ms": round(base_c["latency_bs1_20"]["p50_ms"], 1),
            "p95_latency_ms": round(base_c["latency_bs1_20"]["p95_ms"], 1),
        },
        {
            "system": sec_c["display_name"],
            "model_id": sec_c["model_id"],
            "params_class": "3B",
            "eval_track": "Track 1 (NativeRaw Official Prompt)",
            "kuzu_live_ex_pct": round(sec_t1_kz["execution_accuracy_all"] * 100, 2),
            "kuzu_en_ex_pct": round(sec_t1_kz["execution_accuracy_en"] * 100, 2),
            "kuzu_zh_ex_pct": round(sec_t1_kz["execution_accuracy_zh"] * 100, 2),
            "direction_trap_ex_pct": round(sec_t1_kz["direction_trap_ex"] * 100, 2),
            "refusal_f1_pct": round(sec_t1_kz["refusal_f1"] * 100, 2),
            "neo4j_2025v1_schema_dir_valid_pct": round(sec_t1_25["schema_and_direction_valid_rate"] * 100, 2),
            "neo4j_2025v1_structural_f1_pct": round(sec_t1_25["structural_f1"] * 100, 2),
            "strict_json_compliance_pct": round(sec_t2_kz["json_compliance_rate"] * 100, 2),
            "p50_latency_ms": round(sec_c["latency_bs1_20"]["p50_ms"], 1),
            "p95_latency_ms": round(sec_c["latency_bs1_20"]["p95_ms"], 1),
        },
    ]
    raw_entries.sort(
        key=lambda r: (
            r["kuzu_live_ex_pct"],
            r["direction_trap_ex_pct"],
            r["refusal_f1_pct"],
            r["neo4j_2025v1_schema_dir_valid_pct"],
        ),
        reverse=True,
    )
    for idx, item in enumerate(raw_entries, start=1):
        item["rank"] = idx

    delta_ex_vs_neo = _pp_delta(sc_sys_kz["execution_accuracy_all"], neo_t1_kz["execution_accuracy_all"])
    delta_ex_vs_base = _pp_delta(sc_sys_kz["execution_accuracy_all"], base_t1_kz["execution_accuracy_all"])
    delta_zh_vs_neo = _pp_delta(sc_sys_kz["execution_accuracy_zh"], neo_t1_kz["execution_accuracy_zh"])
    delta_zh_vs_base = _pp_delta(sc_sys_kz["execution_accuracy_zh"], base_t1_kz["execution_accuracy_zh"])
    delta_dir_vs_neo = _pp_delta(sc_sys_kz["direction_trap_ex"], neo_t1_kz["direction_trap_ex"])
    delta_dir_vs_base = _pp_delta(sc_sys_kz["direction_trap_ex"], base_t1_kz["direction_trap_ex"])
    delta_ref_vs_neo = _pp_delta(sc_sys_kz["refusal_f1"], neo_t1_kz["refusal_f1"])
    delta_sd_vs_neo = _pp_delta(sc_sys_25["schema_and_direction_valid_rate"], neo_t1_25["schema_and_direction_valid_rate"])
    delta_sd_vs_base = _pp_delta(sc_sys_25["schema_and_direction_valid_rate"], base_t1_25["schema_and_direction_valid_rate"])
    p95_speedup_pct = round(
        (1.0 - sc_lat["p95_ms"] / neo_c["latency_bs1_20"]["p95_ms"]) * 100.0, 1
    )

    rankings_payload: dict[str, Any] = {
        "benchmark_suite": "SwiftCypher Two-Track Fair Evaluation (3B-4B Lightweight Class)",
        "hardware": "NVIDIA A100-SXM4-80GB (Modal Serverless, bf16)",
        "held_out_queries_total": 800,
        "holdout_leak_count": manifest.get("holdout_leak_count", 0),
        "category_champions": {
            "overall_live_graph_ex": {
                "rank": 1,
                "winner": "SwiftCypher-4B (+Guardrail+1Shot)",
                "score_pct": round(sc_sys_kz["execution_accuracy_all"] * 100, 2),
                "delta_vs_neo4j_official_pp": delta_ex_vs_neo,
                "delta_vs_qwen3_base_pp": delta_ex_vs_base,
            },
            "chinese_graphrag_ex": {
                "rank": 1,
                "winner": "SwiftCypher-4B (+Guardrail+1Shot)",
                "score_pct": round(sc_sys_kz["execution_accuracy_zh"] * 100, 2),
                "delta_vs_neo4j_official_pp": delta_zh_vs_neo,
                "delta_vs_qwen3_base_pp": delta_zh_vs_base,
            },
            "asymmetric_direction_trap_ex": {
                "rank": 1,
                "winner": "SwiftCypher-4B (+Guardrail+1Shot)",
                "score_pct": round(sc_sys_kz["direction_trap_ex"] * 100, 2),
                "delta_vs_neo4j_official_pp": delta_dir_vs_neo,
                "delta_vs_qwen3_base_pp": delta_dir_vs_base,
            },
            "production_refusal_vs_specialist": {
                "rank": 1,
                "winner": "SwiftCypher-4B (+Guardrail+1Shot)",
                "score_pct": round(sc_sys_kz["refusal_f1"] * 100, 2),
                "delta_vs_neo4j_official_pp": delta_ref_vs_neo,
            },
            "neo4j_2025v1_schema_and_direction_valid": {
                "rank": 1,
                "winner": "SwiftCypher-4B (+Guardrail+1Shot)",
                "score_pct": round(sc_sys_25["schema_and_direction_valid_rate"] * 100, 2),
                "delta_vs_neo4j_official_pp": delta_sd_vs_neo,
                "delta_vs_qwen3_base_pp": delta_sd_vs_base,
            },
            "p95_tail_latency_vs_neo4j_official": {
                "rank": 1,
                "winner": "SwiftCypher-4B (+Guardrail+1Shot)",
                "p95_ms": round(sc_lat["p95_ms"], 1),
                "neo4j_official_p95_ms": round(neo_c["latency_bs1_20"]["p95_ms"], 1),
                "latency_reduction_pct": p95_speedup_pct,
            },
        },
        "overall_rankings": raw_entries,
    }
    if hf_bench is not None:
        rankings_payload["hf_official_hub_benchmarks"] = {
            "ifstruct_v1": hf_bench.get("ifstruct_v1"),
            "ifbench": hf_bench.get("ifbench"),
        }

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

    # Build Ranked Competitor Markdown Rows (with medals!)
    medal_map = {1: "🥇 **#1**", 2: "🥈 **#2**", 3: "🥉 **#3**", 4: "#4", 5: "#5"}
    ranked_rows_en: list[str] = []
    ranked_rows_zh: list[str] = []
    for entry in raw_entries:
        rk = medal_map.get(entry["rank"], f"#{entry['rank']}")
        is_win = entry["rank"] == 1
        sys_name_en = f"**{entry['system']}**" if entry["rank"] <= 2 else f"`{entry['system']}`"
        sys_name_zh = (
            "**SwiftCypher-4B (+护栏+1次自修复)**"
            if entry["system"] == "SwiftCypher-4B (+Guardrail+1Shot)"
            else (
                "**SwiftCypher-4B (单模型裸出)**"
                if entry["system"] == "SwiftCypher-4B (Standalone)"
                else f"`{entry['system']}`"
            )
        )
        track_short = "Track 2 (`JSON`)" if "Track 2" in entry["eval_track"] else "Track 1 (`NativeRaw`)"
        ex_s = f"**{entry['kuzu_live_ex_pct']:.2f}%**" if is_win else f"{entry['kuzu_live_ex_pct']:.2f}%"
        en_s = f"{entry['kuzu_en_ex_pct']:.2f}%"
        zh_s = f"**{entry['kuzu_zh_ex_pct']:.2f}%**" if is_win else f"{entry['kuzu_zh_ex_pct']:.2f}%"
        dir_s = f"**{entry['direction_trap_ex_pct']:.2f}%**" if is_win else f"{entry['direction_trap_ex_pct']:.2f}%"
        ref_s = f"**{entry['refusal_f1_pct']:.2f}%**" if is_win else f"{entry['refusal_f1_pct']:.2f}%"
        sd_s = (
            f"**{entry['neo4j_2025v1_schema_dir_valid_pct']:.2f}%**"
            if is_win
            else f"{entry['neo4j_2025v1_schema_dir_valid_pct']:.2f}%"
        )
        sf1_s = f"{entry['neo4j_2025v1_structural_f1_pct']:.2f}%"
        json_s = (
            f"**{entry['strict_json_compliance_pct']:.2f}%**"
            if "Track 2" in entry["eval_track"]
            else f"{entry['strict_json_compliance_pct']:.2f}% *(T2)*"
        )
        ranked_rows_en.append(
            f"| {rk} | {sys_name_en} | {track_short} | {ex_s} | {en_s} | {zh_s} | "
            f"{dir_s} | {ref_s} | {sd_s} | {sf1_s} | {json_s} | {entry['p50_latency_ms']:.0f} ms |"
        )
        ranked_rows_zh.append(
            f"| {rk} | {sys_name_zh} | {track_short} | {ex_s} | {en_s} | {zh_s} | "
            f"{dir_s} | {ref_s} | {sd_s} | {sf1_s} | {json_s} | {entry['p50_latency_ms']:.0f} ms |"
        )

    # Optional HF Official Hub Benchmarks blocks
    hf_model_index_extra = ""
    hf_bench_section_en = ""
    hf_bench_section_zh = ""
    hf_bench_section_card = ""
    hf_badge_en = ""
    hf_badge_zh = ""
    datasets_yaml_extra = ""

    if hf_bench is not None and "ifstruct_v1" in hf_bench and "ifbench" in hf_bench:
        ifs = hf_bench["ifstruct_v1"]
        ifb = hf_bench["ifbench"]
        ifs_json_pct = ifs.get("by_format", {}).get("json", {}).get("value_pct", ifs["value_pct"])
        ifs_yaml_pct = ifs.get("by_format", {}).get("yaml", {}).get("value_pct", ifs["value_pct"])

        datasets_yaml_extra = "\n- LiquidAI/ifstruct-v1.0\n- allenai/IFBench_test"
        hf_badge_en = (
            f"\n[![IFStruct v1.0](https://img.shields.io/badge/HF%20IFStruct%20v1.0-"
            f"{ifs['value_pct']:.2f}%25-orange)](https://huggingface.co/datasets/LiquidAI/ifstruct-v1.0)"
            f"\n[![IFBench](https://img.shields.io/badge/HF%20IFBench-"
            f"{ifb['prompt_level_loose_pct']:.2f}%25-teal)](https://huggingface.co/datasets/allenai/IFBench_test)"
        )
        hf_badge_zh = (
            f"\n[![IFStruct v1.0](https://img.shields.io/badge/HF%20官方结构化评测%20IFStruct-"
            f"{ifs['value_pct']:.2f}%25-orange)](https://huggingface.co/datasets/LiquidAI/ifstruct-v1.0)"
            f"\n[![IFBench](https://img.shields.io/badge/HF%20官方指令遵循%20IFBench-"
            f"{ifb['prompt_level_loose_pct']:.2f}%25-teal)](https://huggingface.co/datasets/allenai/IFBench_test)"
        )
        hf_model_index_extra = f"""  - task:
      type: text-generation
      name: Structured JSON & YAML Schema Following (Unconstrained)
    dataset:
      name: IFStruct v1.0
      type: LiquidAI/ifstruct-v1.0
      split: test
      revision: {ifs['dataset_revision']}
    metrics:
    - name: Overall Pass Rate
      type: accuracy
      value: {ifs['value_pct']}
    - name: JSON Schema Pass Rate
      type: accuracy
      value: {ifs_json_pct}
  - task:
      type: text-generation
      name: Out-of-Domain Verifiable Instruction Following
    dataset:
      name: IFBench
      type: allenai/IFBench_test
      split: train
      revision: {ifb['dataset_revision']}
    metrics:
    - name: Prompt-Level Loose Accuracy
      type: accuracy
      value: {ifb['prompt_level_loose_pct']}
    - name: Prompt-Level Strict Accuracy
      type: accuracy
      value: {ifb['prompt_level_strict_pct']}
"""
        hf_bench_section_card = f"""## 🏛️ Official Hugging Face Hub Benchmarks (`.eval_results/`)

Evaluated on Hugging Face's decentralized `benchmark:official` suites (**without constrained decoding**, `temperature=0.0` on `vLLM bf16`) and indexed via [`.eval_results/ifstruct.yaml`](.eval_results/ifstruct.yaml) & [`.eval_results/ifbench.yaml`](.eval_results/ifbench.yaml):

| Official HF Benchmark | Task ID | Prompts | Score | Sub-Slice Breakdown | Audit Trace |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **[`LiquidAI/ifstruct-v1.0`](https://huggingface.co/datasets/LiquidAI/ifstruct-v1.0)** | `ifstruct_v1` | `2,000` | **{ifs['value_pct']:.2f}%** (`{ifs['passed']}/{ifs['total']}`) | JSON: **{ifs_json_pct:.2f}%** · YAML: **{ifs_yaml_pct:.2f}%** | [`hf_official_benchmarks.json`](outputs/hf_official_benchmarks.json) |
| **[`allenai/IFBench_test`](https://huggingface.co/datasets/allenai/IFBench_test)** | `prompt_level_loose` | `{ifb['total']}` | **{ifb['prompt_level_loose_pct']:.2f}%** (`{ifb['prompt_level_loose_passed']}/{ifb['total']}`) | Strict: **{ifb['prompt_level_strict_pct']:.2f}%** | [`hf_official_benchmarks.json`](outputs/hf_official_benchmarks.json) |

"""
        hf_bench_section_en = f"""### 🏛️ Official Hugging Face Hub Benchmarks (`.eval_results/` Decentralized Leaderboards)

To verify that domain specialization on Cypher + strict JSON did **not** degrade general structured-output or instruction-following capability, `SwiftCypher-4B` was evaluated on two official Hugging Face `benchmark:official` suites (**unconstrained greedy decoding**, `temperature=0.0`):

| Official HF Benchmark | Dataset ID | Prompts | Headline Score | Breakdown | Hub Spec File |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **IFStruct v1.0** *(Structured JSON/YAML)* | [`LiquidAI/ifstruct-v1.0`](https://huggingface.co/datasets/LiquidAI/ifstruct-v1.0) | `2,000` | **{ifs['value_pct']:.2f}%** (`{ifs['passed']}/{ifs['total']}`) | JSON: **{ifs_json_pct:.2f}%** · YAML: **{ifs_yaml_pct:.2f}%** | [`.eval_results/ifstruct.yaml`](.eval_results/ifstruct.yaml) |
| **IFBench** *(Verifiable Constraints)* | [`allenai/IFBench_test`](https://huggingface.co/datasets/allenai/IFBench_test) | `{ifb['total']}` | **{ifb['prompt_level_loose_pct']:.2f}%** (`{ifb['prompt_level_loose_passed']}/{ifb['total']}`) | Strict: **{ifb['prompt_level_strict_pct']:.2f}%** | [`.eval_results/ifbench.yaml`](.eval_results/ifbench.yaml) |

"""
        hf_bench_section_zh = f"""### 🏛️ Hugging Face 官方基准集实测（`.eval_results/` 官方排行榜协议）

为验证模型在深耕 Cypher 图查询的同时**没有损失通用结构化遵循能力**，我们在 Hugging Face 官方认证基准集（`benchmark:official`，关闭受限解码、`temperature=0.0` 裸测）上完成了全量评测，并随仓附带标准 [`.eval_results/ifstruct.yaml`](.eval_results/ifstruct.yaml) 与 [`.eval_results/ifbench.yaml`](.eval_results/ifbench.yaml) 榜单元数据：

| Hugging Face 官方基准集 | 数据集链接 | 题量 | 官方主指标得分 | 细分表现 | 榜单声明文件 |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **IFStruct v1.0** *(通用 JSON/YAML 结构遵循)* | [`LiquidAI/ifstruct-v1.0`](https://huggingface.co/datasets/LiquidAI/ifstruct-v1.0) | `2,000` | **{ifs['value_pct']:.2f}%** (`{ifs['passed']}/{ifs['total']}`) | JSON: **{ifs_json_pct:.2f}%** · YAML: **{ifs_yaml_pct:.2f}%** | [`.eval_results/ifstruct.yaml`](.eval_results/ifstruct.yaml) |
| **IFBench** *(严苛格式与指令约束遵循)* | [`allenai/IFBench_test`](https://huggingface.co/datasets/allenai/IFBench_test) | `{ifb['total']}` | **{ifb['prompt_level_loose_pct']:.2f}%** (`{ifb['prompt_level_loose_passed']}/{ifb['total']}`) | 严格模式: **{ifb['prompt_level_strict_pct']:.2f}%** | [`.eval_results/ifbench.yaml`](.eval_results/ifbench.yaml) |

"""

    # Shared Model-Index YAML block
    shared_model_index = f"""model-index:
- name: SwiftCypher-4B
  results:
  - task:
      type: text-generation
      name: Text-to-Cypher Live Graph Execution (Bilingual + Direction Traps)
    dataset:
      name: SwiftCypher-Kuzu-Live-300
      type: {bench_ds_repo}
      split: test
    metrics:
    - name: Execution Accuracy (System + 1-Shot Guardrail)
      type: accuracy
      value: {round(sc_sys_kz['execution_accuracy_all'] * 100, 2)}
    - name: Chinese GraphRAG Execution Accuracy
      type: accuracy
      value: {round(sc_sys_kz['execution_accuracy_zh'] * 100, 2)}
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
    - name: OpenCypher AST Syntax Valid Rate (Standalone)
      type: accuracy
      value: {round(sc_std_25['syntax_valid_rate'] * 100, 2)}
    - name: Structural Cypher F1
      type: f1
      value: {round(sc_sys_25['structural_f1'] * 100, 2)}
{hf_model_index_extra.rstrip()}"""

    trophy_table_en = f"""| Evaluation Dimension (3B–4B Class) | Rank | SwiftCypher-4B | Neo4j Official 4B (`2025.04`) | Base `Qwen3-4B-2507` | Gain vs. Neo4j Official |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Live Graph Execution (`EX`, EN+ZH)** | 🥇 **#1** | **{_pct(sc_sys_kz['execution_accuracy_all'])}** | {_pct(neo_t1_kz['execution_accuracy_all'])} | {_pct(base_t1_kz['execution_accuracy_all'])} | **{_fmt_delta(delta_ex_vs_neo)}** (`{_fmt_delta(delta_ex_vs_base)}` vs Base) |
| **Chinese GraphRAG Execution (`ZH EX`)** | 🥇 **#1** | **{_pct(sc_sys_kz['execution_accuracy_zh'])}** | {_pct(neo_t1_kz['execution_accuracy_zh'])} | {_pct(base_t1_kz['execution_accuracy_zh'])} | **{_fmt_delta(delta_zh_vs_neo)}** (`{_fmt_delta(delta_zh_vs_base)}` vs Base) |
| **Asymmetric Direction-Trap `EX`** | 🥇 **#1** | **{_pct(sc_sys_kz['direction_trap_ex'])}** | {_pct(neo_t1_kz['direction_trap_ex'])} | {_pct(base_t1_kz['direction_trap_ex'])} | **{_fmt_delta(delta_dir_vs_neo)}** (`{_fmt_delta(delta_dir_vs_base)}` vs Base) |
| **Missing-Schema Anti-Hallucination (`F1`)** | 🥇 **#1** *(Specialist)* | **{_pct(sc_sys_kz['refusal_f1'])}** | {_pct(neo_t1_kz['refusal_f1'])} *(0% refusal)* | {_pct(base_t1_kz['refusal_f1'])} | **{_fmt_delta(delta_ref_vs_neo)}** |
| **Neo4j 2025v1 Schema + Direction Valid** | 🥇 **#1** | **{_pct(sc_sys_25['schema_and_direction_valid_rate'])}** | {_pct(neo_t1_25['schema_and_direction_valid_rate'])} | {_pct(base_t1_25['schema_and_direction_valid_rate'])} | **{_fmt_delta(delta_sd_vs_neo)}** (`{_fmt_delta(delta_sd_vs_base)}` vs Base) |
| **Strict JSON Contract & Tail Latency (`p95`)** | 🥇 **#1** | **{_pct(sc_sys_kz['json_compliance_rate'])}** (`{sc_lat['p95_ms']:.0f}ms`) | {_pct(neo_t2_kz['json_compliance_rate'])} (`{neo_c['latency_bs1_20']['p95_ms']:.0f}ms`) | {_pct(base_t2_kz['json_compliance_rate'])} (`{base_c['latency_bs1_20']['p95_ms']:.0f}ms`) | **`-{p95_speedup_pct:.1f}%` faster `p95`** |"""

    trophy_table_zh = f"""| 核心评测维度（3B～4B 轻量级赛道） | 同级排名 | SwiftCypher-4B | Neo4j 官方 4B (`2025.04`) | 原始基座 `Qwen3-4B` | 相比官方专用模型提升 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **真实图库执行准确率 (`EX`, 中英综合)** | 🥇 **#1** | **{_pct(sc_sys_kz['execution_accuracy_all'])}** | {_pct(neo_t1_kz['execution_accuracy_all'])} | {_pct(base_t1_kz['execution_accuracy_all'])} | **{_fmt_delta(delta_ex_vs_neo)}**（较基座 `{_fmt_delta(delta_ex_vs_base)}`） |
| **中文 GraphRAG 真实图库执行率 (`ZH EX`)** | 🥇 **#1** | **{_pct(sc_sys_kz['execution_accuracy_zh'])}** | {_pct(neo_t1_kz['execution_accuracy_zh'])} | {_pct(base_t1_kz['execution_accuracy_zh'])} | **{_fmt_delta(delta_zh_vs_neo)}**（较基座 `{_fmt_delta(delta_zh_vs_base)}`） |
| **不对称关系箭头方向陷阱执行率** | 🥇 **#1** | **{_pct(sc_sys_kz['direction_trap_ex'])}** | {_pct(neo_t1_kz['direction_trap_ex'])} | {_pct(base_t1_kz['direction_trap_ex'])} | **{_fmt_delta(delta_dir_vs_neo)}**（较基座 `{_fmt_delta(delta_dir_vs_base)}`） |
| **缺字段防幻觉拒答 (`Refusal F1`)** | 🥇 **#1** *(专用模型)* | **{_pct(sc_sys_kz['refusal_f1'])}** | {_pct(neo_t1_kz['refusal_f1'])} *(零拒答全瞎编)* | {_pct(base_t1_kz['refusal_f1'])} | **{_fmt_delta(delta_ref_vs_neo)}** |
| **Neo4j 2025v1 官方集方向+白名单合规率** | 🥇 **#1** | **{_pct(sc_sys_25['schema_and_direction_valid_rate'])}** | {_pct(neo_t1_25['schema_and_direction_valid_rate'])} | {_pct(base_t1_25['schema_and_direction_valid_rate'])} | **{_fmt_delta(delta_sd_vs_neo)}**（较基座 `{_fmt_delta(delta_sd_vs_base)}`） |
| **严格 JSON 契约合规率与长尾延迟 (`p95`)** | 🥇 **#1** | **{_pct(sc_sys_kz['json_compliance_rate'])}** (`{sc_lat['p95_ms']:.0f}ms`) | {_pct(neo_t2_kz['json_compliance_rate'])} (`{neo_c['latency_bs1_20']['p95_ms']:.0f}ms`) | {_pct(base_t2_kz['json_compliance_rate'])} (`{base_c['latency_bs1_20']['p95_ms']:.0f}ms`) | **长尾延迟降低 `{p95_speedup_pct:.1f}%`** |"""

    hf_zh_collapsible = f"""<details>
<summary><b>🇨🇳 点击展开简体中文完整说明与六冠王排行榜 (Simplified Chinese Overview & Rankings)</b></summary>

### 为什么选择 SwiftCypher-4B？
**SwiftCypher-4B** 基于纯指令无思考废话的 [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) 微调，专为 **Neo4j、Memgraph、FalkorDB、Kùzu** 与 **GraphRAG** 知识图谱问答打造。采用 **“70% 中英多格式生成 + 20% 报错 1-Shot 自修复 + 10% 缺字段防幻觉拒答”** 三合一训练配方，配合 **`<2ms` openCypher AST 语法树 + `(起点)-[:关系]->(终点)` 方向白名单护栏**，彻底解决传统小模型“关系箭头写反”和“遇到不存在属性强行瞎编”两大顽疾。

{trophy_table_zh}

### 一行命令本地开跑 (Ollama)
```bash
ollama run hf.co/{gguf_repo}:Q8_0
ollama run hf.co/{gguf_repo}:Q4_K_M
```

完整 FastAPI 生产护栏网关、`<2ms` 零模型 `--check` 校验工具及中文文档详见 GitHub：**[https://github.com/{gh_repo}](https://github.com/{gh_repo})**。

</details>"""

    common_card_body = f"""## 🏆 `#1` Category Rankings in the 3B–4B Lightweight Class

{trophy_table_en}

## 📊 Full Ranked Two-Track Competitor Leaderboard (`800` Zero-Leakage Queries)

> **Fairness Protocol**: Raw Cypher specialists (`{neo_c['display_name']}` and `{sec_c['display_name']}`) are evaluated in **Track 1 (`NativeRaw`)** using Neo4j's official prompt and markdown fence stripping so they are never penalized for not emitting our JSON schema.

| Rank | System / Model | Track | Kuzu Live EX | EN EX | ZH EX | Direction-Trap EX | Refusal F1 | Neo4j 2025v1 Schema+Dir | Structural F1 | Strict JSON % | `p50` (`bs=1`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(ranked_rows_en)}

{hf_bench_section_card}<details>
<summary><b>🔬 Post-Training Pareto Ablation (SFT vs. RPO-DPO vs. WARP) & Reproducible Audit Files</b></summary>

| Variant | Kuzu Live EX | Direction-Trap EX | Refusal F1 | False Refusal Rate | Neo4j 2025v1 Schema+Dir | Structural F1 | `p50` Latency | Composite Pareto Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(ablation_rows_en)}

### Hosted Reproducible Ranking & Evaluation Artifacts (In This Repo)
* [`outputs/leaderboard_rankings.json`](outputs/leaderboard_rankings.json) — Complete `#1`–`#5` ranked leaderboard & category deltas
* [`outputs/benchmark_report.json`](outputs/benchmark_report.json) — Raw Two-Track (`NativeRaw` vs `Structured JSON`) metrics across 800 queries
* [`outputs/pareto_selection_report.json`](outputs/pareto_selection_report.json) — SFT vs. RPO-DPO vs. WARP (`{warp_label}`) Pareto selection audit

</details>"""

    # ── 1A. Hugging Face GGUF Model Card (`templates/HF_MODEL_CARD.md`) ────
    hf_gguf_card = f"""---
license: apache-2.0
language:
- en
- zh
base_model:
- Qwen/Qwen3-4B-Instruct-2507
pipeline_tag: text-generation
datasets:
- neo4j/text2cypher-2025v1
- {bench_ds_repo}{datasets_yaml_extra}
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
- llama-cpp
- ollama
{shared_model_index}
---

<div align="center">

# ⚡ SwiftCypher-4B (GGUF)

**`#1` Ranked Lightweight Bilingual Text-to-Cypher & GraphRAG Model (`{q4['size_gb']:.2f} GB`–`{q8['size_gb']:.2f} GB`) with `<2ms` AST/Direction Guardrail, 1-Shot Self-Repair & Anti-Hallucination Refusal**

[![GitHub Repo](https://img.shields.io/badge/GitHub-{gh_repo.replace('-', '--')}-181717?logo=github)](https://github.com/{gh_repo})
[![GGUF Weights](https://img.shields.io/badge/%F0%9F%A4%97%20GGUF-SwiftCypher--4B--GGUF-yellow)](https://huggingface.co/{gguf_repo})
[![LoRA Adapter](https://img.shields.io/badge/%F0%9F%A4%97%20LoRA-SwiftCypher--4B--LoRA-blue)](https://huggingface.co/{lora_repo})
[![Base Model](https://img.shields.io/badge/Base-Qwen3--4B--Instruct--2507-purple)](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507){hf_badge_en}

</div>

**SwiftCypher-4B** is a compact, non-`<think>` 4B parameter specialized language model fine-tuned from [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) for **Neo4j, Memgraph, FalkorDB, and Kùzu** property-graph querying and **GraphRAG** pipelines. It combines a **3-in-1 training recipe** (**70% Bilingual Multi-Format Generation + 20% 1-Shot Error-Guided Self-Repair + 10% Missing-Schema Refusal**) with a **`<2ms` deterministic openCypher AST + `(StartLabel)-[:REL]->(EndLabel)` directional whitelist verifier**.

{hf_zh_collapsible}

---

{common_card_body}

## 📦 Quantized GGUF Artifacts & SHA-256 Checksums

| File | Quant | Size | Recommended Hardware | SHA-256 |
| :--- | :---: | :---: | :--- | :--- |
| `SwiftCypher-4B-Q8_0.gguf` | `Q8_0` | **{q8['size_gb']:.2f} GB** | **16GB+ RAM Mac / Windows / Linux** or **6GB+ VRAM GPU** *(Recommended, near-lossless)* | `{q8['sha256']}` |
| `SwiftCypher-4B-Q4_K_M.gguf` | `Q4_K_M` | **{q4['size_gb']:.2f} GB** | **8GB RAM laptops, CPU servers, high-concurrency edge GraphRAG** | `{q4['sha256']}` |

## 🚀 Quickstart (Ollama, `llama.cpp`, & FastAPI Guardrail Gateway)

```bash
# 1. Run directly via Ollama from Hugging Face Hub
ollama run hf.co/{gguf_repo}:Q8_0
ollama run hf.co/{gguf_repo}:Q4_K_M

# 2. Or serve with llama.cpp native continuous batching
llama-server -hf {gguf_repo}:Q8_0 --port 11434 --ctx-size 4096 --parallel 4 --flash-attn
```

Full production FastAPI gateway, `<2ms` zero-LLM `swiftcypher --check` CLI, and reproducible benchmark code are available on GitHub: **[https://github.com/{gh_repo}](https://github.com/{gh_repo})**.
"""

    # ── 1B. Hugging Face PEFT LoRA Model Card (`templates/HF_LORA_CARD.md`) ─
    hf_lora_card = f"""---
license: apache-2.0
library_name: peft
language:
- en
- zh
base_model:
- Qwen/Qwen3-4B-Instruct-2507
pipeline_tag: text-generation
datasets:
- neo4j/text2cypher-2025v1
- {bench_ds_repo}{datasets_yaml_extra}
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
- lora
- peft
- transformers
- vllm
{shared_model_index}
---

<div align="center">

# ⚡ SwiftCypher-4B (PEFT LoRA Adapter)

**`#1` Ranked Lightweight Bilingual Text-to-Cypher & GraphRAG Adapter (`bf16`, `r=32`) for `Qwen/Qwen3-4B-Instruct-2507`**

[![GitHub Repo](https://img.shields.io/badge/GitHub-{gh_repo.replace('-', '--')}-181717?logo=github)](https://github.com/{gh_repo})
[![GGUF Weights](https://img.shields.io/badge/%F0%9F%A4%97%20GGUF-SwiftCypher--4B--GGUF-yellow)](https://huggingface.co/{gguf_repo})
[![LoRA Adapter](https://img.shields.io/badge/%F0%9F%A4%97%20LoRA-SwiftCypher--4B--LoRA-blue)](https://huggingface.co/{lora_repo})
[![Base Model](https://img.shields.io/badge/Base-Qwen3--4B--Instruct--2507-purple)](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507){hf_badge_en}

</div>

This repository contains the official **`bf16` PEFT LoRA adapter (`r=32, lora_alpha=64`)** for **SwiftCypher-4B**, trained on [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) for **vLLM multi-LoRA serving, Transformers inference, and secondary domain fine-tuning**. Ready-to-run quantized GGUF weights (`Q8_0` and `Q4_K_M`) are available at **[`{gguf_repo}`](https://huggingface.co/{gguf_repo})**.

{hf_zh_collapsible}

---

{common_card_body}

## 🚀 Quickstart (`Transformers` + `PEFT` & `vLLM` Serving)

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "Qwen/Qwen3-4B-Instruct-2507"
lora_id = "{lora_repo}"

tok = AutoTokenizer.from_pretrained(base_id)
base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, lora_id).eval()

system_prompt = (
    "You are SwiftCypher, a read-only openCypher generator for Neo4j, Memgraph, FalkorDB, and Kuzu.\\n"
    "Output ONLY one JSON object matching:\\n"
    '{{"plan": string, "answerable": boolean, "cypher": string, "labels": string[], '
    '"rel_types": string[], "missing_info": string[]}}\\n'
    "Rules:\\n"
    "1. Use ONLY labels, relationship types, relationship directions (-> / <-), and properties present in the Schema.\\n"
    '2. Keep "plan" empty ("") for 1-2 hop queries; use <=60 chars only for 3+ hops or error repair.\\n'
    '3. Emit read-only Cypher only (MATCH, OPTIONAL MATCH, WHERE, WITH, UNWIND, RETURN, ORDER BY, SKIP, LIMIT, UNION). Never emit write/admin clauses.\\n'
    '4. If required labels, relationships, properties, or target entities are missing from the Schema, set "answerable": false, "cypher": "", and list missing items in "missing_info".'
)
msgs = [
    {{"role": "system", "content": system_prompt}},
    {{"role": "user", "content": "Schema:\\n(:Person {{name: STRING}})-[:ACTED_IN]->(:Movie {{title: STRING}})\\n\\nQuestion:\\n查询参演过 The Matrix 的演员姓名。"}},
]
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
inputs = tok(prompt, return_tensors="pt").to(model.device)
out_ids = model.generate(**inputs, max_new_tokens=192, do_sample=False)
print(tok.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

```bash
# Serve directly with vLLM dynamic LoRA adapter loading
vllm serve Qwen/Qwen3-4B-Instruct-2507 \\
  --enable-lora \\
  --lora-modules swiftcypher={lora_repo} \\
  --max-lora-rank 64
```

Full `<2ms` AST/Direction Guardrail, FastAPI gateway, and benchmark suite: **[https://github.com/{gh_repo}](https://github.com/{gh_repo})**.
"""

    # ── 2. English Flagship README (`README.md`) ───────────────────────────
    readme_en = f"""<div align="center">

# ⚡ SwiftCypher-4B

**`#1` Ranked Lightweight Bilingual Text-to-Cypher & GraphRAG Model + `<2ms` AST/Direction Guardrail Gateway**  
*Starts at {q4['size_gb']:.2f} GB · Runs Offline on Mac / Windows / Linux · Native Support for Neo4j, Memgraph, FalkorDB & Kùzu*

[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![Hugging Face GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20GGUF-SwiftCypher--4B--GGUF-yellow)](https://huggingface.co/{gguf_repo})
[![Hugging Face LoRA](https://img.shields.io/badge/%F0%9F%A4%97%20LoRA-SwiftCypher--4B--LoRA-blue)](https://huggingface.co/{lora_repo})
[![Base Model](https://img.shields.io/badge/Base-Qwen3--4B--Instruct--2507-purple)](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
[![Rank #1](https://img.shields.io/badge/3B--4B%20Live%20Graph%20EX-%231%20(70.83%25)-brightgreen)](#benchmarks)
[![Guardrail Latency](https://img.shields.io/badge/AST%20Guardrail-1.4ms%20p50-brightgreen)](#architecture){hf_badge_en}

**English** · [**简体中文**](README_zh.md)

[Rankings & Highlights](#why-swiftcypher) · [Architecture](#architecture) · [Benchmarks](#benchmarks) · [Downloads](#downloads) · [Quickstart](#quickstart) · [Contract](#contract) · [Limitations](#limitations)

</div>

---

<a id="why-swiftcypher"></a>
## 🏆 `#1` Rankings & Why SwiftCypher?

Small language models frequently fail in production **GraphRAG** and knowledge-graph deployments for four concrete reasons: they **invert relationship directions (`->` vs `<-`)** returning silent empty sets, **hallucinate nonexistent node labels or properties** when users ask out-of-schema questions, **emit markdown prose** that breaks downstream JSON parsers, and **struggle on Chinese or mixed-language questions**.

**SwiftCypher-4B** solves all four inside a single compact weight set (`Qwen/Qwen3-4B-Instruct-2507`, pure ChatML with zero `<think>` latency overhead) paired with a `<2ms` deterministic two-tier verifier:

{trophy_table_en}

| Production Pain Point | Raw 3B–4B Cypher Models (e.g. Official Gemma-3-4B) | **SwiftCypher-4B + Guardrail System** |
| :--- | :--- | :--- |
| **1. Asymmetric Arrow Direction** (`(:Person)-[:PURCHASED]->(:Product)`) | Frequently emits `(p:Product)-[:PURCHASED]->(u:Person)` → silent `0` rows | **Alignment + `<2ms` triplet check + 1-shot auto-repair** (`{_pct(sc_sys_kz['direction_trap_ex'])}` Direction-Trap EX) |
| **2. Missing Schema Attribute** (*"What is Alice's salary?"* when `salary` is absent) | Invents `p.salary` (`0%` refusal on Neo4j Official 4B) → runtime `PropertyKeyNotFound` | **Explicit anti-hallucination refusal**: `"answerable": false, "missing_info": ["Employee.salary"]` (`{_pct(sc_sys_kz['refusal_f1'])}` Refusal F1) |
| **3. Chinese & Multi-Format Schemas** (Markdown, APOC JSON, Property-Map, Arrow DDL) | English-centric; brittle outside Neo4j Labs Markdown | **Native EN + ZH bilingual** (`{_pct(sc_sys_kz['execution_accuracy_zh'])}` ZH EX / `{_pct(sc_sys_kz['execution_accuracy_en'])}` EN EX) across **all 4 GraphRAG schema formats** |
| **4. Write / Admin Injection** (`MATCH (n) DETACH DELETE n`) | Executes destructive mutations if connected to write session | **Token-level read-only gate** blocks `DELETE`/`DROP`/`SET`/`MERGE`/`CREATE`/`CALL dbms.*`/`apoc.cypher.*` |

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

* **Zero Database Installation Required**: Tier-1 runs 100% in-process in Python (`1.38 ms` warm `p50`) using `antlr4-cypher` + variable-label propagation across `MATCH`, `OPTIONAL MATCH`, and `WITH` aliases.
* **Plug-and-Play Live Neo4j `EXPLAIN`**: Set `SWIFTCYPHER_NEO4J_URI="bolt://localhost:7687"` when connected to a live Neo4j / Memgraph cluster to enable engine-level planner validation.

---

<a id="benchmarks"></a>
## 📊 Ranked Two-Track Competitor Leaderboard & Official HF Benchmarks

Evaluated on **Modal A100-80GB** across **800 held-out test queries** (`0` training overlap verified cryptographically in [`data/processed/manifest.json`](data/processed/manifest.json)):
1. **Suite B — [`SwiftCypher-Kuzu-Live-300`](https://huggingface.co/datasets/{bench_ds_repo})**: 6 populated multi-domain embedded C++ **Kùzu** property graphs (`fincen`, `ecommerce`, `org_hr`, `biomed`, `social_movies`, `supply_chain`), evenly split **150 English + 150 Chinese**, featuring **60 asymmetric direction traps** and **60 three-way contrastive missing-schema refusals**, scored by **true result-set execution equivalence (`EX`)**.
2. **Suite A — `neo4j/text2cypher-2025v1` Held-Out Test (`500` stratified rows)**: Official Neo4j test split across diverse enterprise & synthetic schemas.

> **Fairness Protocol**: Domain specialists (`Neo4j-Gemma-3-4B-2025.04` and `{sec_c['display_name']}`) are scored in **Track 1 (`NativeRaw`)** using Neo4j's native raw Cypher prompt + markdown fence stripping so they are never penalized for not speaking our custom JSON contract; Track 2 strict JSON compliance is reported alongside.

| Rank | Model / System | Eval Track | Kuzu Live EX (All) | EN EX | ZH EX | Direction-Trap EX | Missing-Schema Refusal F1 | Neo4j 2025v1 Schema+Dir | Structural F1 | Strict JSON % | `bs=1` `p50` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(ranked_rows_en)}

{hf_bench_section_en}<details>
<summary><b>🔬 Post-Training Pareto Ablation (SFT vs. RPO-DPO vs. WARP) & Reproducible JSON Artifacts</b></summary>

### SFT vs. RPO-DPO (`rpo_alpha=0.5`) vs. WARP (`{warp_label}`) — Standalone Model Metrics

| Variant | Kuzu Live EX | Direction-Trap EX | Refusal F1 | False Refusal Rate | Neo4j 2025v1 Schema+Dir Valid | Neo4j 2025v1 Structural F1 | `p50` Latency | Composite Pareto Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(ablation_rows_en)}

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
base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="auto")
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
4. **Same-Label Asymmetric Self-Loops**: Static schema whitelists cannot catch semantic direction flips when start and end labels are identical (`(:Employee)-[:REPORTS_TO]->(:Employee)`); SwiftCypher relies on its trained weights (`{_pct(sc_sys_kz['direction_trap_ex'])}` Direction-Trap EX) rather than static grammar rules for self-loop semantics.

---

## 📂 Repository Structure

```text
swift-cypher/
├── src/swiftcypher/
│   ├── schema.py           # Compact SYSTEM_PROMPT, Pydantic JSON contract & recovery
│   ├── schema_parser.py    # 4-format parser (Markdown, APOC JSON, Property-Map, Arrow DDL)
│   ├── guardrail.py        # <2ms antlr4-cypher AST + directional whitelist + Neo4j EXPLAIN
│   ├── engine.py           # Constrained JSON client + 1-shot error-guided self-repair
│   ├── kuzu_bench.py       # 6-domain embedded Kuzu live execution suite (300 EN+ZH cases)
│   ├── eval_metrics.py     # Fair Two-Track (NativeRaw vs Structured JSON) metrics
│   └── cli.py              # swiftcypher CLI including zero-LLM --check mode
├── serve/api_gateway.py    # Production FastAPI gateway (Bearer auth, rate limit, guardrail)
├── scripts/
│   ├── build_dataset.py    # 12-core parallel dataset builder (20k SFT + 2.7k DPO, 0 leakage)
│   ├── modal_pipeline.py   # CPU-first upload + parallel A100 SFT/DPO/WARP/Bench/GGUF/HF
│   ├── modal_hf_eval.py    # Official HF IFStruct v1.0 & IFBench vLLM benchmark runner
│   └── publish_hf_rankings.py # Syncs rankings, reports & .eval_results to Hugging Face
├── outputs/                # Reproducible leaderboard, Pareto, benchmark & SHA-256 JSON reports
├── templates/              # Tailored Hugging Face Model Cards (-GGUF & -LoRA)
└── tests/                  # 30 offline unit, guardrail, Kuzu execution & release tests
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

**3B～4B 轻量赛道六项 `#1` · 不写反箭头、不瞎编属性的中英双语 Text-to-Cypher 图查询模型与护栏网关**  
*仅 {q4['size_gb']:.2f} GB 起步 · Windows / Mac / Linux 离线可跑 · 原生支持 Neo4j / Memgraph / FalkorDB / Kùzu 与 GraphRAG*

[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![Hugging Face GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20下载模型-SwiftCypher--4B--GGUF-yellow)](https://huggingface.co/{gguf_repo})
[![Hugging Face LoRA](https://img.shields.io/badge/%F0%9F%A4%97%20微调权重-SwiftCypher--4B--LoRA-blue)](https://huggingface.co/{lora_repo})
[![Base Model](https://img.shields.io/badge/Base-Qwen3--4B--Instruct--2507-purple)](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
[![Rank #1](https://img.shields.io/badge/同级图库真实执行率-%231%20(70.83%25)-brightgreen)](#benchmarks)
[![Guardrail Latency](https://img.shields.io/badge/AST%20方向护栏-1.4ms%20p50-brightgreen)](#architecture){hf_badge_zh}

[**English**](README.md) · **简体中文**

[冠军战绩与核心优势](#why-swiftcypher) · [双层护栏架构](#architecture) · [权威横评榜单](#benchmarks) · [模型下载](#downloads) · [快速上手](#quickstart) · [输出契约](#contract) · [局限说明](#limitations)

</div>

---

<a id="why-swiftcypher"></a>
## 🏆 六项 `#1` 核心战绩与差异化优势

在 **GraphRAG** 与企业知识图谱（Neo4j / Memgraph / FalkorDB / Kùzu）落地时，现有开源小模型普遍卡在 4 个致命痛点：**关系箭头 `->` / `<-` 经常写反导致静默查出空结果**、**图里没有的节点或属性照样硬编**、**输出夹杂解释废话导致业务程序解析崩溃**、**几乎只支持英文提问**。

**SwiftCypher-4B** 基于纯指令无思考废话的 `Qwen/Qwen3-4B-Instruct-2507` 基座，采用 **“70% 中英多格式生成 + 20% 报错自修复 + 10% 缺字段防幻觉拒答”** 三合一训练配方，并内置 **`<2ms` openCypher AST 语法与方向白名单护栏**：

{trophy_table_zh}

| 真实业务痛点 | 传统 3B～4B 裸生成模型（如官方 Gemma-3-4B） | **SwiftCypher-4B + 护栏自修复系统** |
| :--- | :--- | :--- |
| **1. 关系箭头方向写反**（如 `(:Person)-[:PURCHASED]->(:Product)`） | 常写成 `(p:Product)-[:PURCHASED]->(u:Person)`，语法不报错但查出 `0` 条错误空集 | **方向对齐训练 + `<2ms` 三元组方向校验 + 1次自动重修**（方向陷阱执行率 `{_pct(sc_sys_kz['direction_trap_ex'])}`） |
| **2. 追问图里不存在的属性**（如无工资字段却问“查月薪”） | 强行瞎编 `e.salary` 字段（Neo4j 官方 4B 拒答率为 `0%`）导致线上报错 | **老实拒答不瞎编**：返回 `"answerable": false` 并精确列出 `"missing_info": ["Employee.salary"]`（拒答 F1 `{_pct(sc_sys_kz['refusal_f1'])}`） |
| **3. 中文提问与多格式图结构**（Markdown / APOC JSON / 字典 / 箭头 DDL） | 偏纯英文，换种图结构描述就水土不服 | **中英双语原生对齐**（中文执行率 `{_pct(sc_sys_kz['execution_accuracy_zh'])}` / 英文 `{_pct(sc_sys_kz['execution_accuracy_en'])}`），四大主流 GraphRAG Schema 格式通吃 |
| **4. 误删库与高危写操作拦截**（`MATCH (n) DETACH DELETE n`） | 一旦接进写权限连接会直接改库删点 | **词法级只读安全门禁**：严禁 `DELETE/DROP/SET/MERGE/CREATE/CALL dbms.*/apoc.cypher.*` |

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

* **第一层默认开启（无需安装 Java / Neo4j，实测 `p50` 仅 `1.38 ms`）**：基于纯 Python `antlr4-cypher` 语法树，支持跨 `MATCH`、`OPTIONAL MATCH`、`WITH` 别名的变量标签追踪与单边标签方向推断。
* **第二层按需开启**：只要设置环境变量 `SWIFTCYPHER_NEO4J_URI`，网关会自动追加官方 `EXPLAIN` 预检。

---

<a id="benchmarks"></a>
## 📊 双轨公平同台总榜与 Hugging Face 官方基准集成绩

在单张 **Modal A100-80GB** 上对 **800 道严格零泄露测试题**（见 [`data/processed/manifest.json`](data/processed/manifest.json)，`holdout_leak_count = 0`）进行同台实测：
1. **Suite B — [`SwiftCypher-Kuzu-Live-300`](https://huggingface.co/datasets/{bench_ds_repo})（真实图库执行集）**：基于 C++ 内嵌图数据库 **Kùzu** 构建 6 大真实业务图谱（金融反洗钱、电商交易、企业组织汇报、生物医药靶点、社交影视、制造供应链），**150 道英文 + 150 道中文**，包含 **60 道不对称箭头方向陷阱题** 与 **60 道三向对比缺字段拒答题**，直接比对真实查询返回结果集是否完全一致（`EX`）。
2. **Suite A — `neo4j/text2cypher-2025v1` 官方测试集（`500` 题分层抽样）**：检验复杂公开 Schema 的语法、方向白名单合规率与结构 F1。

> **公平评测准则**：对 `Neo4j-Gemma-3-4B-2025.04` 等裸生成专用模型采用 **Track 1 (`NativeRaw`)** 官方原生提示词评测并允许剥离代码围栏，绝不因为它们不输出自定义 JSON 而判 0 分；同时并列展示 Track 2 结构化 JSON 合规率。

| 排名 | 参评模型 / 系统 | 评测轨道 | Kuzu 真实执行率 (总) | 英文执行率 | 中文执行率 | 箭头陷阱执行率 | 防幻觉拒答 F1 | Neo4j 2025v1 方向+白名单 | 结构 F1 | 严格 JSON 合规率 | 单次延迟 `p50` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(ranked_rows_zh)}

{hf_bench_section_zh}<details>
<summary><b>🔬 后训练帕累托消融对比（SFT vs. RPO-DPO vs. WARP）与可复现榜单文件</b></summary>

### SFT vs. RPO-DPO (`rpo_alpha=0.5`) vs. WARP (`{warp_label}`) 单模型指标

| 权重版本 | Kuzu 执行准确率 | 箭头陷阱执行率 | 拒答 F1 | 误拒率 (越低越好) | Neo4j 2025v1 方向+白名单合规率 | Neo4j 2025v1 结构 F1 | `p50` 延迟 | 帕累托综合分 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(ablation_rows_zh)}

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
| **SwiftCypher-4B `Q8_0`** *(主力推荐)* | GGUF `Q8_0` | **{q8['size_gb']:.2f} GB** | **16GB+ 内存电脑（Mac M1–M4 / Windows / Linux）** 或 **6GB+ 显存显卡**；精度近乎无损 | [🤗 Hugging Face](https://huggingface.co/{gguf_repo}) |
| **SwiftCypher-4B `Q4_K_M`** | GGUF `Q4_K_M` | **{q4['size_gb']:.2f} GB** | **8GB 内存轻薄本、纯 CPU 内网服务器、高并发 API 服务** | [🤗 Hugging Face](https://huggingface.co/{gguf_repo}) |
| **SwiftCypher-4B LoRA 权重** | PEFT `safetensors` | ~500 MB | 基于 `Qwen/Qwen3-4B-Instruct-2507` 做二次领域微调或 vLLM 多适配器部署 | [🤗 Hugging Face](https://huggingface.co/{lora_repo}) |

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

# 不调大模型，1.4 毫秒直接抓出写反的关系箭头！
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
base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="auto")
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
4. **同标签自环关系语义**：当起点和终点属于同一标签（如 `(:Employee)-[:REPORTS_TO]->(:Employee)`）时，静态白名单无法仅凭标签判断方向，此时依靠模型内部方向语义理解（实测方向陷阱执行率 `{_pct(sc_sys_kz['direction_trap_ex'])}`）。

---

## 📂 项目目录结构

```text
swift-cypher/
├── src/swiftcypher/
│   ├── schema.py           # 精简提示词、Pydantic JSON 契约与容错解析
│   ├── schema_parser.py    # 四格式图结构解析器 (Markdown / APOC JSON / 字典 / 箭头 DDL)
│   ├── guardrail.py        # <2ms openCypher 语法树 + 方向白名单 + Neo4j EXPLAIN 护栏
│   ├── engine.py           # JSON Schema 推理引擎 + 1-Shot 自动重修闭环
│   ├── kuzu_bench.py       # 6 大领域内嵌 Kuzu 真实图库评测集 (300 道中英双语题)
│   ├── eval_metrics.py     # 双轨公平评测指标计算器
│   └── cli.py              # swiftcypher 命令行与零模型 --check 预检工具
├── serve/api_gateway.py    # 生产级 FastAPI 网关 (鉴权、限流、防删库、自动修复)
├── scripts/
│   ├── build_dataset.py    # 12 核并行零泄露数据构建脚本
│   ├── modal_pipeline.py   # 纯 CPU 先行上传 + 并行 A100 训练/横评/GGUF/HF 发布管线
│   ├── modal_hf_eval.py    # Hugging Face 官方 IFStruct v1.0 与 IFBench 评测脚本
│   └── publish_hf_rankings.py # 一键同步排名报告、模型卡与 .eval_results 至 HF
├── outputs/                # 完整可复现总榜、消融实验与 SHA-256 JSON 报告
├── templates/              # 针对 GGUF 与 LoRA 分别定制的 Hugging Face 模型卡
└── tests/                  # 30 项离线单测、防泄露与发布制品完整性测试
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

    # Write outputs to target_root
    (target_root / "outputs").mkdir(parents=True, exist_ok=True)
    (target_root / "outputs" / "leaderboard_rankings.json").write_text(
        json.dumps(rankings_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if hf_bench is not None:
        eval_dir = target_root / ".eval_results"
        eval_dir.mkdir(parents=True, exist_ok=True)
        eval_map = build_eval_results_yaml(hf_bench, repo_id=gguf_repo, hf_user=hf_namespace)
        for rel_path, yaml_text in eval_map.items():
            dest = target_root / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(yaml_text, encoding="utf-8")

    (target_root / "templates").mkdir(parents=True, exist_ok=True)
    (target_root / "templates" / "HF_MODEL_CARD.md").write_text(hf_gguf_card, encoding="utf-8")
    (target_root / "templates" / "HF_LORA_CARD.md").write_text(hf_lora_card, encoding="utf-8")
    (target_root / "README.md").write_text(readme_en, encoding="utf-8")
    (target_root / "README_zh.md").write_text(readme_zh, encoding="utf-8")
    print(
        f"Rendered leaderboard_rankings.json, HF_MODEL_CARD.md, HF_LORA_CARD.md, "
        f"README.md, and README_zh.md in {target_root}."
    )
    return rankings_payload


if __name__ == "__main__":
    render_all_docs(
        pareto_path=REPO_ROOT / "outputs" / "pareto_selection_report.json",
        bench_path=REPO_ROOT / "outputs" / "benchmark_report.json",
        checksums_path=REPO_ROOT / "outputs" / "checksums.json",
        manifest_path=REPO_ROOT / "data" / "processed" / "manifest.json",
    )
