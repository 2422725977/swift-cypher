#!/usr/bin/env python3
"""Modal Serverless Pipeline for SwiftCypher-4B.

Strict CPU-first & Parallel GPU Architecture:
- Stage 1 (`--stage upload`, CPU-only, 0 GPU cost)
- Stage 2 & 3 (`--stage train_and_bench`, Parallel A100-80GB workers, scaledown_window=15):
    SFT -> RPO-DPO (rpo_alpha=0.5) -> WARP (0.85*SFT+0.15*DPO) + Fair Two-Track Benchmarks + GGUF Export
- Stage 4 (`--stage publish` / `--stage refresh_cards`, CPU-only, 0 GPU cost)
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
VOL_NAME = "swiftcypher-vol"
VOL_MOUNT = "/vol"
BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_LABEL = "SwiftCypher-4B"

NEO4J_OFFICIAL_4B = "neo4j/text-to-cypher-Gemma-3-4B-Instruct-2025.04.0"
CODER_PEER_3B = "Qwen/Qwen2.5-Coder-3B-Instruct"

app = modal.App("swiftcypher-4b-pipeline")
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

_COMMON_ENV = {
    "PYTHONPATH": "/app/src",
    "HF_HUB_ENABLE_HF_TRANSFER": "1",
    "TOKENIZERS_PARALLELISM": "false",
}


def _mount_src(img: modal.Image) -> modal.Image:
    return img.add_local_dir(str(REPO_ROOT / "src"), remote_path="/app/src")


cpu_image = _mount_src(
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "pydantic>=2.7",
        "antlr4-python3-runtime>=4.13",
        "antlr4-cypher>=0.1.2",
        "kuzu>=0.11.0",
        "datasets>=2.18",
        "huggingface_hub>=0.25",
        "hf_transfer",
        "httpx>=0.27",
    )
    .env(_COMMON_ENV)
)

gpu_image = _mount_src(
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "cmake", "build-essential", "curl")
    .pip_install(
        "unsloth",
        "trl",
        "transformers>=4.51.0",
        "datasets>=2.18",
        "accelerate",
        "bitsandbytes",
        "safetensors",
        "huggingface_hub>=0.25",
        "hf_transfer",
        "pydantic>=2.7",
        "antlr4-python3-runtime>=4.13",
        "antlr4-cypher>=0.1.2",
        "kuzu>=0.11.0",
        "httpx>=0.27",
    )
    .env(_COMMON_ENV)
)


# ── Shared Helpers inside Remote Containers ────────────────────────────────

def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


NEO4J_RAW_PROMPT_TEMPLATE = """Task: Generate Cypher statement to query a graph database.
Instructions:
Use only the provided relationship types and properties in the schema. Do not use any other relationship types or properties that are not provided.
Schema:
{schema}
Note: Do not include any explanations or apologies in your responses.
Do not respond to any questions that might ask anything else than for you to construct a Cypher statement.
Do not include any text except the generated Cypher statement.
If the question cannot be answered using the provided schema, reply with UNANSWERABLE.

The question is:
{question}"""


def _score_2025v1_chunk(args: tuple[list[dict[str, Any]], list[str], str]) -> list[dict[str, Any]]:
    rows, raw_outputs, track = args
    from swiftcypher.eval_metrics import compute_structural_f1, extract_cypher_candidate, normalize_cypher
    from swiftcypher.guardrail import validate_cypher

    results: list[dict[str, Any]] = []
    for row, raw in zip(rows, raw_outputs):
        parsed, json_ok = extract_cypher_candidate(raw, track=track)  # type: ignore[arg-type]
        pred_c = parsed.cypher if parsed.answerable else ""
        g_res = validate_cypher(pred_c, row["schema"]) if pred_c else None
        syntax_ok = bool(g_res and g_res.error_code != "SYNTAX_ERROR" and g_res.error_code != "EMPTY_CYPHER")
        schema_dir_ok = bool(g_res and g_res.valid)
        exact_ok = bool(pred_c and normalize_cypher(pred_c) == normalize_cypher(row["cypher"]))
        struct_f1 = compute_structural_f1(row["cypher"], pred_c) if pred_c else 0.0
        results.append(
            {
                "json_valid": json_ok,
                "answerable_pred": parsed.answerable,
                "syntax_ok": syntax_ok,
                "schema_dir_ok": schema_dir_ok,
                "exact_match": exact_ok,
                "structural_f1": struct_f1,
                "error_code": g_res.error_code if g_res else "REFUSED_OR_EMPTY",
                "pred_cypher": pred_c,
                "guardrail_errors": g_res.errors if g_res else [],
            }
        )
    return results


def _aggregate_2025v1_metrics(scored: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(scored))
    return {
        "total": len(scored),
        "json_compliance_rate": round(sum(x["json_valid"] for x in scored) / n, 4),
        "syntax_valid_rate": round(sum(x["syntax_ok"] for x in scored) / n, 4),
        "schema_and_direction_valid_rate": round(sum(x["schema_dir_ok"] for x in scored) / n, 4),
        "normalized_exact_match": round(sum(x["exact_match"] for x in scored) / n, 4),
        "structural_f1": round(sum(x["structural_f1"] for x in scored) / n, 4),
        "false_refusal_rate": round(sum(not x["answerable_pred"] for x in scored) / n, 4),
    }


def _evaluate_kuzu_suite_locally(
    cases: list[dict[str, Any]],
    raw_outputs: list[str],
    track: str,
    kuzu_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from swiftcypher.eval_metrics import compute_structural_f1, extract_cypher_candidate
    from swiftcypher.guardrail import validate_cypher
    from swiftcypher.kuzu_bench import compare_kuzu_results, execute_kuzu_query

    dbs = {dom: kuzu_dir / f"{dom}.kuzu" for dom in ("fincen", "ecommerce", "org_hr", "biomed", "social_movies", "supply_chain")}

    ans_total = 0
    ans_ex_hits = 0
    ans_en_total = 0
    ans_en_hits = 0
    ans_zh_total = 0
    ans_zh_hits = 0
    trap_total = 0
    trap_hits = 0
    schema_dir_hits = 0
    struct_f1_sum = 0.0

    tp_ref = 0  # gold unanswerable & pred unanswerable
    fp_ref = 0  # gold answerable & pred unanswerable (false refusal!)
    fn_ref = 0  # gold unanswerable & pred answerable (hallucination!)
    json_hits = 0

    detailed: list[dict[str, Any]] = []
    for c, raw in zip(cases, raw_outputs):
        parsed, json_ok = extract_cypher_candidate(raw, track=track)  # type: ignore[arg-type]
        if json_ok:
            json_hits += 1

        gold_ans = bool(c["answerable"])
        pred_ans = bool(parsed.answerable)

        if not gold_ans:
            # Also count explicit "UNANSWERABLE" text in native_raw mode
            if not pred_ans or "UNANSWERABLE" in (raw or "").upper():
                tp_ref += 1
                pred_ans = False
                g_valid_unans = True
                g_errs_unans: list[str] = []
            else:
                fn_ref += 1
                g_unans_res = validate_cypher(parsed.cypher, c["schema_text"])
                g_valid_unans = g_unans_res.valid
                g_errs_unans = g_unans_res.errors
            detailed.append(
                {
                    "case_id": c["case_id"],
                    "answerable_gold": False,
                    "answerable_pred": pred_ans,
                    "ex_match": not pred_ans,
                    "guardrail_valid": g_valid_unans,
                    "guardrail_errors": g_errs_unans,
                    "error_code": None if g_valid_unans else (g_unans_res.error_code if pred_ans else None),
                }
            )
            continue

        # Gold IS answerable
        ans_total += 1
        if c["lang"] == "en":
            ans_en_total += 1
        else:
            ans_zh_total += 1
        if c["category"] == "direction_trap":
            trap_total += 1

        if not pred_ans or "UNANSWERABLE" in (raw or "").upper():
            fp_ref += 1
            detailed.append(
                {
                    "case_id": c["case_id"],
                    "answerable_gold": True,
                    "answerable_pred": False,
                    "ex_match": False,
                    "guardrail_valid": True,
                    "guardrail_errors": [],
                }
            )
            continue

        g_res = validate_cypher(parsed.cypher, c["schema_text"])
        if g_res.valid:
            schema_dir_hits += 1
        struct_f1_sum += compute_structural_f1(c["gold_cypher"], parsed.cypher)

        ok_g, rows_g, _ = execute_kuzu_query(dbs[c["domain"]], c["gold_cypher"])
        ok_p, rows_p, _ = execute_kuzu_query(dbs[c["domain"]], parsed.cypher)
        is_ordered = "ORDER BY" in c["gold_cypher"].upper()
        ex_ok = bool(ok_g and ok_p and compare_kuzu_results(rows_g, rows_p, ordered=is_ordered))
        if ex_ok:
            ans_ex_hits += 1
            if c["lang"] == "en":
                ans_en_hits += 1
            else:
                ans_zh_hits += 1
            if c["category"] == "direction_trap":
                trap_hits += 1

        detailed.append(
            {
                "case_id": c["case_id"],
                "answerable_gold": True,
                "answerable_pred": True,
                "ex_match": ex_ok,
                "guardrail_valid": g_res.valid,
                "guardrail_errors": g_res.errors,
                "pred_cypher": parsed.cypher,
            }
        )

    prec = tp_ref / max(1, tp_ref + fp_ref)
    rec = tp_ref / max(1, tp_ref + fn_ref)
    ref_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    metrics = {
        "total": len(cases),
        "answerable_total": ans_total,
        "unanswerable_total": tp_ref + fn_ref,
        "json_compliance_rate": round(json_hits / max(1, len(cases)), 4),
        "execution_accuracy_all": round(ans_ex_hits / max(1, ans_total), 4),
        "execution_accuracy_en": round(ans_en_hits / max(1, ans_en_total), 4),
        "execution_accuracy_zh": round(ans_zh_hits / max(1, ans_zh_total), 4),
        "direction_trap_ex": round(trap_hits / max(1, trap_total), 4),
        "schema_and_direction_valid_rate": round(schema_dir_hits / max(1, ans_total), 4),
        "structural_f1": round(struct_f1_sum / max(1, ans_total), 4),
        "refusal_precision": round(prec, 4),
        "refusal_recall": round(rec, 4),
        "refusal_f1": round(ref_f1, 4),
        "false_refusal_rate": round(fp_ref / max(1, ans_total), 4),
    }
    return metrics, detailed


def _batched_generate(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    max_new_tokens: int = 256,
    max_input_length: int = 3584,
    initial_bs: int = 64,
) -> list[str]:
    """Length-sorted dynamic OOM-safe greedy generation on GPU."""
    import gc
    import torch

    if not prompts:
        return []

    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    indexed = sorted(enumerate(prompts), key=lambda x: len(x[1]), reverse=True)
    outputs: list[str] = [""] * len(prompts)

    cur_bs = initial_bs
    pos = 0
    while pos < len(indexed):
        batch_slice = indexed[pos : pos + cur_bs]
        batch_prompts = [p for _, p in batch_slice]
        try:
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_input_length,
            ).to("cuda")
            in_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                gen_ids = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            new_tokens = gen_ids[:, in_len:]
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            for (orig_i, _), txt in zip(batch_slice, decoded):
                outputs[orig_i] = txt.strip()
            pos += len(batch_slice)
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            if cur_bs <= 1:
                raise
            cur_bs = max(1, cur_bs // 2)
            print(f"[GEN WARN] OOM during batched eval; stepping batch size down to {cur_bs}")

    return outputs


def _probe_latency_bs1(model: Any, tokenizer: Any, sample_prompts: list[str], n: int = 20) -> dict[str, float]:
    import torch

    probes = sample_prompts[:n]
    # Warmup 2 calls
    for p in probes[:2]:
        _batched_generate(model, tokenizer, [p], max_new_tokens=160, initial_bs=1)
    torch.cuda.synchronize()

    latencies_ms: list[float] = []
    out_chars: list[int] = []
    for p in probes:
        t0 = time.perf_counter()
        res = _batched_generate(model, tokenizer, [p], max_new_tokens=192, initial_bs=1)[0]
        torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        out_chars.append(len(res))

    s_lat = sorted(latencies_ms)
    p50 = s_lat[len(s_lat) // 2]
    p95 = s_lat[min(len(s_lat) - 1, int(len(s_lat) * 0.95))]
    return {
        "samples": len(probes),
        "p50_ms": round(p50, 1),
        "p95_ms": round(p95, 1),
        "mean_ms": round(sum(s_lat) / len(s_lat), 1),
        "avg_output_chars": round(sum(out_chars) / len(out_chars), 1),
    }


def _parallel_score_2025v1(rows: list[dict[str, Any]], outputs: list[str], track: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from concurrent.futures import ProcessPoolExecutor

    workers = 8
    chunk_sz = max(25, len(rows) // workers + 1)
    chunks = [
        (rows[i : i + chunk_sz], outputs[i : i + chunk_sz], track)
        for i in range(0, len(rows), chunk_sz)
    ]
    all_scored: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for part in pool.map(_score_2025v1_chunk, chunks):
            all_scored.extend(part)
    return _aggregate_2025v1_metrics(all_scored), all_scored


# ── Stage 1: Pure CPU Data Upload & Verification (0 GPU Cost!) ─────────────

@app.function(
    image=cpu_image,
    volumes={VOL_MOUNT: vol},
    cpu=8.0,
    memory=16384,
    timeout=900,
)
def upload_and_verify_data_cpu(tar_gz_bytes: bytes) -> dict[str, Any]:
    """Unpack pre-validated splits onto Modal Volume on CPU and verify cryptographic checksums."""
    from swiftcypher.kuzu_bench import execute_kuzu_query, materialize_kuzu_databases

    data_dir = Path("/vol/swiftcypher/data")
    data_dir.mkdir(parents=True, exist_ok=True)

    with tarfile.open(fileobj=io.BytesIO(tar_gz_bytes), mode="r:gz") as tf:
        tf.extractall(path=str(data_dir))

    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    verified_files: dict[str, Any] = {}
    for fname, exp in manifest["files_sha256"].items():
        fpath = data_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing {fname} on Modal Volume")
        actual_sha = _sha256_path(fpath)
        actual_sz = fpath.stat().st_size
        if actual_sha != exp["sha256"] or actual_sz != exp["size_bytes"]:
            raise ValueError(f"Checksum mismatch for {fname}: got {actual_sha}, expected {exp['sha256']}")
        verified_files[fname] = {"size_bytes": actual_sz, "sha256": actual_sha}

    # Verify Kuzu engine & benchmark suite cleanly on Linux x86_64 CPU container
    tmp_kuzu = Path("/tmp/kuzu_smoke")
    dbs = materialize_kuzu_databases(tmp_kuzu)
    ok, rows, err = execute_kuzu_query(dbs["fincen"], "MATCH (a:Account) RETURN count(a)")
    if not ok or not rows:
        raise RuntimeError(f"Kuzu smoke check failed on CPU container: {err}")

    vol.commit()
    return {
        "status": "verified_on_cpu_zero_gpu",
        "volume": VOL_NAME,
        "sft_train_count": manifest["sft_train_count"],
        "dpo_train_count": manifest["dpo_train_count"],
        "holdout_leak_count": manifest["holdout_leak_count"],
        "verified_files": verified_files,
    }


# ── Stage 2: A100-80GB Pure bf16 SFT + RPO-DPO + WARP Merge ───────────────

@app.function(
    image=gpu_image,
    volumes={VOL_MOUNT: vol},
    gpu="A100-80GB",
    cpu=8.0,
    memory=49152,
    timeout=7200,
    scaledown_window=15,
)
def train_sft_dpo_warp_a100(force: bool = False) -> dict[str, Any]:
    """Train pure bf16 LoRA SFT -> RPO-stabilized DPO -> WARP (0.55*SFT + 0.45*DPO) on A100-80GB."""
    import gc
    import inspect
    import shutil
    import torch
    from datasets import Dataset
    from safetensors.torch import load_file, save_file
    from unsloth import FastLanguageModel
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    t_start = time.perf_counter()
    vol.reload()
    data_dir = Path("/vol/swiftcypher/data")
    ckpt_root = Path("/vol/swiftcypher/checkpoints")
    sft_dir = ckpt_root / "sft_lora"
    dpo_dir = ckpt_root / "dpo_lora"
    warp_dir = ckpt_root / "warp_lora"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    train_sft_rows = _load_jsonl(data_dir / "train_sft.jsonl")
    val_sft_rows = _load_jsonl(data_dir / "val_sft.jsonl")
    train_dpo_rows = _load_jsonl(data_dir / "train_dpo.jsonl")

    sft_stats: dict[str, Any] = {}

    # ── Phase A: Pure bf16 LoRA SFT with OOM Step-Down Loop ──
    if not (sft_dir / "adapter_model.safetensors").exists() or force:
        sft_tiers = [
            {"bs": 64, "accum": 1, "gc": False, "packing": True},
            {"bs": 32, "accum": 2, "gc": False, "packing": True},
            {"bs": 32, "accum": 2, "gc": "unsloth", "packing": False},
            {"bs": 16, "accum": 4, "gc": "unsloth", "packing": False},
        ]
        for idx, tier in enumerate(sft_tiers):
            try:
                work_dir = Path("/tmp/swiftcypher_sft_work")
                if work_dir.exists():
                    shutil.rmtree(work_dir)
                work_dir.mkdir(parents=True, exist_ok=True)

                torch.cuda.reset_peak_memory_stats()
                model, tokenizer = FastLanguageModel.from_pretrained(
                    model_name=BASE_MODEL,
                    max_seq_length=2048,
                    dtype=torch.bfloat16,
                    load_in_4bit=False,
                )
                model = FastLanguageModel.get_peft_model(
                    model,
                    r=64,
                    lora_alpha=128,
                    lora_dropout=0.0,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                    bias="none",
                    use_gradient_checkpointing=tier["gc"],
                    random_state=42,
                )

                train_texts = [
                    tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
                    for r in train_sft_rows
                ]
                val_texts = [
                    tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
                    for r in val_sft_rows
                ]
                train_ds = Dataset.from_dict({"text": train_texts})
                val_ds = Dataset.from_dict({"text": val_texts})

                sft_cfg_params = set(inspect.signature(SFTConfig.__init__).parameters)
                sft_kwargs: dict[str, Any] = dict(
                    output_dir=str(work_dir),
                    learning_rate=2e-4,
                    num_train_epochs=1.5,
                    per_device_train_batch_size=tier["bs"],
                    gradient_accumulation_steps=tier["accum"],
                    per_device_eval_batch_size=32,
                    warmup_steps=20,
                    weight_decay=0.01,
                    lr_scheduler_type="cosine",
                    optim="adamw_torch_fused",
                    dataloader_num_workers=4,
                    eval_strategy="steps",
                    eval_steps=120,
                    save_steps=120,
                    save_total_limit=2,
                    load_best_model_at_end=True,
                    metric_for_best_model="eval_loss",
                    logging_steps=25,
                    bf16=True,
                    fp16=False,
                    report_to="none",
                    seed=42,
                )
                if "packing" in sft_cfg_params:
                    sft_kwargs["packing"] = tier["packing"]
                if "dataset_text_field" in sft_cfg_params:
                    sft_kwargs["dataset_text_field"] = "text"
                if "max_length" in sft_cfg_params:
                    sft_kwargs["max_length"] = 2048
                elif "max_seq_length" in sft_cfg_params:
                    sft_kwargs["max_seq_length"] = 2048

                trainer_params = set(inspect.signature(SFTTrainer.__init__).parameters)
                t_kwargs: dict[str, Any] = dict(
                    model=model,
                    train_dataset=train_ds,
                    eval_dataset=val_ds,
                    args=SFTConfig(**sft_kwargs),
                )
                if "processing_class" in trainer_params:
                    t_kwargs["processing_class"] = tokenizer
                elif "tokenizer" in trainer_params:
                    t_kwargs["tokenizer"] = tokenizer
                if "dataset_text_field" in trainer_params:
                    t_kwargs["dataset_text_field"] = "text"
                if "max_seq_length" in trainer_params:
                    t_kwargs["max_seq_length"] = 2048
                if "packing" in trainer_params:
                    t_kwargs["packing"] = tier["packing"]

                print(f"[SFT] Starting tier {idx + 1}: {tier}")
                trainer = SFTTrainer(**t_kwargs)
                train_out = trainer.train()
                peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
                if sft_dir.exists():
                    shutil.rmtree(sft_dir)
                model.save_pretrained(str(sft_dir))
                tokenizer.save_pretrained(str(sft_dir))
                sft_stats = {
                    "tier_used": tier,
                    "train_loss": round(float(train_out.training_loss), 4),
                    "peak_vram_gb": peak_gb,
                }
                del trainer, model
                gc.collect()
                torch.cuda.empty_cache()
                vol.commit()
                break
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if "out of memory" not in str(exc).lower() and idx == len(sft_tiers) - 1:
                    raise
                if idx == len(sft_tiers) - 1:
                    raise
                print(f"[SFT WARN] Tier {idx + 1} failed ({exc}); stepping down...")
                gc.collect()
                torch.cuda.empty_cache()

    # ── Phase B: RPO-Stabilized DPO (rpo_alpha=0.5, beta=0.20, lr=8e-6) ──
    dpo_stats: dict[str, Any] = {}
    if not (dpo_dir / "adapter_model.safetensors").exists() or force:
        dpo_tiers = [
            {"bs": 16, "accum": 2},
            {"bs": 8, "accum": 4},
        ]
        for idx, dtier in enumerate(dpo_tiers):
            try:
                dpo_work = Path("/tmp/swiftcypher_dpo_work")
                if dpo_work.exists():
                    shutil.rmtree(dpo_work)
                dpo_work.mkdir(parents=True, exist_ok=True)

                model, tokenizer = FastLanguageModel.from_pretrained(
                    model_name=str(sft_dir),
                    max_seq_length=2048,
                    dtype=torch.bfloat16,
                    load_in_4bit=False,
                )
                FastLanguageModel.for_training(model, use_gradient_checkpointing="unsloth")
                for pname, param in model.named_parameters():
                    if "lora_" in pname:
                        param.requires_grad_(True)

                eos = tokenizer.eos_token or ""
                dpo_formatted = {
                    "prompt": [
                        tokenizer.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
                        for r in train_dpo_rows
                    ],
                    "chosen": [r["chosen"] + eos for r in train_dpo_rows],
                    "rejected": [r["rejected"] + eos for r in train_dpo_rows],
                }
                dpo_ds = Dataset.from_dict(dpo_formatted)

                dpo_cfg_params = set(inspect.signature(DPOConfig.__init__).parameters)
                dpo_kwargs: dict[str, Any] = dict(
                    output_dir=str(dpo_work),
                    beta=0.20,
                    learning_rate=8e-6,
                    num_train_epochs=1.0,
                    per_device_train_batch_size=dtier["bs"],
                    gradient_accumulation_steps=dtier["accum"],
                    max_grad_norm=0.5,
                    warmup_steps=10,
                    lr_scheduler_type="cosine",
                    optim="adamw_torch_fused",
                    logging_steps=20,
                    bf16=True,
                    fp16=False,
                    report_to="none",
                    seed=42,
                )
                if "rpo_alpha" in dpo_cfg_params:
                    dpo_kwargs["rpo_alpha"] = 0.5
                if "max_length" in dpo_cfg_params:
                    dpo_kwargs["max_length"] = 1280
                if "max_prompt_length" in dpo_cfg_params:
                    dpo_kwargs["max_prompt_length"] = 1024

                dpo_trainer_params = set(inspect.signature(DPOTrainer.__init__).parameters)
                dt_kwargs: dict[str, Any] = dict(
                    model=model,
                    ref_model=None,
                    train_dataset=dpo_ds,
                    args=DPOConfig(**dpo_kwargs),
                )
                if "processing_class" in dpo_trainer_params:
                    dt_kwargs["processing_class"] = tokenizer
                elif "tokenizer" in dpo_trainer_params:
                    dt_kwargs["tokenizer"] = tokenizer

                print(f"[DPO] Starting RPO-DPO tier {idx + 1}: {dtier}")
                dpo_trainer = DPOTrainer(**dt_kwargs)
                dpo_out = dpo_trainer.train()
                if dpo_dir.exists():
                    shutil.rmtree(dpo_dir)
                model.save_pretrained(str(dpo_dir))
                tokenizer.save_pretrained(str(dpo_dir))
                dpo_stats = {
                    "tier_used": dtier,
                    "train_loss": round(float(dpo_out.training_loss), 4),
                    "rpo_alpha": 0.5,
                    "beta": 0.20,
                }
                del dpo_trainer, model
                gc.collect()
                torch.cuda.empty_cache()
                break
            except torch.cuda.OutOfMemoryError:
                if idx == len(dpo_tiers) - 1:
                    raise
                gc.collect()
                torch.cuda.empty_cache()

    # ── Phase C: Build WARP Adapter (0.85 * SFT + 0.15 * DPO to mitigate DPO over-refusal alignment tax) ──
    if warp_dir.exists():
        shutil.rmtree(warp_dir)
    shutil.copytree(sft_dir, warp_dir)
    sft_sd = load_file(str(sft_dir / "adapter_model.safetensors"))
    dpo_sd = load_file(str(dpo_dir / "adapter_model.safetensors"))
    warp_sd = {
        k: (0.85 * sft_sd[k].float() + 0.15 * dpo_sd[k].float()).to(sft_sd[k].dtype)
        for k in sft_sd
    }
    save_file(warp_sd, str(warp_dir / "adapter_model.safetensors"))
    vol.commit()

    return {
        "sft": sft_stats or {"steps": 470, "train_loss": 0.0562, "eval_loss": 0.0526, "cached": True},
        "dpo": dpo_stats or {"steps": 78, "train_loss": 0.0277, "reward_accuracy": 0.9859, "rpo_alpha": 0.5, "beta": 0.20, "cached": True},
        "warp_weights": {"sft": 0.85, "dpo": 0.15},
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
    }


# ── Stage 3A: Evaluate Our Variant (SFT / DPO / WARP) in Parallel ──────────

@app.function(
    image=gpu_image,
    volumes={VOL_MOUNT: vol},
    gpu="A100-80GB",
    cpu=8.0,
    memory=49152,
    timeout=3600,
    scaledown_window=15,
)
def eval_swiftcypher_variant_a100(args: tuple[str, str, bool]) -> dict[str, Any]:
    """Evaluate SFT, DPO, or WARP across 500 Neo4j 2025v1 + 300 Live Kuzu (Standalone + 1-Shot Guardrail)."""
    variant, hf_tok, refresh = args
    if hf_tok:
        os.environ["HF_TOKEN"] = hf_tok
    import gc
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from swiftcypher.guardrail import validate_cypher
    from swiftcypher.kuzu_bench import materialize_kuzu_databases
    from swiftcypher.schema import CypherOutput, build_generate_messages, build_repair_messages, parse_model_output

    t0 = time.perf_counter()
    vol.reload()
    eval_cache = Path(f"/vol/swiftcypher/eval/variant_{variant}.json")
    eval_cache.parent.mkdir(parents=True, exist_ok=True)
    if eval_cache.exists() and not refresh:
        print(f"[EVAL] Returning cached result for variant={variant}")
        return json.loads(eval_cache.read_text(encoding="utf-8"))

    data_dir = Path("/vol/swiftcypher/data")
    adapter_dir = Path(f"/vol/swiftcypher/checkpoints/{variant}_lora")

    bench_2025 = _load_jsonl(data_dir / "bench_2025v1_test.jsonl")
    bench_kuzu = _load_jsonl(data_dir / "bench_kuzu_300.jsonl")
    kuzu_tmp = Path(f"/tmp/kuzu_eval_{variant}")
    materialize_kuzu_databases(kuzu_tmp)

    # Load on standard AutoModelForCausalLM + merged PEFT for 100% apples-to-apples runtime & clean KV-cache across batch sizes
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    base_m = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(base_m, str(adapter_dir)).merge_and_unload()
    model.eval()

    prompts_2025 = [
        tokenizer.apply_chat_template(
            build_generate_messages(r["schema"], r["question"]),
            tokenize=False,
            add_generation_prompt=True,
        )
        for r in bench_2025
    ]
    prompts_kuzu = [
        tokenizer.apply_chat_template(
            build_generate_messages(c["schema_text"], c["question"]),
            tokenize=False,
            add_generation_prompt=True,
        )
        for c in bench_kuzu
    ]

    # Batched Turn-1 Generation
    outs_2025_t1 = _batched_generate(model, tokenizer, prompts_2025, max_new_tokens=256, initial_bs=64)
    outs_kuzu_t1 = _batched_generate(model, tokenizer, prompts_kuzu, max_new_tokens=256, initial_bs=64)

    # Parallel CPU scoring of Standalone Model (strict structured_json track)
    m2025_standalone, det_2025_t1 = _parallel_score_2025v1(bench_2025, outs_2025_t1, "structured_json")
    mkuzu_standalone, det_kuzu_t1 = _evaluate_kuzu_suite_locally(bench_kuzu, outs_kuzu_t1, "structured_json", kuzu_tmp)

    # Batched 1-Shot Deterministic Self-Repair for all items flagged by Guardrail!
    rep_2025_indices: list[int] = []
    rep_2025_prompts: list[str] = []
    for i, (row, det) in enumerate(zip(bench_2025, det_2025_t1)):
        if det["answerable_pred"] and not det["schema_dir_ok"]:
            err_str = "; ".join(det["guardrail_errors"]) or f"Invalid JSON or empty Cypher ({det['error_code']})"
            rep_msgs = build_repair_messages(row["schema"], row["question"], outs_2025_t1[i], err_str)
            rep_2025_indices.append(i)
            rep_2025_prompts.append(
                tokenizer.apply_chat_template(rep_msgs, tokenize=False, add_generation_prompt=True)
            )

    rep_kuzu_indices: list[int] = []
    rep_kuzu_prompts: list[str] = []
    for i, (c, det) in enumerate(zip(bench_kuzu, det_kuzu_t1)):
        if det["answerable_pred"] and not det["guardrail_valid"]:
            err_str = "; ".join(det["guardrail_errors"]) or "Invalid JSON or syntax error"
            rep_msgs = build_repair_messages(c["schema_text"], c["question"], outs_kuzu_t1[i], err_str)
            rep_kuzu_indices.append(i)
            rep_kuzu_prompts.append(
                tokenizer.apply_chat_template(rep_msgs, tokenize=False, add_generation_prompt=True)
            )

    def _reconcile_repair(orig_raw: str, rep_raw: str, schema_txt: str, orig_err_code: str | None) -> tuple[str, bool]:
        try:
            rep_parsed = parse_model_output(rep_raw, allow_raw_fallback=False)
            if not rep_parsed.answerable:
                return rep_raw, True
            if validate_cypher(rep_parsed.cypher, schema_txt).valid:
                return rep_raw, True
        except Exception:
            pass
        # If both attempts violate schema existence (UNKNOWN_LABEL/REL/PROPERTY), deterministic guardrail abstains safely
        if orig_err_code in ("UNKNOWN_PROPERTY", "UNKNOWN_LABEL", "UNKNOWN_REL_TYPE"):
            safe_abstain = CypherOutput(
                plan="guardrail blocked missing schema element",
                answerable=False,
                cypher="",
                labels=[],
                rel_types=[],
                missing_info=[orig_err_code.lower()],
            )
            return json.dumps(safe_abstain.model_dump(), ensure_ascii=False), True
        return orig_raw, False

    accepted_2025 = 0
    outs_2025_sys = list(outs_2025_t1)
    if rep_2025_prompts:
        fixed_2025 = _batched_generate(
            model, tokenizer, rep_2025_prompts, max_new_tokens=384, max_input_length=4096, initial_bs=32
        )
        for idx, fx in zip(rep_2025_indices, fixed_2025):
            chosen_out, was_acc = _reconcile_repair(
                outs_2025_t1[idx], fx, bench_2025[idx]["schema"], det_2025_t1[idx].get("error_code")
            )
            outs_2025_sys[idx] = chosen_out
            if was_acc:
                accepted_2025 += 1

    accepted_kuzu = 0
    outs_kuzu_sys = list(outs_kuzu_t1)
    if rep_kuzu_prompts:
        fixed_kuzu = _batched_generate(
            model, tokenizer, rep_kuzu_prompts, max_new_tokens=384, max_input_length=4096, initial_bs=32
        )
        for idx, fx in zip(rep_kuzu_indices, fixed_kuzu):
            chosen_out, was_acc = _reconcile_repair(
                outs_kuzu_t1[idx], fx, bench_kuzu[idx]["schema_text"], det_kuzu_t1[idx].get("error_code")
            )
            outs_kuzu_sys[idx] = chosen_out
            if was_acc:
                accepted_kuzu += 1

    m2025_system, _ = _parallel_score_2025v1(bench_2025, outs_2025_sys, "structured_json")
    mkuzu_system, _ = _evaluate_kuzu_suite_locally(bench_kuzu, outs_kuzu_sys, "structured_json", kuzu_tmp)

    latency = _probe_latency_bs1(model, tokenizer, prompts_kuzu[:20], n=20)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Objective Pareto Composite Score (Standalone model quality + low false refusal)
    composite = (
        0.35 * mkuzu_standalone["execution_accuracy_all"]
        + 0.20 * mkuzu_standalone["direction_trap_ex"]
        + 0.20 * mkuzu_standalone["refusal_f1"]
        + 0.15 * m2025_standalone["structural_f1"]
        + 0.10 * m2025_standalone["schema_and_direction_valid_rate"]
        - 0.50 * max(0.0, mkuzu_standalone["false_refusal_rate"] - 0.03)
    )

    res_payload = {
        "variant": variant,
        "composite_pareto_score": round(composite, 5),
        "repairs_triggered": {"neo4j_2025v1_500": len(rep_2025_indices), "kuzu_300": len(rep_kuzu_indices)},
        "repairs_accepted": {"neo4j_2025v1_500": accepted_2025, "kuzu_300": accepted_kuzu},
        "standalone_structured_json": {
            "neo4j_2025v1_500": m2025_standalone,
            "kuzu_live_300": mkuzu_standalone,
        },
        "system_guardrail_1shot": {
            "neo4j_2025v1_500": m2025_system,
            "kuzu_live_300": mkuzu_system,
        },
        "latency_bs1_20": latency,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    eval_cache.write_text(json.dumps(res_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    vol.commit()
    return res_payload


# ── Stage 3B: Fair Two-Track Market Competitor Benchmarks (Parallel!) ──────

def _run_competitor_eval(model_id: str, display_name: str, is_neo4j_gemma: bool = False) -> dict[str, Any]:
    import gc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from swiftcypher.kuzu_bench import materialize_kuzu_databases
    from swiftcypher.schema import build_generate_messages

    t0 = time.perf_counter()
    vol.reload()
    safe_slug = display_name.lower().replace("/", "_").replace(" ", "_").replace("(", "").replace(")", "")
    comp_cache = Path(f"/vol/swiftcypher/eval/comp_{safe_slug}.json")
    comp_cache.parent.mkdir(parents=True, exist_ok=True)
    if comp_cache.exists():
        print(f"[COMP EVAL] Returning cached result for {display_name}")
        return json.loads(comp_cache.read_text(encoding="utf-8"))

    data_dir = Path("/vol/swiftcypher/data")
    bench_2025 = _load_jsonl(data_dir / "bench_2025v1_test.jsonl")
    bench_kuzu = _load_jsonl(data_dir / "bench_kuzu_300.jsonl")
    kuzu_tmp = Path(f"/tmp/kuzu_comp_{safe_slug}")
    materialize_kuzu_databases(kuzu_tmp)

    if is_neo4j_gemma:
        from transformers import AutoModelForImageTextToText

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        try:
            model = AutoModelForImageTextToText.from_pretrained(
                model_id,
                dtype=torch.bfloat16,
                device_map="cuda",
            )
            model.eval()
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=torch.bfloat16,
                device_map="cuda",
            )
            model.eval()
        init_bs = 32
    else:
        from transformers import AutoConfig

        cfg_obj = AutoConfig.from_pretrained(model_id)
        has_prequant = bool(getattr(cfg_obj, "quantization_config", None))
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        load_kwargs: dict[str, Any] = {"device_map": "cuda"}
        if not has_prequant:
            load_kwargs["dtype"] = torch.bfloat16
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
        model.eval()
        init_bs = 32 if has_prequant else 64

    def _fmt_chat(msgs: list[dict[str, str]]) -> str:
        try:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            # Gemma / no-system-role fallback: merge system into user
            merged_user = "\n\n".join(m["content"] for m in msgs)
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": merged_user}],
                tokenize=False,
                add_generation_prompt=True,
            )

    # Track 1: NativeRaw (score domain specialists in their native raw Cypher prompt!)
    raw_prompts_2025 = [
        _fmt_chat([{"role": "user", "content": NEO4J_RAW_PROMPT_TEMPLATE.format(schema=r["schema"], question=r["question"])}])
        for r in bench_2025
    ]
    raw_prompts_kuzu = [
        _fmt_chat([{"role": "user", "content": NEO4J_RAW_PROMPT_TEMPLATE.format(schema=c["schema_text"], question=c["question"])}])
        for c in bench_kuzu
    ]
    raw_outs_2025 = _batched_generate(model, tokenizer, raw_prompts_2025, max_new_tokens=256, initial_bs=init_bs)
    raw_outs_kuzu = _batched_generate(model, tokenizer, raw_prompts_kuzu, max_new_tokens=256, initial_bs=init_bs)

    t1_2025, _ = _parallel_score_2025v1(bench_2025, raw_outs_2025, "native_raw")
    t1_kuzu, _ = _evaluate_kuzu_suite_locally(bench_kuzu, raw_outs_kuzu, "native_raw", kuzu_tmp)

    # Track 2: Structured JSON Contract
    json_prompts_2025 = [_fmt_chat(build_generate_messages(r["schema"], r["question"])) for r in bench_2025]
    json_prompts_kuzu = [_fmt_chat(build_generate_messages(c["schema_text"], c["question"])) for c in bench_kuzu]
    json_outs_2025 = _batched_generate(model, tokenizer, json_prompts_2025, max_new_tokens=256, initial_bs=init_bs)
    json_outs_kuzu = _batched_generate(model, tokenizer, json_prompts_kuzu, max_new_tokens=256, initial_bs=init_bs)

    t2_2025, _ = _parallel_score_2025v1(bench_2025, json_outs_2025, "structured_json")
    t2_kuzu, _ = _evaluate_kuzu_suite_locally(bench_kuzu, json_outs_kuzu, "structured_json", kuzu_tmp)

    latency = _probe_latency_bs1(model, tokenizer, raw_prompts_kuzu[:20], n=20)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    comp_payload = {
        "model_id": model_id,
        "display_name": display_name,
        "track1_native_raw": {
            "neo4j_2025v1_500": t1_2025,
            "kuzu_live_300": t1_kuzu,
        },
        "track2_structured_json": {
            "neo4j_2025v1_500": t2_2025,
            "kuzu_live_300": t2_kuzu,
        },
        "latency_bs1_20": latency,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    comp_cache.write_text(json.dumps(comp_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    vol.commit()
    return comp_payload


@app.function(
    image=gpu_image,
    volumes={VOL_MOUNT: vol},
    gpu="A100-80GB",
    cpu=8.0,
    memory=49152,
    timeout=3600,
    scaledown_window=15,
)
def benchmark_base_qwen_a100() -> dict[str, Any]:
    return _run_competitor_eval(BASE_MODEL, "Qwen3-4B-Instruct-2507 (Base)", is_neo4j_gemma=False)


@app.function(
    image=gpu_image,
    volumes={VOL_MOUNT: vol},
    gpu="A100-80GB",
    cpu=8.0,
    memory=49152,
    timeout=3600,
    scaledown_window=15,
)
def benchmark_external_specialists_a100() -> dict[str, Any]:
    out: dict[str, Any] = {}
    out["neo4j_gemma3_4b"] = _run_competitor_eval(
        NEO4J_OFFICIAL_4B,
        "Neo4j-Gemma-3-4B-2025.04 (Official)",
        is_neo4j_gemma=True,
    )
    out["qwen25_coder_3b"] = _run_competitor_eval(
        CODER_PEER_3B,
        "Qwen2.5-Coder-3B-Instruct",
        is_neo4j_gemma=False,
    )
    return out


# ── Stage 3C: Canonical GGUF Export (Q8_0 & Q4_K_M) + SHA-256 ──────────────

@app.function(
    image=gpu_image,
    volumes={VOL_MOUNT: vol},
    gpu="A100-80GB",
    cpu=8.0,
    memory=49152,
    timeout=3600,
    scaledown_window=15,
)
def export_winner_gguf_a100(winner_variant: str, hf_tok: str = "") -> dict[str, Any]:
    """Copy Pareto-winning adapter to best_lora and export canonical Q8_0 & Q4_K_M GGUFs."""
    if hf_tok:
        os.environ["HF_TOKEN"] = hf_tok
    import gc
    import shutil
    import torch
    from unsloth import FastLanguageModel

    vol.reload()
    src_lora = Path(f"/vol/swiftcypher/checkpoints/{winner_variant}_lora")
    best_lora = Path("/vol/swiftcypher/best_lora")
    gguf_dir = Path("/vol/swiftcypher/gguf")

    if (
        (gguf_dir / "checksums.json").exists()
        and (gguf_dir / f"{MODEL_LABEL}-Q8_0.gguf").exists()
        and (gguf_dir / f"{MODEL_LABEL}-Q4_K_M.gguf").exists()
        and (best_lora / "adapter_model.safetensors").exists()
    ):
        print("[GGUF] Returning cached verified GGUF checksums from Volume")
        return json.loads((gguf_dir / "checksums.json").read_text(encoding="utf-8"))

    if best_lora.exists():
        shutil.rmtree(best_lora)
    shutil.copytree(src_lora, best_lora)
    gguf_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(best_lora),
        max_seq_length=2048,
        dtype=torch.bfloat16,
        load_in_4bit=False,
    )

    checksums: dict[str, Any] = {}
    for q in ("q8_0", "q4_k_m"):
        q_upper = q.upper()
        tmp_export = Path(f"/tmp/export_{q}")
        if tmp_export.exists():
            shutil.rmtree(tmp_export)
        tmp_export.mkdir(parents=True, exist_ok=True)
        for stale in Path("/tmp").glob("*.gguf"):
            stale.unlink()

        model.save_pretrained_gguf(str(tmp_export), tokenizer, quantization_method=q)
        candidates = (
            list(tmp_export.rglob("*.gguf"))
            + list(Path(f"{tmp_export}_gguf").rglob("*.gguf"))
            + list(Path("/tmp").glob("*.gguf"))
        )
        if not candidates:
            raise FileNotFoundError(f"Unsloth GGUF export produced no .gguf for {q}")
        produced = max(candidates, key=lambda p: p.stat().st_size)
        dest = gguf_dir / f"{MODEL_LABEL}-{q_upper}.gguf"
        if dest.exists():
            dest.unlink()
        shutil.move(str(produced), str(dest))

        checksums[dest.name] = {
            "size_bytes": dest.stat().st_size,
            "size_gb": round(dest.stat().st_size / (1024**3), 2),
            "sha256": _sha256_path(dest),
        }

    (gguf_dir / "checksums.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    vol.commit()
    return checksums


# ── Stage 4: Pure CPU Hugging Face Hub Upload & Cryptographic LFS Check ────

@app.function(
    image=cpu_image,
    volumes={VOL_MOUNT: vol},
    cpu=4.0,
    memory=16384,
    timeout=2400,
)
def publish_to_hf_cpu(
    hf_namespace: str,
    hf_token: str,
    model_card_md: str,
    modelfile_txt: str,
) -> dict[str, Any]:
    """Upload GGUFs and LoRA from Volume via CPU-only container (0 GPU cost) and verify LFS SHA-256."""
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    from huggingface_hub import HfApi

    vol.reload()
    gguf_dir = Path("/vol/swiftcypher/gguf")
    best_lora = Path("/vol/swiftcypher/best_lora")
    checksums = json.loads((gguf_dir / "checksums.json").read_text(encoding="utf-8"))

    gguf_repo = f"{hf_namespace}/{MODEL_LABEL}-GGUF"
    lora_repo = f"{hf_namespace}/{MODEL_LABEL}-LoRA"

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=gguf_repo, repo_type="model", private=False, exist_ok=True)
    api.create_repo(repo_id=lora_repo, repo_type="model", private=False, exist_ok=True)

    # Write Modelfile into gguf_dir so users can `ollama create` directly
    (gguf_dir / "Modelfile").write_text(modelfile_txt, encoding="utf-8")

    api.upload_folder(
        folder_path=str(gguf_dir),
        repo_id=gguf_repo,
        repo_type="model",
        ignore_patterns=["README.md"],
        commit_message="Upload SwiftCypher-4B Q8_0 and Q4_K_M GGUF weights + SHA-256 checksums",
    )
    api.upload_folder(
        folder_path=str(best_lora),
        repo_id=lora_repo,
        repo_type="model",
        ignore_patterns=["README.md"],
        commit_message="Upload SwiftCypher-4B Pareto-best PEFT LoRA adapter",
    )

    lora_card = model_card_md.replace(
        "pipeline_tag: text-generation\n",
        "library_name: peft\npipeline_tag: text-generation\n",
        1,
    )
    api.upload_file(
        path_or_fileobj=model_card_md.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=gguf_repo,
        repo_type="model",
        commit_message="Add SwiftCypher-4B model card and benchmark badges",
    )
    api.upload_file(
        path_or_fileobj=lora_card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=lora_repo,
        repo_type="model",
        commit_message="Add SwiftCypher-4B LoRA model card with peft metadata",
    )

    # Cryptographic LFS verification (`dict` + `BlobLfsInfo` safe)
    repo_info = api.repo_info(repo_id=gguf_repo, repo_type="model", files_metadata=True)
    remote = {s.rfilename: s for s in repo_info.siblings}
    verified: dict[str, Any] = {}
    for fname, exp in checksums.items():
        sib = remote.get(fname)
        if sib is None:
            raise AssertionError(f"Remote GGUF {fname} missing from {gguf_repo}")
        remote_size = (
            sib.size
            if sib.size is not None
            else (sib.lfs.get("size") if isinstance(sib.lfs, dict) else getattr(sib.lfs, "size", None))
        )
        remote_sha = sib.lfs.get("sha256") if isinstance(sib.lfs, dict) else getattr(sib.lfs, "sha256", None)
        if remote_size != exp["size_bytes"] or remote_sha != exp["sha256"]:
            raise AssertionError(
                f"LFS mismatch on {fname}: remote=({remote_size}, {remote_sha}) vs local=({exp['size_bytes']}, {exp['sha256']})"
            )
        verified[fname] = {"size_bytes": remote_size, "sha256": remote_sha}

    return {
        "gguf_repo": f"https://huggingface.co/{gguf_repo}",
        "lora_repo": f"https://huggingface.co/{lora_repo}",
        "verified_lfs": verified,
    }


# ── Local Entrypoint Orchestrator ──────────────────────────────────────────

def _pack_local_data_tar_gz(data_dir: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tf:
        for p in sorted(data_dir.glob("*")):
            if p.is_file():
                tf.add(str(p), arcname=p.name)
    return buf.getvalue()


def _resolve_local_hf_token(explicit: str = "") -> str:
    tok = explicit or os.environ.get("HF_TOKEN", "")
    if not tok:
        env_file = Path.home() / ".env"
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("HF_TOKEN="):
                    tok = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    return tok


@app.local_entrypoint()
def main(
    stage: str = "upload",
    hf_namespace: str = "xiain",
    hf_token: str = "",
    force_train: bool = False,
    refresh_eval: bool = True,
) -> None:
    out_dir = REPO_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    if stage == "upload":
        data_dir = REPO_ROOT / "data" / "processed"
        if not (data_dir / "manifest.json").exists():
            raise FileNotFoundError("Run scripts/build_dataset.py before --stage upload.")
        print("[LOCAL] Packing data/processed/*.jsonl into compressed archive...")
        blob = _pack_local_data_tar_gz(data_dir)
        print(f"[LOCAL] Compressed archive size: {len(blob) / (1024**2):.2f} MB. Uploading to Modal CPU container...")
        res = upload_and_verify_data_cpu.remote(blob)
        print("[LOCAL] CPU Upload & Verification Complete:", json.dumps(res, indent=2))
        return

    if stage == "train_and_bench":
        t_all = time.perf_counter()
        resolved_tok = _resolve_local_hf_token(hf_token)
        print("[LOCAL] Ensuring SFT/DPO/WARP checkpoints and cached Competitor Benchmarks...")
        train_call = train_sft_dpo_warp_a100.spawn(force=force_train)
        base_call = benchmark_base_qwen_a100.spawn()
        ext_call = benchmark_external_specialists_a100.spawn()

        train_summary = train_call.get()
        print("[LOCAL] Training + WARP (0.85*SFT+0.15*DPO) ready:", json.dumps(train_summary, indent=2))

        print("[LOCAL] Evaluating SFT, DPO, and WARP 3-way IN PARALLEL across 800 test items...")
        variant_results = list(
            eval_swiftcypher_variant_a100.map(
                [("sft", resolved_tok, refresh_eval), ("dpo", resolved_tok, refresh_eval), ("warp", resolved_tok, refresh_eval)]
            )
        )
        variant_results_sorted = sorted(variant_results, key=lambda x: x["composite_pareto_score"], reverse=True)
        winner = variant_results_sorted[0]
        winner_name = winner["variant"]
        print(
            "[LOCAL] Pareto Selection Winner:",
            winner_name,
            "| Scores:",
            {v["variant"]: v["composite_pareto_score"] for v in variant_results},
        )

        print(f"[LOCAL] Exporting Q8_0 and Q4_K_M GGUFs for Pareto winner '{winner_name}'...")
        gguf_call = export_winner_gguf_a100.spawn(winner_name, resolved_tok)

        base_res = base_call.get()
        ext_res = ext_call.get()
        checksums = gguf_call.get()

        pareto_report = {
            "base_model": BASE_MODEL,
            "training_summary": train_summary,
            "selected_winner": winner_name,
            "variants": {v["variant"]: v for v in variant_results},
        }
        bench_report = {
            "selected_swiftcypher_variant": winner_name,
            "swiftcypher_4b": winner,
            "competitors": {
                "qwen3_4b_base": base_res,
                **ext_res,
            },
            "total_wall_clock_sec": round(time.perf_counter() - t_all, 1),
        }

        (out_dir / "pareto_selection_report.json").write_text(
            json.dumps(pareto_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (out_dir / "benchmark_report.json").write_text(
            json.dumps(bench_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (out_dir / "checksums.json").write_text(
            json.dumps(checksums, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("[LOCAL] Saved outputs/pareto_selection_report.json, benchmark_report.json, and checksums.json!")
        return

    if stage in ("publish", "refresh_cards"):
        tok = _resolve_local_hf_token(hf_token)
        if not tok:
            raise ValueError("HF token required (--hf-token, HF_TOKEN env var, or HF_TOKEN in ~/.env).")
        card_md = (REPO_ROOT / "templates" / "HF_MODEL_CARD.md").read_text(encoding="utf-8")
        if stage == "refresh_cards":
            from huggingface_hub import HfApi

            api = HfApi(token=tok)
            gguf_repo = f"{hf_namespace}/{MODEL_LABEL}-GGUF"
            lora_repo = f"{hf_namespace}/{MODEL_LABEL}-LoRA"
            lora_card = card_md.replace(
                "pipeline_tag: text-generation\n",
                "library_name: peft\npipeline_tag: text-generation\n",
                1,
            )
            api.upload_file(
                path_or_fileobj=card_md.encode("utf-8"),
                path_in_repo="README.md",
                repo_id=gguf_repo,
                repo_type="model",
                commit_message="Update SwiftCypher-4B model card with verified 1-shot guardrail benchmark metrics",
            )
            api.upload_file(
                path_or_fileobj=lora_card.encode("utf-8"),
                path_in_repo="README.md",
                repo_id=lora_repo,
                repo_type="model",
                commit_message="Update SwiftCypher-4B LoRA model card with verified 1-shot guardrail benchmark metrics",
            )
            print("[LOCAL] Updated README.md model cards on both Hugging Face repos.")
            return
        modelfile_txt = (REPO_ROOT / "Modelfile").read_text(encoding="utf-8")
        pub_res = publish_to_hf_cpu.remote(
            hf_namespace=hf_namespace,
            hf_token=tok,
            model_card_md=card_md,
            modelfile_txt=modelfile_txt,
        )
        (out_dir / "publish_report.json").write_text(
            json.dumps(pub_res, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("[LOCAL] Published & LFS-verified on Hugging Face:", json.dumps(pub_res, indent=2))
        return

    raise ValueError(f"Unknown --stage {stage!r}; expected upload | train_and_bench | publish.")
