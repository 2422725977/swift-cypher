#!/usr/bin/env python3
"""Run official Hugging Face Hub Benchmarks (IFStruct v1.0 & IFBench) on SwiftCypher-4B.

Strict CPU-First / GPU-Inference-Only Architecture:
1. CPU Stage 1 (`prep_hf_eval_cpu`, 0 GPU cost): Validates & stages 2,000 IFStruct v1.0
   prompts + 300 IFBench_test prompts and smoke-tests both official validators.
2. GPU Stage 2 (`generate_hf_eval_gpu`, A100-80GB, scaledown_window=15): Merges
   `/vol/swiftcypher/best_lora` onto `Qwen/Qwen3-4B-Instruct-2507` and runs high-throughput
   continuous-batched `vLLM` greedy decoding (`temperature=0.0`), then exits immediately.
3. CPU Stage 3 (`score_hf_eval_cpu`, 8 CPU cores, 0 GPU cost): Runs official
   `Liquid4All/ifstruct` and `allenai/IFBench` validators and emits `.eval_results/*.yaml`
   compatible audit metrics.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
VOL_NAME = "swiftcypher-vol"
VOL_MOUNT = "/vol"
BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"

IFSTRUCT_DATASET_ID = "LiquidAI/ifstruct-v1.0"
IFSTRUCT_REVISION = "2e342ca5f2673fb1287411fdbadcdfde82b35682"
IFBENCH_DATASET_ID = "allenai/IFBench_test"
IFBENCH_REVISION = "ed7c12452594b7028b15807b86d3938150b663ae"

app = modal.App("swiftcypher-4b-hf-official-eval")
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

cpu_eval_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "PyYAML>=6.0",
        "python-dotenv>=1.0.1",
        "requests>=2.31.0",
        "absl-py",
        "langdetect",
        "nltk",
        "immutabledict",
        "spacy",
        "emoji",
        "syllapy>=0.8.0",
    )
    .run_commands(
        "git clone --depth 1 https://github.com/Liquid4All/ifstruct.git /opt/ifstruct",
        "pip install --no-deps -e /opt/ifstruct",
        "git clone --depth 1 https://github.com/allenai/IFBench.git /opt/IFBench",
        "python -m spacy download en_core_web_sm",
        "python -c \"import nltk; [nltk.download(x, quiet=True) for x in ('punkt', 'punkt_tab', 'stopwords', 'averaged_perceptron_tagger_eng')]\"",
    )
    .pip_install("huggingface_hub>=0.30", "hf-xet")
    .env({"PYTHONPATH": "/opt/IFBench", "HF_XET_HIGH_PERFORMANCE": "1"})
)

gpu_vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "vllm>=0.8.5",
        "peft>=0.15.0",
        "accelerate>=1.4.0",
        "safetensors",
        "huggingface_hub>=0.25",
        "hf_transfer",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        }
    )
)


@app.function(
    image=cpu_eval_image,
    cpu=4.0,
    memory=8192,
    timeout=600,
    volumes={VOL_MOUNT: vol},
)
def prep_hf_eval_cpu(hf_token: str = "") -> dict[str, Any]:
    """CPU-only Stage 1: Cache base model weights on CPU & smoke-test validators before touching GPU."""
    import os
    import shutil
    from huggingface_hub import snapshot_download

    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    sys.path.insert(0, "/opt/IFBench")
    import evaluation_lib
    from ifstruct.dataset import load_examples
    from ifstruct.validator import validate_response

    vol.reload()
    eval_dir = Path(VOL_MOUNT) / "swiftcypher" / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    lora_dir = Path(VOL_MOUNT) / "swiftcypher" / "best_lora"
    if not (lora_dir / "adapter_config.json").exists():
        raise FileNotFoundError(f"Missing trained adapter at {lora_dir}")

    base_cache_dir = Path(VOL_MOUNT) / "swiftcypher" / "base_model_qwen3_4b"
    index_file = base_cache_dir / "model.safetensors.index.json"
    cache_complete = False
    if (base_cache_dir / "config.json").exists() and index_file.exists():
        idx_data = json.loads(index_file.read_text(encoding="utf-8"))
        shard_names = set(idx_data.get("weight_map", {}).values())
        cache_complete = bool(shard_names) and all((base_cache_dir / s).exists() for s in shard_names)

    if not cache_complete:
        shutil.rmtree(base_cache_dir, ignore_errors=True)
        t_dl = time.perf_counter()
        print(f"[CPU] Downloading {BASE_MODEL} via Xet 10Gbps to {base_cache_dir} (0 GPU cost) ...", flush=True)
        snapshot_download(
            repo_id=BASE_MODEL,
            local_dir=str(base_cache_dir),
            token=hf_token or None,
        )
        print(f"[CPU] Cached {BASE_MODEL} on Volume in {time.perf_counter() - t_dl:.1f}s.", flush=True)

    ifstruct_examples = load_examples("/opt/ifstruct/data/test.jsonl")
    ifbench_inputs = evaluation_lib.read_prompt_list("/opt/IFBench/data/IFBench_test.jsonl")
    for inp in ifbench_inputs:
        inp.kwargs = [{k: v for k, v in kw.items() if v is not None} for kw in inp.kwargs]

    # Smoke-test validators across all IFBench prompts & sample IFStruct prompts before touching GPU
    for ex in ifstruct_examples[:5]:
        _ = validate_response(
            response="[]",
            json_schema=ex.json_schema,
            top_level_count=ex.top_level_count,
            require_no_commentary=ex.require_no_commentary,
            output_format=ex.output_format,
            top_level_key=ex.top_level_key,
            require_wrapper_key=ex.require_wrapper_key,
            require_code_block=ex.require_code_block,
        )
    for ib in copy.deepcopy(ifbench_inputs):
        _ = evaluation_lib.test_instruction_following_strict(ib, {ib.prompt: "Test response."})
        _ = evaluation_lib.test_instruction_following_loose(ib, {ib.prompt: "Test response."})

    staged = {
        "ifstruct_prompts": [{"seed": ex.seed, "prompt": ex.prompt} for ex in ifstruct_examples],
        "ifbench_prompts": [{"key": str(inp.key), "prompt": inp.prompt} for inp in ifbench_inputs],
    }
    prompts_path = eval_dir / "hf_official_prompts.json"
    prompts_path.write_text(json.dumps(staged, ensure_ascii=False), encoding="utf-8")
    vol.commit()
    return {
        "ifstruct_count": len(ifstruct_examples),
        "ifbench_count": len(ifbench_inputs),
        "prompts_path": str(prompts_path),
    }


NUM_GPU_SHARDS = 8


@app.function(
    image=gpu_vllm_image,
    gpu="A100-80GB",
    cpu=4.0,
    memory=32768,
    timeout=600,
    scaledown_window=5,
    volumes={VOL_MOUNT: vol},
)
def merge_lora_once_gpu() -> dict[str, Any]:
    """Merge base Qwen3-4B + best_lora once onto Volume so parallel vLLM shards start immediately."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    vol.reload()
    merged_dir = Path(VOL_MOUNT) / "swiftcypher" / "merged_bf16"
    idx_file = merged_dir / "model.safetensors.index.json"
    if (merged_dir / "config.json").exists() and (
        (merged_dir / "model.safetensors").exists() or idx_file.exists()
    ):
        return {"cached": True, "merged_dir": str(merged_dir)}

    t0 = time.perf_counter()
    base_local_dir = Path(VOL_MOUNT) / "swiftcypher" / "base_model_qwen3_4b"
    lora_dir = Path(VOL_MOUNT) / "swiftcypher" / "best_lora"
    merged_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(str(base_local_dir), local_files_only=True)
    try:
        base = AutoModelForCausalLM.from_pretrained(
            str(base_local_dir), dtype=torch.bfloat16, device_map="cuda", local_files_only=True
        )
    except TypeError:
        base = AutoModelForCausalLM.from_pretrained(
            str(base_local_dir), torch_dtype=torch.bfloat16, device_map="cuda", local_files_only=True
        )
    merged = PeftModel.from_pretrained(base, str(lora_dir)).merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tok.save_pretrained(str(merged_dir))
    vol.commit()
    return {"cached": False, "merged_dir": str(merged_dir), "elapsed_sec": round(time.perf_counter() - t0, 2)}


@app.function(
    image=gpu_vllm_image,
    gpu="A100-80GB",
    cpu=8.0,
    memory=65536,
    timeout=2400,
    scaledown_window=5,
    max_containers=NUM_GPU_SHARDS,
    volumes={VOL_MOUNT: vol},
)
def generate_eval_shard_gpu(shard_id: int) -> dict[str, Any]:
    """Parallel GPU Shard: Run vLLM continuous batching on 1/8th of the 2,300 prompts (~288 prompts)."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    vol.reload()
    eval_dir = Path(VOL_MOUNT) / "swiftcypher" / "eval"
    shards_dir = eval_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    shard_path = shards_dir / f"shard_{shard_id:02d}.json"
    if shard_path.exists():
        cached = json.loads(shard_path.read_text(encoding="utf-8"))
        return {
            "shard_id": shard_id,
            "cached": True,
            "ifstruct_count": len(cached["ifstruct_responses"]),
            "ifbench_count": len(cached["ifbench_responses"]),
        }

    prompts_data = json.loads((eval_dir / "hf_official_prompts.json").read_text(encoding="utf-8"))
    ifstruct_slice = prompts_data["ifstruct_prompts"][shard_id::NUM_GPU_SHARDS]
    ifbench_slice = prompts_data["ifbench_prompts"][shard_id::NUM_GPU_SHARDS]

    merged_dir = Path(VOL_MOUNT) / "swiftcypher" / "merged_bf16"
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(merged_dir), local_files_only=True)
    llm = LLM(
        model=str(merged_dir),
        dtype="bfloat16",
        max_model_len=8192,
        gpu_memory_utilization=0.92,
        trust_remote_code=True,
    )

    all_raw_prompts: list[str] = []
    for item in ifstruct_slice:
        all_raw_prompts.append(
            tok.apply_chat_template(
                [{"role": "user", "content": item["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    for item in ifbench_slice:
        all_raw_prompts.append(
            tok.apply_chat_template(
                [{"role": "user", "content": item["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
        )

    sampling_params = SamplingParams(temperature=0.0, max_tokens=4096)
    t_gen = time.perf_counter()
    print(f"[Shard {shard_id}] Generating {len(all_raw_prompts)} prompts ...", flush=True)
    outputs = llm.generate(all_raw_prompts, sampling_params)
    gen_sec = time.perf_counter() - t_gen

    n_ifs = len(ifstruct_slice)
    ifstruct_responses = [
        {"seed": ifstruct_slice[i]["seed"], "response": outputs[i].outputs[0].text}
        for i in range(n_ifs)
    ]
    ifbench_responses = [
        {
            "key": ifbench_slice[j]["key"],
            "prompt": ifbench_slice[j]["prompt"],
            "response": outputs[n_ifs + j].outputs[0].text,
        }
        for j in range(len(ifbench_slice))
    ]

    shard_payload = {
        "shard_id": shard_id,
        "generation_sec": round(gen_sec, 2),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "ifstruct_responses": ifstruct_responses,
        "ifbench_responses": ifbench_responses,
    }
    shard_path.write_text(json.dumps(shard_payload, ensure_ascii=False), encoding="utf-8")
    vol.commit()
    print(f"[Shard {shard_id}] Done in {gen_sec:.1f}s generation.", flush=True)
    return {
        "shard_id": shard_id,
        "cached": False,
        "ifstruct_count": len(ifstruct_responses),
        "ifbench_count": len(ifbench_responses),
        "generation_sec": round(gen_sec, 2),
    }


def _validate_ifstruct_chunk(chunk: list[tuple[dict[str, Any], str]]) -> list[dict[str, Any]]:
    from ifstruct.eval import EvalResult
    from ifstruct.validator import validate_response

    out: list[dict[str, Any]] = []
    for ex_dict, resp_text in chunk:
        val = validate_response(
            response=resp_text,
            json_schema=ex_dict["json_schema"],
            top_level_count=ex_dict["top_level_count"],
            require_no_commentary=ex_dict["require_no_commentary"],
            output_format=ex_dict["output_format"],
            top_level_key=ex_dict["top_level_key"],
            require_wrapper_key=ex_dict["require_wrapper_key"],
            require_code_block=ex_dict["require_code_block"],
        )
        res = EvalResult(
            seed=ex_dict["seed"],
            model="SwiftCypher-4B",
            passed=val.passed,
            score=val.score,
            errors=val.errors,
            details=val.details,
            prompt="",
            response="",
            latency_ms=0.0,
            output_format=ex_dict["output_format"],
            entity_type=ex_dict["entity_type"],
            require_wrapper_key=ex_dict["require_wrapper_key"],
        )
        out.append(
            {
                "seed": res.seed,
                "passed": res.passed,
                "score": res.score,
                "errors": res.errors,
                "details": res.details,
                "output_format": res.output_format,
                "entity_type": res.entity_type,
                "require_wrapper_key": res.require_wrapper_key,
            }
        )
    return out


@app.function(
    image=cpu_eval_image,
    cpu=8.0,
    memory=16384,
    timeout=900,
    volumes={VOL_MOUNT: vol},
)
def score_hf_eval_cpu() -> dict[str, Any]:
    """CPU-only Stage 3: Score all 2,000 IFStruct + 300 IFBench responses using official validators."""
    from dataclasses import asdict
    sys.path.insert(0, "/opt/IFBench")
    import evaluation_lib
    from ifstruct.dataset import load_examples
    from ifstruct.eval import EvalResult, build_summary

    t0 = time.perf_counter()
    vol.reload()
    eval_dir = Path(VOL_MOUNT) / "swiftcypher" / "eval"
    shards_dir = eval_dir / "shards"
    all_ifstruct_resps: list[dict[str, Any]] = []
    all_ifbench_resps: list[dict[str, Any]] = []
    max_gen_sec = 0.0
    for sid in range(NUM_GPU_SHARDS):
        sp = json.loads((shards_dir / f"shard_{sid:02d}.json").read_text(encoding="utf-8"))
        all_ifstruct_resps.extend(sp["ifstruct_responses"])
        all_ifbench_resps.extend(sp["ifbench_responses"])
        max_gen_sec = max(max_gen_sec, float(sp.get("generation_sec", 0.0)))
    raw = {
        "generation_sec": max_gen_sec,
        "ifstruct_responses": all_ifstruct_resps,
        "ifbench_responses": all_ifbench_resps,
    }

    # 1. Official IFStruct v1.0 validation across 8 CPU workers
    ifstruct_examples = load_examples("/opt/ifstruct/data/test.jsonl")
    resp_by_seed = {item["seed"]: item["response"] for item in raw["ifstruct_responses"]}
    pairs = [(asdict(ex), resp_by_seed[ex.seed]) for ex in ifstruct_examples]
    chunk_size = 250
    chunks = [pairs[i : i + chunk_size] for i in range(0, len(pairs), chunk_size)]

    eval_results: list[EvalResult] = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for chunk_out in pool.map(_validate_ifstruct_chunk, chunks):
            for r in chunk_out:
                eval_results.append(
                    EvalResult(
                        seed=r["seed"],
                        model="SwiftCypher-4B",
                        passed=r["passed"],
                        score=r["score"],
                        errors=r["errors"],
                        details=r["details"],
                        prompt="",
                        response="",
                        latency_ms=0.0,
                        output_format=r["output_format"],
                        entity_type=r["entity_type"],
                        require_wrapper_key=r["require_wrapper_key"],
                    )
                )

    ifstruct_summary = build_summary(eval_results)

    # 2. Official IFBench_test validation (strict + loose)
    prompt_to_response = {item["prompt"]: item["response"] for item in raw["ifbench_responses"]}
    for p, r in list(prompt_to_response.items()):
        prompt_to_response.setdefault(p.strip(), r)
    inputs_ifbench = evaluation_lib.read_prompt_list("/opt/IFBench/data/IFBench_test.jsonl")
    for inp in inputs_ifbench:
        inp.kwargs = [{k: v for k, v in kw.items() if v is not None} for kw in inp.kwargs]
    strict_outs = [evaluation_lib.test_instruction_following_strict(inp, prompt_to_response) for inp in inputs_ifbench]
    loose_outs = [evaluation_lib.test_instruction_following_loose(inp, prompt_to_response) for inp in inputs_ifbench]

    prompt_strict = sum(o.follow_all_instructions for o in strict_outs) / len(strict_outs)
    prompt_loose = sum(o.follow_all_instructions for o in loose_outs) / len(loose_outs)
    inst_strict = sum(sum(o.follow_instruction_list) for o in strict_outs) / sum(
        len(o.follow_instruction_list) for o in strict_outs
    )
    inst_loose = sum(sum(o.follow_instruction_list) for o in loose_outs) / sum(
        len(o.follow_instruction_list) for o in loose_outs
    )

    report = {
        "evaluated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "model": "SwiftCypher-4B",
        "base_model": BASE_MODEL,
        "decoding": {"temperature": 0.0, "max_tokens": 4096, "constrained_decoding": False, "engine": "vllm-bf16-8xA100"},
        "gpu_generation_sec": raw.get("generation_sec", 0.0),
        "cpu_scoring_sec": round(time.perf_counter() - t0, 2),
        "ifstruct_v1": {
            "dataset_id": IFSTRUCT_DATASET_ID,
            "dataset_revision": IFSTRUCT_REVISION,
            "task_id": "ifstruct_v1",
            "total": ifstruct_summary["total"],
            "passed": ifstruct_summary["passed"],
            "pass_rate": round(ifstruct_summary["pass_rate"], 4),
            "value_pct": round(ifstruct_summary["pass_rate"] * 100.0, 2),
            "by_format": {
                k: {
                    "passed": v["passed"],
                    "total": v["total"],
                    "value_pct": round(v["pass_rate"] * 100.0, 2),
                }
                for k, v in ifstruct_summary["by_format"].items()
            },
            "by_top_level_structure": {
                k: {
                    "passed": v["passed"],
                    "total": v["total"],
                    "value_pct": round(v["pass_rate"] * 100.0, 2),
                }
                for k, v in ifstruct_summary["by_top_level_structure"].items()
            },
            "common_errors": ifstruct_summary["common_errors"],
        },
        "ifbench": {
            "dataset_id": IFBENCH_DATASET_ID,
            "dataset_revision": IFBENCH_REVISION,
            "task_id": "prompt_level_loose",
            "total": len(loose_outs),
            "prompt_level_loose_passed": sum(o.follow_all_instructions for o in loose_outs),
            "prompt_level_loose_pct": round(prompt_loose * 100.0, 2),
            "prompt_level_strict_passed": sum(o.follow_all_instructions for o in strict_outs),
            "prompt_level_strict_pct": round(prompt_strict * 100.0, 2),
            "instruction_level_loose_pct": round(inst_loose * 100.0, 2),
            "instruction_level_strict_pct": round(inst_strict * 100.0, 2),
        },
    }

    report_path = eval_dir / "hf_official_benchmarks.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    vol.commit()
    return report


@app.local_entrypoint()
def main(force_rerun: bool = False) -> None:
    import os

    hf_token = ""
    env_file = Path.home() / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("HF_TOKEN="):
                hf_token = line.split("=", 1)[1].strip().strip('"').strip("'")
                break
    hf_token = os.environ.get("HF_TOKEN", hf_token)

    print("=== Stage 1/3 [CPU-Only]: Caching base weights & validating official HF benchmark datasets ===")
    prep_info = prep_hf_eval_cpu.remote(hf_token=hf_token)
    print("Stage 1 complete:", json.dumps(prep_info, indent=2))

    print("=== Stage 2A [1x A100]: One-time LoRA weight merge onto Volume ===")
    merge_info = merge_lora_once_gpu.remote()
    print("Merge complete:", json.dumps(merge_info, indent=2))

    print(f"=== Stage 2B [{NUM_GPU_SHARDS}x Parallel A100 vLLM]: Sharded greedy generation ===")
    shard_infos = list(generate_eval_shard_gpu.map(list(range(NUM_GPU_SHARDS))))
    print("All parallel shards complete:", json.dumps(shard_infos, indent=2))

    print("=== Stage 3/3 [CPU-Only 8-Core]: Official IFStruct v1.0 & IFBench scoring ===")
    report = score_hf_eval_cpu.remote()
    out_file = REPO_ROOT / "outputs" / "hf_official_benchmarks.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved official HF benchmark report -> {out_file}")
    print(
        f"IFStruct v1.0: {report['ifstruct_v1']['value_pct']}% "
        f"({report['ifstruct_v1']['passed']}/{report['ifstruct_v1']['total']})"
    )
    print(
        f"IFBench (prompt_level_loose): {report['ifbench']['prompt_level_loose_pct']}% "
        f"({report['ifbench']['prompt_level_loose_passed']}/{report['ifbench']['total']})"
    )
