#!/usr/bin/env python3
"""
CTK-cap Case Study Script (Reviewer #9)

Extracts per-task examples showing where CTK fails but CTK-cap succeeds
for Qwen7B k=8 B=256. Shows actual neighbor outputs and truncation points.

Usage:
  python ctkcap_case_study.py --gpu-id 0

Output: ctkcap_case_study_examples.json with 5-10 illustrative examples.
"""

import os, sys, json, re, random
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp29_mechanism_validation import (
    load_gsm8k, MATH_AGENT_ROLES, N_AGENTS, N_ROUNDS,
    make_kregular_topology, build_prompt_fixed, truncate_text,
    extract_numeric_answer,
)

MODEL_PATH = "~/.cache/huggingface/hub/Qwen2___5-7B-Instruct"


def run_and_capture(llm, tokenizer, tasks, golds, topology, budget, mode="ctk"):
    """
    Run discussion on tasks, capturing per-task R3 outputs for both CTK and CTK-cap.
    mode: 'ctk' (standard concat-truncate) or 'ctkcap' (per-neighbor capped)
    Returns: list of (task_idx, gold, agent5_r3_output, correct) tuples
    """
    from vllm import SamplingParams
    n = len(tasks)
    k_degree = len(topology[0].get(0, []))

    # R1 + R2: independent solves (same for both modes)
    r1_outputs = [{} for _ in range(n)]
    r2_outputs = [{} for _ in range(n)]

    # R1
    r1_prompts, r1_meta = [], []
    for wf_id in range(n):
        for agent_id in range(N_AGENTS):
            role = MATH_AGENT_ROLES[agent_id]
            messages = build_prompt_fixed(role, tasks[wf_id], 0)
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            r1_prompts.append(prompt)
            r1_meta.append((wf_id, agent_id, role))

    sampling = SamplingParams(max_tokens=256, temperature=0.0)
    r1_results = llm.generate(r1_prompts, sampling)
    for idx, (wf_id, agent_id, role) in enumerate(r1_meta):
        r1_outputs[wf_id][agent_id] = r1_results[idx].outputs[0].text

    # R2
    r2_prompts, r2_meta = [], []
    for wf_id in range(n):
        for agent_id in range(N_AGENTS):
            role = MATH_AGENT_ROLES[agent_id]
            messages = build_prompt_fixed(role, tasks[wf_id], 1)
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            r2_prompts.append(prompt)
            r2_meta.append((wf_id, agent_id, role))

    r2_results = llm.generate(r2_prompts, sampling)
    for idx, (wf_id, agent_id, role) in enumerate(r2_meta):
        r2_outputs[wf_id][agent_id] = r2_results[idx].outputs[0].text

    # R3: with CTK or CTK-cap aggregation
    r3_prompts, r3_meta = [], []
    neighbor_details = {}  # (wf_id, agent_id) -> {neighbor outputs with truncation info}

    for wf_id in range(n):
        for agent_id in range(N_AGENTS):
            neighbors = topology[0].get(agent_id, [])
            role = MATH_AGENT_ROLES[agent_id]

            # Build neighbor outputs
            neighbor_outs = {}
            truncation_info = []
            for nid in neighbors:
                raw = r2_outputs[wf_id][nid]
                if mode == "ctk":
                    # Standard: concatenate all, then truncate total to budget
                    neighbor_outs[nid] = raw
                else:
                    # CTK-cap: each neighbor capped to budget/k chars
                    per_n = budget // k_degree
                    capped = truncate_text(raw, per_n)
                    truncation_info.append({
                        "neighbor_id": nid,
                        "neighbor_name": MATH_AGENT_ROLES[nid]["name"],
                        "raw_length": len(raw),
                        "capped_length": len(capped),
                        "per_neighbor_budget": per_n,
                        "was_truncated": len(raw) > per_n,
                    })
                    neighbor_outs[nid] = capped

            if mode == "ctk":
                # Apply total budget truncation to concatenated output
                combined = "\n".join(f"[{MATH_AGENT_ROLES[nid]['name']}]: {neighbor_outs[nid]}" for nid in sorted(neighbors))
                truncated = truncate_text(combined, budget)
                capped_outs = {}
                for nid in sorted(neighbors):
                    capped_outs[nid] = neighbor_outs[nid]
                neighbor_outs_final = capped_outs
                # For CTK, truncation happens at concatenation level
                trunc_detail = {
                    "total_raw_chars": len(combined),
                    "total_truncated_chars": len(truncated),
                    "budget": budget,
                    "was_truncated": len(combined) > budget,
                }
            else:
                neighbor_outs_final = neighbor_outs
                trunc_detail = truncation_info

            neighbor_details[(wf_id, agent_id)] = trunc_detail

            messages = build_prompt_fixed(role, tasks[wf_id], 2, neighbor_outs_final)
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            r3_prompts.append(prompt)
            r3_meta.append((wf_id, agent_id, role))

    mt = max(a["max_tokens"] for a in MATH_AGENT_ROLES)
    sampling_r3 = SamplingParams(max_tokens=mt, temperature=0.0)
    r3_results = llm.generate(r3_prompts, sampling_r3)

    # Collect results
    results = []
    for idx, (wf_id, agent_id, role) in enumerate(r3_meta):
        output = r3_results[idx].outputs[0].text
        if agent_id == 5:  # Solver-Equation (primary)
            pred = extract_numeric_answer(output)
            correct = pred == golds[wf_id] if pred and golds[wf_id] else False
            results.append({
                "task_idx": wf_id,
                "gold": golds[wf_id],
                "prediction": pred,
                "correct": correct,
                "r3_output": output[:500],
                "truncation": neighbor_details.get((wf_id, agent_id), {}),
            })

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--n-tasks", type=int, default=50)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    os.environ["HF_HUB_OFFLINE"] = "1"

    from vllm import LLM
    from transformers import AutoTokenizer

    topo = make_kregular_topology(N_AGENTS, 8)

    llm = LLM(model=MODEL_PATH, max_model_len=2048, gpu_memory_utilization=0.9)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    tasks, golds = load_gsm8k(args.n_tasks, seed=42)

    print(f"Running CTK on {args.n_tasks} tasks (Qwen7B k=8 B=256)...")
    ctk_results = run_and_capture(llm, tokenizer, tasks, golds, topo, budget=256, mode="ctk")

    print(f"Running CTK-cap on {args.n_tasks} tasks (Qwen7B k=8 B=256)...")
    ctkcap_results = run_and_capture(llm, tokenizer, tasks, golds, topo, budget=256, mode="ctkcap")

    # Find interesting cases: CTK fails, CTK-cap succeeds
    ctk_correct = {r["task_idx"]: r["correct"] for r in ctk_results}
    examples = []
    for r in ctkcap_results:
        idx = r["task_idx"]
        ctk_was_correct = ctk_correct.get(idx, False)
        if not ctk_was_correct and r["correct"]:
            examples.append({
                "task_idx": idx,
                "problem": tasks[idx][:200],
                "gold": golds[idx],
                "ctk_prediction": next((x["prediction"] for x in ctk_results if x["task_idx"] == idx), None),
                "ctkcap_prediction": r["prediction"],
                "ctk_truncation": next((x["truncation"] for x in ctk_results if x["task_idx"] == idx), {}),
                "ctkcap_truncation": r["truncation"],
            })
        if len(examples) >= 10:
            break

    output = {
        "description": "Cases where CTK fails but CTK-cap succeeds (Qwen7B k=8 B=256 GSM8K)",
        "ctk_accuracy": sum(1 for r in ctk_results if r["correct"]) / len(ctk_results) * 100,
        "ctkcap_accuracy": sum(1 for r in ctkcap_results if r["correct"]) / len(ctkcap_results) * 100,
        "n_ctk_fail_ctkcap_succeed": len(examples),
        "examples": examples,
    }

    with open("ctkcap_case_study_examples.json", "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nCTK: {output['ctk_accuracy']:.1f}%")
    print(f"CTK-cap: {output['ctkcap_accuracy']:.1f}%")
    print(f"CTK fail → CTK-cap succeed: {len(examples)} cases")
    print(f"Saved to ctkcap_case_study_examples.json")


if __name__ == "__main__":
    main()
