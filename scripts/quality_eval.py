#!/usr/bin/env python3
"""
Quality Evaluation: Compare 5-agent vs 3-agent pipeline on HumanEval.

Runs both pipelines, captures Coder output (code), evaluates with
HumanEval test cases. Reports pass@1 for each method.

Usage:
    python quality_eval.py [--n-workflows 10] [--gpu-util 0.70]
"""
import argparse
import os
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch

from agent_pipeline import COLLAPSED_GPU_MAP, FIXED_GPU_MAP

MODEL_PATH = os.path.expanduser("~/.cache/huggingface/hub/Qwen2___5-7B-Instruct")
GPU_IDS = [1, 2]

# System prompts optimized for HumanEval (ensure Coder produces valid Python)
CODER_5AGENT_PROMPTS = [
    {  # Planner
        "name": "Planner",
        "system_prompt": (
            "You are a planning agent. Analyze the coding task and break it into 2-3 implementation steps. "
            "Output one step per line. Keep the original function signature intact."
        ),
        "max_tokens": 256,
    },
    {  # Researcher
        "name": "Researcher",
        "system_prompt": (
            "You are a research agent. Given a plan and the original task, identify key algorithms, "
            "edge cases, and data structures needed. Be concise."
        ),
        "max_tokens": 512,
    },
    {  # Coder
        "name": "Coder",
        "system_prompt": (
            "You are a Python coding agent. Given the original task, plan, and research, "
            "write a COMPLETE, CORRECT Python function implementation. "
            "Output ONLY the function definition with its body. No pseudocode. No markdown fences. "
            "The code must be syntactically valid Python."
        ),
        "max_tokens": 512,
    },
    {  # Reviewer
        "name": "Reviewer",
        "system_prompt": (
            "You are a code review agent. Check the implementation for correctness. "
            "If you find bugs, provide the corrected function. Output ONLY the corrected function."
        ),
        "max_tokens": 512,
    },
    {  # Integrator
        "name": "Integrator",
        "system_prompt": (
            "You are an integration agent. Output the FINAL, CORRECT Python function that solves the task. "
            "Output ONLY the function definition with its body. No explanation."
        ),
        "max_tokens": 512,
    },
]

CODER_3AGENT_PROMPTS = [
    {  # Planner+Researcher
        "name": "Planner+Researcher",
        "system_prompt": (
            "You are a combined planning and research agent. Analyze the coding task, "
            "identify key algorithms and edge cases. Be concise."
        ),
        "max_tokens": 512,
    },
    {  # Coder+Reviewer
        "name": "Coder+Reviewer",
        "system_prompt": (
            "You are a combined coding and review agent. Given the original task and analysis, "
            "write a COMPLETE, CORRECT Python function implementation. Self-review for correctness. "
            "Output ONLY the function definition with its body. No pseudocode. No markdown fences. "
            "The code must be syntactically valid Python."
        ),
        "max_tokens": 768,
    },
    {  # Integrator
        "name": "Integrator",
        "system_prompt": (
            "You are an integration agent. Output the FINAL, CORRECT Python function that solves the task. "
            "Output ONLY the function definition with its body. No explanation."
        ),
        "max_tokens": 512,
    },
]


def load_llm_on_gpu(gpu_id, gpu_util=0.70):
    from vllm import LLM
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    return LLM(
        model=MODEL_PATH,
        tensor_parallel_size=1,
        gpu_memory_utilization=gpu_util,
        dtype="float16",
        trust_remote_code=True,
        max_model_len=4096,
        enforce_eager=True,
    )


def build_prompt(system_prompt, user_prompt):
    return (f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n")


def extract_code(text: str, entry_point: str) -> str:
    """Extract Python function from LLM output.

    Tries multiple patterns:
    1. Full function definition: def func_name(...)
    2. Code block: ```python ... ```
    3. Everything after the function signature
    """
    # Try to find a complete function definition
    patterns = [
        # Pattern 1: def entry_point(...) with body
        rf'(def\s+{entry_point}\s*\([^)]*\)[^:]*:.*?)(?=\ndef\s|\nclass\s|\Z|$)',
        # Pattern 2: code block
        rf'```(?:python)?\s*\n(.*?)```',
        # Pattern 3: any def ... with matching entry point
        rf'(def\s+{entry_point}\s*\([^)]*\)[^:]*:.*)',
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.DOTALL)
        if match:
            code = match.group(1).strip()
            # Strip trailing markdown fences
            code = re.sub(r'\n```\s*$', '', code)
            return code

    # Fallback: try to find def entry_point and return everything after
    fallback = re.search(rf'(def\s+{entry_point}\s*\([^)]*\)[^:]*:.*)', text, re.DOTALL)
    if fallback:
        code = fallback.group(1).strip()
        code = re.sub(r'\n```\s*$', '', code)
        return code

    return text.strip()


def run_pipeline_and_capture(
    llms, agents, gpu_map, task_inputs: List[str],
    coder_indices: List[int],
) -> Tuple[List[str], List[str], float]:
    """Run pipeline and capture Coder output + final output for each task.

    Args:
        coder_indices: Which agent indices are "coder" agents (their output is the code)

    Returns:
        (coder_outputs, final_outputs, wall_time)
    """
    from vllm import SamplingParams

    n = len(task_inputs)
    original_inputs = list(task_inputs)  # keep original task for reference
    wf_inputs = list(task_inputs)
    wf_outputs: List[Optional[str]] = [None] * n
    wf_coder_outputs: List[Optional[str]] = [None] * n
    round_times = []

    for agent_idx, agent in enumerate(agents):
        gpu_idx = gpu_map[agent_idx]
        sampling = SamplingParams(max_tokens=agent["max_tokens"],
                                  temperature=0.0)  # deterministic for eval

        prompts = []
        for wf_id in range(n):
            prev_output = wf_inputs[wf_id] if wf_outputs[wf_id] is None else wf_outputs[wf_id]
            # For agent 0, just use original task; for later agents, include original task + prev output
            if agent_idx == 0:
                user_input = original_inputs[wf_id]
            else:
                user_input = (
                    f"ORIGINAL TASK:\n{original_inputs[wf_id]}\n\n"
                    f"PREVIOUS AGENT OUTPUT:\n{prev_output}"
                )
            prompts.append(build_prompt(agent["system_prompt"], user_input))

        round_start = time.perf_counter()
        outputs = llms[gpu_idx].generate(prompts, sampling)
        round_elapsed = time.perf_counter() - round_start
        round_times.append(round_elapsed)

        for wf_id in range(n):
            text = outputs[wf_id].outputs[0].text
            wf_outputs[wf_id] = text

            # Capture coder output
            if agent_idx in coder_indices:
                wf_coder_outputs[wf_id] = text

        print(f"  Round {agent_idx+1}/{len(agents)} ({agent['name']}): "
              f"{round_elapsed:.2f}s")

    wall_time = sum(round_times)
    coder_outputs = [wf_coder_outputs[i] or wf_outputs[i] or "" for i in range(n)]
    final_outputs = [wf_outputs[i] or "" for i in range(n)]
    return coder_outputs, final_outputs, wall_time


def evaluate_with_humaneval(
    completions: List[str],
    task_ids: List[str],
) -> Tuple[int, int, List[Dict]]:
    """Evaluate completions against HumanEval test cases.

    Returns:
        (n_passed, n_total, details)
    """
    from human_eval.data import read_problems
    from human_eval.execution import check_correctness

    problems = read_problems()
    n_passed = 0
    n_total = len(task_ids)
    details = []

    for i, task_id in enumerate(task_ids):
        problem = problems[task_id]
        entry_point = problem["entry_point"]
        completion = completions[i]

        # Extract code from completion
        code = extract_code(completion, entry_point)

        # Run test
        result = check_correctness(problem, code, timeout=10.0)
        passed = result["passed"]
        if passed:
            n_passed += 1

        details.append({
            "task_id": task_id,
            "passed": passed,
            "completion_preview": code[:200],
            "error": result.get("result", "") if not passed else "",
        })
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {task_id}: {entry_point}")

    return n_passed, n_total, details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-tasks", type=int, default=10,
                        help="Number of HumanEval tasks to evaluate")
    parser.add_argument("--gpu-util", type=float, default=0.70)
    args = parser.parse_args()

    # Load HumanEval tasks
    from human_eval.data import read_problems
    problems = read_problems()
    keys = sorted(problems.keys())[:args.n_tasks]

    task_inputs = []
    task_ids = []
    for k in keys:
        p = problems[k]
        task = (
            f"Implement the following Python function:\n\n"
            f"{p['prompt']}\n\n"
            f"Provide a complete, correct implementation that passes all tests. "
            f"Only output the function body, no additional explanation."
        )
        task_inputs.append(task)
        task_ids.append(k)

    print("=" * 70)
    print("Quality Evaluation: 5-agent vs 3-agent on HumanEval")
    print("=" * 70)
    print(f"Tasks: {args.n_tasks} HumanEval problems")
    print(f"Temperature: 0.0 (deterministic)")
    print()

    # Load LLMs
    llms = []
    for gpu_id in GPU_IDS:
        print(f"Loading Qwen2.5-7B on GPU {gpu_id}...")
        llm = load_llm_on_gpu(gpu_id, args.gpu_util)
        llms.append(llm)
        print(f"  GPU {gpu_id} ready.")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in GPU_IDS)

    # ---- Experiment 1: 5-Agent Pipeline ----
    print(f"\n{'='*70}")
    print(f"1. 5-Agent Pipeline x {args.n_tasks} HumanEval tasks")
    print(f"{'='*70}")
    # Evaluate both Coder (idx 2) and final Integrator (idx 4) outputs
    coder_5, final_5, time_5 = run_pipeline_and_capture(
        llms, CODER_5AGENT_PROMPTS, FIXED_GPU_MAP, task_inputs,
        coder_indices=[2, 4],  # Coder + Integrator
    )
    print(f"  Wall time: {time_5:.2f}s")

    print(f"\n  Evaluating 5-agent coder outputs...")
    pass_5, total_5, details_5 = evaluate_with_humaneval(coder_5, task_ids)
    rate_5 = pass_5 / total_5 * 100 if total_5 > 0 else 0
    print(f"  5-Agent Pass Rate: {pass_5}/{total_5} ({rate_5:.1f}%)")

    # Also evaluate final Integrator output
    print(f"\n  Evaluating 5-agent final (Integrator) outputs...")
    pass_5f, total_5f, details_5f = evaluate_with_humaneval(final_5, task_ids)
    rate_5f = pass_5f / total_5f * 100 if total_5f > 0 else 0
    print(f"  5-Agent Final Pass Rate: {pass_5f}/{total_5f} ({rate_5f:.1f}%)")

    # ---- Experiment 2: 3-Agent Pipeline (TopoSched) ----
    print(f"\n{'='*70}")
    print(f"2. 3-Agent Pipeline (TopoSched) x {args.n_tasks} HumanEval tasks")
    print(f"{'='*70}")
    coder_3, final_3, time_3 = run_pipeline_and_capture(
        llms, CODER_3AGENT_PROMPTS, COLLAPSED_GPU_MAP, task_inputs,
        coder_indices=[1, 2],  # Coder+Reviewer + Integrator
    )
    print(f"  Wall time: {time_3:.2f}s")

    print(f"\n  Evaluating 3-agent coder outputs...")
    pass_3, total_3, details_3 = evaluate_with_humaneval(coder_3, task_ids)
    rate_3 = pass_3 / total_3 * 100 if total_3 > 0 else 0
    print(f"  3-Agent Pass Rate: {pass_3}/{total_3} ({rate_3:.1f}%)")

    # Also evaluate final Integrator output
    print(f"\n  Evaluating 3-agent final (Integrator) outputs...")
    pass_3f, total_3f, details_3f = evaluate_with_humaneval(final_3, task_ids)
    rate_3f = pass_3f / total_3f * 100 if total_3f > 0 else 0
    print(f"  3-Agent Final Pass Rate: {pass_3f}/{total_3f} ({rate_3f:.1f}%)")

    # ---- Comparison ----
    print(f"\n{'='*70}")
    print("QUALITY COMPARISON")
    print(f"{'='*70}")
    # Use best of coder/final for each pipeline
    best_5_rate = max(rate_5, rate_5f)
    best_3_rate = max(rate_3, rate_3f)
    print(f"{'Metric':<30} {'5-Agent':>12} {'3-Agent':>12}")
    print("-" * 54)
    print(f"{'Pass@1 (Coder)':<30} {pass_5}/{total_5} ({rate_5:.1f}%) {pass_3}/{total_3} ({rate_3:.1f}%)")
    print(f"{'Pass@1 (Final)':<30} {pass_5f}/{total_5f} ({rate_5f:.1f}%) {pass_3f}/{total_3f} ({rate_3f:.1f}%)")
    print(f"{'Pass@1 (Best)':<30} {best_5_rate:.1f}%        {best_3_rate:.1f}%")
    print(f"{'Wall time (s)':<30} {time_5:>12.2f} {time_3:>12.2f}")
    print(f"{'Throughput (wf/min)':<30} {args.n_tasks/time_5*60:>12.2f} {args.n_tasks/time_3*60:>12.2f}")

    speedup = (time_5 / time_3 - 1) * 100 if time_3 > 0 else 0
    quality_delta = best_3_rate - best_5_rate
    print(f"\n  Speed: 3-agent is {speedup:+.1f}% faster")
    print(f"  Quality: 3-agent best pass@1 is {quality_delta:+.1f}pp vs 5-agent")

    # Per-task comparison
    print(f"\n  Per-task results (Coder output):")
    print(f"  {'Task':<20} {'5-Agent':>10} {'3-Agent':>10}")
    print(f"  {'-'*40}")
    for d5, d3 in zip(details_5, details_3):
        s5 = "PASS" if d5["passed"] else "FAIL"
        s3 = "PASS" if d3["passed"] else "FAIL"
        print(f"  {d5['task_id']:<20} {s5:>10} {s3:>10}")

    # Save results
    import json
    results = {
        "n_tasks": args.n_tasks,
        "five_agent": {
            "pass_count": pass_5,
            "total": total_5,
            "pass_rate": rate_5,
            "wall_time_s": time_5,
            "details": details_5,
        },
        "three_agent": {
            "pass_count": pass_3,
            "total": total_3,
            "pass_rate": rate_3,
            "wall_time_s": time_3,
            "details": details_3,
        },
        "five_agent_final": {
            "pass_count": pass_5f,
            "total": total_5f,
            "pass_rate": rate_5f,
            "details": details_5f,
        },
        "three_agent_final": {
            "pass_count": pass_3f,
            "total": total_3f,
            "pass_rate": rate_3f,
            "details": details_3f,
        },
        "speedup_pct": speedup,
        "quality_delta_pp": quality_delta,
    }
    results_path = os.path.join(os.path.dirname(__file__), "quality_eval_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {results_path}")

    # Cleanup
    for llm in llms:
        del llm
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
