"""
Shared utilities for token-budget-aware aggregation experiments.
Provides common infrastructure for multi-agent discussion with
controlled token budgets and aggregation strategies.
"""

import json
import os
import re
import time
from typing import Dict, List, Optional, Tuple

import torch

# ─── Model Paths ────────────────────────────────────────────────────────
MODEL_7B = os.path.expanduser("~/.cache/huggingface/hub/Qwen2___5-7B-Instruct")
MODEL_32B = os.path.expanduser("~/.cache/huggingface/hub/Qwen2___5-32B-Instruct-AWQ")

# ─── Agent Roles (Type A discussion: 4 agents, 3 rounds) ───────────────
AGENT_ROLES = [
    {"name": "Analyst", "system_prompt": "You are an analysis agent. Analyze the coding task, identify key requirements and edge cases. Be concise.", "max_tokens": 256},
    {"name": "Coder", "system_prompt": "You are a coding agent. Write a Python function that solves the given task. Output ONLY the function definition with body. No markdown fences.", "max_tokens": 512},
    {"name": "Reviewer", "system_prompt": "You are a review agent. Check the proposed solution for bugs and suggest improvements. Be concise.", "max_tokens": 256},
    {"name": "Critic", "system_prompt": "You are a critic agent. Propose an alternative approach and highlight potential issues the others may have missed. Be concise.", "max_tokens": 256},
]

N_AGENTS = 4
N_ROUNDS = 3
CODER_IDX = 1

# ─── Topologies ─────────────────────────────────────────────────────────
RING_TOPOLOGY = [
    {0: [], 1: [], 2: [], 3: []},
    {0: [3], 1: [0], 2: [1], 3: [2]},
    {0: [3], 1: [0], 2: [1], 3: [2]},
]

MESH_TOPOLOGY = [
    {0: [], 1: [], 2: [], 3: []},
    {0: [1, 2, 3], 1: [0, 2, 3], 2: [0, 1, 3], 3: [0, 1, 2]},
    {0: [1, 2, 3], 1: [0, 2, 3], 2: [0, 1, 3], 3: [0, 1, 2]},
]


# ─── Prompt Building ────────────────────────────────────────────────────
def build_agent_prompt(agent_role, task, own_prev=None, neighbor_outputs=None):
    parts = []
    parts.append(f"<|im_start|>system\n{agent_role['system_prompt']}<|im_end|>\n")
    user_parts = [f"[TASK]\n{task}"]
    if own_prev:
        user_parts.append(f"\n[YOUR PREVIOUS ANSWER]\n{own_prev}")
    if neighbor_outputs:
        for nid, output in sorted(neighbor_outputs.items()):
            name = AGENT_ROLES[nid]["name"]
            user_parts.append(f"\n[{name}'S ANSWER]\n{output}")
    user_parts.append("\n\nProvide your response based on all available information.")
    parts.append(f"<|im_start|>user\n{''.join(user_parts)}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


# ─── Text Processing ────────────────────────────────────────────────────
def truncate_text(text, max_chars):
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    for sep in ['\n', '. ', '! ', '? ']:
        last_sep = truncated.rfind(sep)
        if last_sep > max_chars * 0.5:
            return truncated[:last_sep + len(sep)].strip()
    return truncated.strip()


def count_tokens_approx(text):
    """Approximate token count (~4 chars per token for code)."""
    return len(text) // 4


# ─── Aggregation Strategies ─────────────────────────────────────────────
def agg_summarize(raw_outs, budget_chars, agent_id=None, prev_outputs=None):
    """Concatenate all neighbor outputs then truncate to budget."""
    combined = ""
    for nid, output in sorted(raw_outs.items()):
        name = AGENT_ROLES[nid]["name"]
        combined += f"[{name}] {output}\n\n"
    return {0: truncate_text(combined, budget_chars)}


def agg_truncate_per_source(raw_outs, budget_chars, agent_id=None, prev_outputs=None):
    """Truncate each neighbor's output to budget/K."""
    k = len(raw_outs)
    per_source = budget_chars // max(k, 1)
    filtered = {}
    for nid, output in raw_outs.items():
        filtered[nid] = truncate_text(output, per_source)
    return filtered


def agg_extractive_head(raw_outs, budget_chars, agent_id=None, prev_outputs=None):
    """Take first N chars from each neighbor, concat, truncate to budget."""
    k = len(raw_outs)
    per_source = budget_chars // max(k, 1)
    combined = ""
    for nid, output in sorted(raw_outs.items()):
        name = AGENT_ROLES[nid]["name"]
        combined += f"[{name}] {output[:per_source]}\n\n"
    return {0: truncate_text(combined, budget_chars)}


def agg_extractive_tail(raw_outs, budget_chars, agent_id=None, prev_outputs=None):
    """Take last N chars from each neighbor, concat, truncate to budget."""
    k = len(raw_outs)
    per_source = budget_chars // max(k, 1)
    combined = ""
    for nid, output in sorted(raw_outs.items()):
        name = AGENT_ROLES[nid]["name"]
        tail = output[-per_source:] if len(output) > per_source else output
        combined += f"[{name}] {tail}\n\n"
    return {0: truncate_text(combined, budget_chars)}


def agg_ring_passthrough(raw_outs, budget_chars, agent_id=None, prev_outputs=None):
    """Ring: just pass through the single neighbor output."""
    if not raw_outs:
        return raw_outs
    nid = list(raw_outs.keys())[0]
    output = raw_outs[nid]
    return {nid: truncate_text(output, budget_chars)}


# ─── Core Execution Engine ──────────────────────────────────────────────
def run_discussion(
    llm, tasks, task_ids, eval_fn,
    topology_schedule=None,
    aggregation_fn=None,
    budget_chars=None,
    temperature=0.0,
    condition_name="default",
):
    """Run multi-agent discussion with controlled aggregation.

    Args:
        llm: vLLM instance
        tasks: list of task strings
        task_ids: list of task identifiers
        eval_fn: function(completion, task_id) -> bool (passed?)
        topology_schedule: list of per-round topologies
        aggregation_fn: function(raw_outs, budget_chars, agent_id, prev_outputs) -> filtered_outs
        budget_chars: max chars for aggregated neighbor context
        temperature: sampling temperature

    Returns:
        dict with pass_count, total, pass_rate, wall_time_s, round_times
    """
    from vllm import SamplingParams

    n = len(tasks)

    # Default: Mesh topology (all agents see all neighbors)
    if topology_schedule is None:
        topology_schedule = MESH_TOPOLOGY

    # Track outputs: [wf_id][round][agent_id] -> text
    all_outputs = [
        [{aid: "" for aid in range(N_AGENTS)} for _ in range(N_ROUNDS)]
        for _ in range(n)
    ]
    wall_times = []
    total_input_tokens = 0
    total_output_tokens = 0

    for round_idx in range(N_ROUNDS):
        topology = topology_schedule[round_idx]
        all_prompts = []
        prompt_meta = []

        for wf_id in range(n):
            for agent_id in range(N_AGENTS):
                agent = AGENT_ROLES[agent_id]
                own_prev = all_outputs[wf_id][round_idx - 1][agent_id] if round_idx > 0 else None
                neighbors = topology.get(agent_id, [])
                neighbor_outs = None
                if round_idx > 0 and neighbors:
                    raw_outs = {nid: all_outputs[wf_id][round_idx - 1][nid] for nid in neighbors}
                    if aggregation_fn and budget_chars:
                        neighbor_outs = aggregation_fn(
                            raw_outs, budget_chars, agent_id,
                            all_outputs[wf_id][round_idx - 1]
                        )
                    else:
                        neighbor_outs = raw_outs
                prompt = build_agent_prompt(agent, tasks[wf_id], own_prev, neighbor_outs)
                all_prompts.append(prompt)
                prompt_meta.append((wf_id, agent_id))

        mt = max(a["max_tokens"] for a in AGENT_ROLES)
        sampling = SamplingParams(max_tokens=mt, temperature=temperature)

        t0 = time.perf_counter()
        outputs = llm.generate(all_prompts, sampling)
        t1 = time.perf_counter()
        round_time = t1 - t0
        wall_times.append(round_time)

        for i, output in enumerate(outputs):
            wf_id, agent_id = prompt_meta[i]
            text = output.outputs[0].text
            all_outputs[wf_id][round_idx][agent_id] = text
            total_input_tokens += len(output.prompt_token_ids) if hasattr(output, 'prompt_token_ids') else 0
            total_output_tokens += len(output.outputs[0].token_ids)

        print(f"  Round {round_idx+1}/{N_ROUNDS}: {round_time:.2f}s "
              f"({len(all_prompts)} prompts)")

    # Extract Coder output (last round)
    completions = []
    for wf_id in range(n):
        coder_out = all_outputs[wf_id][-1][CODER_IDX]
        if not coder_out.strip():
            for aid in range(N_AGENTS):
                if all_outputs[wf_id][-1][aid].strip():
                    coder_out = all_outputs[wf_id][-1][aid]
                    break
        completions.append(coder_out)

    # Evaluate
    n_passed = 0
    details = []
    for i, task_id in enumerate(task_ids):
        passed = eval_fn(completions[i], task_id)
        if passed:
            n_passed += 1
        details.append({"task_id": task_id, "passed": passed})

    result = {
        "condition": condition_name,
        "pass_count": n_passed,
        "total": n,
        "pass_rate": round(n_passed / n * 100, 1) if n > 0 else 0,
        "wall_time_s": round(sum(wall_times), 2),
        "round_times": [round(t, 2) for t in wall_times],
        "total_output_tokens": total_output_tokens,
    }

    print(f"  [{condition_name}] Pass@1: {n_passed}/{n} ({result['pass_rate']}%) | "
          f"Time: {result['wall_time_s']}s")

    return result, completions, all_outputs


# ─── Evaluation Functions ───────────────────────────────────────────────
def extract_code(text: str, entry_point: str) -> str:
    patterns = [
        rf'(def\s+{entry_point}\s*\([^)]*\)[^:]*:.*?)(?=\ndef\s|\nclass\s|\Z|$)',
        rf'```(?:python)?\s*\n(.*?)```',
        rf'(def\s+{entry_point}\s*\([^)]*\)[^:]*:.*)',
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.DOTALL)
        if match:
            code = match.group(1).strip()
            code = re.sub(r'\n```\s*$', '', code)
            return code
    fallback = re.search(rf'(def\s+{entry_point}\s*\([^)]*\)[^:]*:.*)', text, re.DOTALL)
    if fallback:
        code = fallback.group(1).strip()
        code = re.sub(r'\n```\s*$', '', code)
        return code
    return text.strip()


def make_humaneval_eval_fn():
    """Create evaluation function for HumanEval."""
    from human_eval.data import read_problems
    from human_eval.execution import check_correctness
    problems = read_problems()

    def eval_fn(completion, task_id):
        problem = problems[task_id]
        ep = problem["entry_point"]
        code = extract_code(completion, ep)
        result = check_correctness(problem, code, timeout=10.0)
        return result["passed"]

    return eval_fn


def make_mbpp_eval_fn():
    """Create evaluation function for MBPP (sanitized)."""
    from datasets import load_dataset
    import tempfile
    import subprocess

    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test", trust_remote_code=True)
    # Build lookup: task_id -> {prompt, test_list, entry_point}
    mbpp_lookup = {}
    for item in ds:
        tid = item.get("task_id", item.get("text", ""))
        # Extract function name from prompt
        prompt_text = item.get("prompt", item.get("text", ""))
        import_match = re.search(r'def\s+(\w+)\s*\(', prompt_text)
        entry_point = import_match.group(1) if import_match else "solution"
        test_code = "\n".join(item.get("test_list", []))
        mbpp_lookup[tid] = {
            "prompt": prompt_text,
            "test": test_code,
            "entry_point": entry_point,
            "task_id": tid,
        }

    def eval_fn(completion, task_id):
        if task_id not in mbpp_lookup:
            return False
        item = mbpp_lookup[task_id]
        code = extract_code(completion, item["entry_point"])
        full_code = code + "\n\n" + item["test"]
        try:
            with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
                f.write(full_code)
                f.flush()
                result = subprocess.run(
                    ["python3", f.name],
                    capture_output=True, timeout=10.0
                )
                os.unlink(f.name)
                return result.returncode == 0
        except Exception:
            return False

    return eval_fn, mbpp_lookup


def load_llm(gpu_id, model_path=None, gpu_util=0.70, max_model_len=4096, disable_log_stats=False):
    from vllm import LLM
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    dtype = "auto" if "AWQ" in (model_path or "") else "float16"
    return LLM(
        model=model_path or MODEL_7B,
        tensor_parallel_size=1,
        gpu_memory_utilization=gpu_util,
        dtype=dtype,
        trust_remote_code=True,
        max_model_len=max_model_len,
        enforce_eager=True,
        disable_log_stats=disable_log_stats,
    )


def save_results(results, filename, output_dir=None):
    if output_dir is None:
        output_dir = os.path.dirname(__file__)
    path = os.path.join(output_dir, filename)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {path}")
    return path
