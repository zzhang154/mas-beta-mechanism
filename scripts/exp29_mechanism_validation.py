#!/usr/bin/env python3
"""
Exp 29: Mechanism Validation — k-regular Ablation + Budget Sweep + Equalized Budget

Validates the per-neighbor budget hypothesis:
  - E1: k-regular ablation (k=1,2,4,8,15) — monotonic quality decline?
  - E2: Continuous budget sweep (B=128,256,512,768,1024) — crossover curve?
  - E3: Equalized per-neighbor budget — eliminates topology effect?

Usage:
  python exp29_mechanism_validation.py --model Qwen7B --topology KRegular --k-degree 4 --dataset gsm8k --gpu-id 0
  python exp29_mechanism_validation.py --model Llama8B --topology Mesh --budget 3840 --budget-per-neighbor --dataset gsm8k --gpu-id 1
"""

import argparse
import json
import os
import time
import random
import re

# ═══════════════════════════════════════════════════════════════
# Model Configs
# ═══════════════════════════════════════════════════════════════

MODEL_CONFIGS = {
    "Qwen7B": {
        "path": os.path.expanduser("~/.cache/huggingface/hub/Qwen2___5-7B-Instruct"),
        "gpu_mem": 0.78,
        "max_model_len": 2048,
    },
    "Llama1B": {
        "path": os.path.expanduser("~/.cache/huggingface/hub/Llama-3.2-1B-Instruct"),
        "gpu_mem": 0.78,
        "max_model_len": 2048,
    },
    "Llama3B": {
        "path": os.path.expanduser("~/.cache/huggingface/hub/Llama-3.2-3B-Instruct"),
        "gpu_mem": 0.78,
        "max_model_len": 2048,
    },
    "Llama8B": {
        "path": os.path.expanduser("~/.cache/huggingface/hub/Meta-Llama-3.1-8B-Instruct"),
        "gpu_mem": 0.85,
        "max_model_len": 2048,
    },
    "Qwen14B-AWQ": {
        "path": "~/.cache/huggingface/hub/Qwen2.5-14B-Instruct-AWQ",
        "gpu_mem": 0.90,
        "max_model_len": 4096,
        "quantization": "awq",
    },
    "Qwen32B-AWQ": {
        "path": "~/.cache/huggingface/hub/Qwen2___5-32B-Instruct-AWQ",
        "gpu_mem": 0.90,
        "max_model_len": 2048,  # 4096 causes OOM: only 1.08 GiB KV cache (1.07x concurrency)
        "quantization": "awq",
    },
    "Gemma4B": {
        "path": "google/gemma-4-E4B-it",
        "gpu_mem": 0.78,
        "max_model_len": 2048,
    },
    "Gemma3-1B": {
        "path": os.path.expanduser("~/.cache/modelscope/hub/google/gemma-3-1b-it"),
        "gpu_mem": 0.78,
        "max_model_len": 2048,
        "dtype": "bfloat16",
    },
    "Gemma3-4B": {
        "path": os.path.expanduser("~/.cache/modelscope/hub/google/gemma-3-4b-it"),
        "gpu_mem": 0.85,
        "max_model_len": 2048,
        "dtype": "bfloat16",
    },
    "Gemma3-12B": {
        "path": os.path.expanduser("~/.cache/modelscope/hub/google/gemma-3-12b-it-qat-q4_0-unquantized"),
        "gpu_mem": 0.90,
        "max_model_len": 2048,
        "dtype": "auto",
        "tp_size": 2,
    },
}

# ═══════════════════════════════════════════════════════════════
# Topology Builders
# ═══════════════════════════════════════════════════════════════

def make_ring_topology(n):
    empty = {i: [] for i in range(n)}
    ring = {i: [(i - 1) % n] for i in range(n)}
    return [empty, ring, ring]

def make_mesh_topology(n):
    empty = {i: [] for i in range(n)}
    mesh = {i: [j for j in range(n) if j != i] for i in range(n)}
    return [empty, mesh, mesh]

def make_star_topology(n):
    empty = {i: [] for i in range(n)}
    star = {0: list(range(1, n))}
    star.update({i: [0] for i in range(1, n)})
    return [empty, star, star]

def make_tree_topology(n):
    empty = {i: [] for i in range(n)}
    tree = {0: []}
    for i in range(1, n):
        tree[i] = [(i - 1) // 2]
    return [empty, tree, tree]

def make_kregular_topology(n, k):
    """Circulant graph: each node receives from k nearest predecessors."""
    assert 1 <= k <= n - 1, f"k={k} must be in [1, {n-1}]"
    empty = {i: [] for i in range(n)}
    graph = {}
    for i in range(n):
        neighbors = []
        for offset in range(1, k + 1):
            neighbors.append((i - offset) % n)
        graph[i] = sorted(neighbors)
    return [empty, graph, graph]

def make_barabasi_albert_topology(n, m=2, seed=42):
    """Barabasi-Albert preferential attachment graph. Each new node connects to m existing nodes."""
    import random as _rng
    rng = _rng.Random(seed)
    empty = {i: [] for i in range(n)}
    # Build adjacency (undirected)
    adj = {i: set() for i in range(n)}
    # Start with m+1 nodes fully connected
    for i in range(m + 1):
        for j in range(i + 1, m + 1):
            adj[i].add(j)
            adj[j].add(i)
    # Add remaining nodes with preferential attachment
    for new_node in range(m + 1, n):
        degrees = [len(adj[i]) for i in range(new_node)]
        total_deg = sum(degrees)
        probs = [d / total_deg for d in degrees]
        targets = set()
        while len(targets) < m:
            r = rng.random()
            cumsum = 0
            for idx, p in enumerate(probs):
                cumsum += p
                if r <= cumsum:
                    targets.add(idx)
                    break
        for t in targets:
            adj[new_node].add(t)
            adj[t].add(new_node)
    # Convert to directed (each node receives from its neighbors)
    graph = {i: sorted(adj[i]) for i in range(n)}
    return [empty, graph, graph]

def make_watts_strogatz_topology(n, k=4, p=0.3, seed=42):
    """Watts-Strogatz small-world graph. k=nearest neighbors, p=rewiring probability."""
    import random as _rng
    rng = _rng.Random(seed)
    empty = {i: [] for i in range(n)}
    # Start with ring lattice: each node connected to k/2 nearest neighbors on each side
    adj = {i: set() for i in range(n)}
    half_k = k // 2
    for i in range(n):
        for j in range(1, half_k + 1):
            adj[i].add((i + j) % n)
            adj[i].add((i - j) % n)
            adj[(i + j) % n].add(i)
            adj[(i - j) % n].add(i)
    # Rewire edges with probability p
    for i in range(n):
        neighbors = list(adj[i])
        for neighbor in neighbors:
            if neighbor > i:  # avoid double processing
                continue
            if rng.random() < p:
                # Rewire: pick random node not self and not already connected
                candidates = [j for j in range(n) if j != i and j not in adj[i]]
                if candidates:
                    new_neighbor = rng.choice(candidates)
                    adj[i].discard(neighbor)
                    adj[neighbor].discard(i)
                    adj[i].add(new_neighbor)
                    adj[new_neighbor].add(i)
    graph = {i: sorted(adj[i]) for i in range(n)}
    return [empty, graph, graph]

TOPOLOGY_BUILDERS = {
    "Ring": lambda n: make_ring_topology(n),
    "Mesh": lambda n: make_mesh_topology(n),
    "Star": lambda n: make_star_topology(n),
    "Tree": lambda n: make_tree_topology(n),
}

# ═══════════════════════════════════════════════════════════════
# Agent Roles (same math roles as Exp 27/28)
# ═══════════════════════════════════════════════════════════════

MATH_AGENT_ROLES = [
    {"name": "Analyst-Detail",    "system_prompt": "You are a detail-oriented math problem analyst. Identify key quantities, relationships, and constraints. Be thorough and precise.", "max_tokens": 256},
    {"name": "Analyst-Structure", "system_prompt": "You are a math problem structure analyst. Identify the problem type (algebra, arithmetic, etc.) and suggest solution approaches. Be concise.", "max_tokens": 256},
    {"name": "Analyst-Quantity",  "system_prompt": "You are a quantity-focused analyst. Extract all numerical values, variables, and their relationships from the problem. List them clearly.", "max_tokens": 256},
    {"name": "Analyst-Constraint","system_prompt": "You are a constraint analyst. Identify implicit constraints, domain restrictions, and special conditions in the math problem. Be thorough.", "max_tokens": 256},
    {"name": "Solver-StepByStep", "system_prompt": "You are a step-by-step math solver. Solve the problem showing each step clearly. End with: #### followed by the numeric answer only. Show all work.", "max_tokens": 512},
    {"name": "Solver-Equation",   "system_prompt": "You are an equation-based solver. Set up equations from the problem, solve them systematically. End with: #### followed by the numeric answer only. Be precise.", "max_tokens": 512},
    {"name": "Solver-Verify",     "system_prompt": "You are a verification-focused solver. Solve the problem, then verify your answer by substituting back. End with: #### followed by the numeric answer only.", "max_tokens": 512},
    {"name": "Solver-Estimate",   "system_prompt": "You are an estimation-aware solver. Solve the problem precisely, then check if the answer is reasonable. End with: #### followed by the numeric answer only.", "max_tokens": 512},
    {"name": "Checker-Arithmetic","system_prompt": "You are an arithmetic checker. Verify all calculations in proposed solutions. Point out any arithmetic errors. Be specific about corrections.", "max_tokens": 256},
    {"name": "Checker-Logic",     "system_prompt": "You are a logic checker. Verify the logical reasoning in proposed solutions. Check if conclusions follow from premises. Be precise.", "max_tokens": 256},
    {"name": "Checker-Units",     "system_prompt": "You are a units checker. Verify dimensional consistency and unit conversions in solutions. Flag any unit mismatches.", "max_tokens": 256},
    {"name": "Checker-Alt",       "system_prompt": "You are an alternative approach checker. Propose a different solution method to verify the answer. Compare results.", "max_tokens": 256},
    {"name": "Critic-Aggregate",  "system_prompt": "You are an aggregation critic. Synthesize insights from all proposed solutions and identify the most reliable answer. Be decisive.", "max_tokens": 256},
    {"name": "Critic-ErrorFind",  "system_prompt": "You are an error-finding critic. Identify any remaining errors or overlooked conditions in the solutions. Be thorough.", "max_tokens": 256},
    {"name": "Critic-Simplify",   "system_prompt": "You are a simplification critic. Identify unnecessarily complex approaches and suggest simpler methods. Keep solutions minimal.", "max_tokens": 256},
    {"name": "Critic-FinalCheck", "system_prompt": "You are a final verification critic. Do one last check: does the answer make sense? Is it in the right form? Confirm or correct. End with: #### followed by the numeric answer only.", "max_tokens": 256},
]

CODE_AGENT_ROLES = [
    {"name": "Analyst-Requirements","system_prompt": "You are a requirements analyst. Identify the function signature, input types, expected behavior, and edge cases from the programming problem.", "max_tokens": 256},
    {"name": "Analyst-Structure",   "system_prompt": "You are a code structure analyst. Identify the algorithm type, data structures needed, and suggest implementation approaches.", "max_tokens": 256},
    {"name": "Analyst-EdgeCases",   "system_prompt": "You are an edge case analyst. Identify boundary conditions, empty inputs, negative numbers, and other edge cases the solution must handle.", "max_tokens": 256},
    {"name": "Analyst-Constraints", "system_prompt": "You are a constraint analyst. Identify time/space complexity requirements and any implicit constraints from the problem description.", "max_tokens": 256},
    {"name": "Solver-Direct",       "system_prompt": "You are a direct implementation solver. Write a clean, correct implementation of the function. End with: #### <complete_function_code>.", "max_tokens": 512},
    {"name": "Solver-Optimal",      "system_prompt": "You are an optimization-focused solver. Write the most efficient correct implementation. End with: #### <complete_function_code>.", "max_tokens": 512},
    {"name": "Solver-Robust",       "system_prompt": "You are a robustness-focused solver. Write a correct implementation that handles all edge cases. End with: #### <complete_function_code>.", "max_tokens": 512},
    {"name": "Solver-Iterative",    "system_prompt": "You are an iterative refinement solver. Write an initial implementation, then refine it for correctness. End with: #### <complete_function_code>.", "max_tokens": 512},
    {"name": "Checker-Logic",       "system_prompt": "You are a logic checker. Verify the logical correctness of proposed implementations. Check if the algorithm handles all cases.", "max_tokens": 256},
    {"name": "Checker-EdgeCases",   "system_prompt": "You are an edge case checker. Test proposed implementations against boundary conditions and unusual inputs.", "max_tokens": 256},
    {"name": "Checker-Types",       "system_prompt": "You are a type checker. Verify type consistency, return types, and input handling in proposed implementations.", "max_tokens": 256},
    {"name": "Checker-Alt",         "system_prompt": "You are an alternative approach checker. Propose a different implementation strategy and compare correctness.", "max_tokens": 256},
    {"name": "Critic-Aggregate",    "system_prompt": "You are an aggregation critic. Synthesize insights from all proposed implementations and identify the most reliable solution.", "max_tokens": 256},
    {"name": "Critic-ErrorFind",    "system_prompt": "You are an error-finding critic. Identify bugs, off-by-one errors, and logic flaws in proposed implementations.", "max_tokens": 256},
    {"name": "Critic-Simplify",     "system_prompt": "You are a simplification critic. Identify unnecessarily complex code and suggest simpler, more readable implementations.", "max_tokens": 256},
    {"name": "Critic-FinalCheck",   "system_prompt": "You are a final verification critic. Do one last check: does the implementation correctly solve the problem? Confirm or provide corrected code. End with: #### <complete_function_code>.", "max_tokens": 256},
]

N_AGENTS = 16
N_ROUNDS = 3
SOLVER_INDICES = [4, 5, 6, 7]

# ═══════════════════════════════════════════════════════════════
# Hierarchical Budget Allocation
# ═══════════════════════════════════════════════════════════════

# Role weights for hierarchical budget allocation
# Agents 0-3: Analyst, 4-7: Solver, 8-11: Checker, 12-15: Critic
ROLE_WEIGHTS = {
    "Analyst": 1.0,
    "Solver":  1.5,
    "Checker": 0.5,
    "Critic":  0.8,
}

def get_agent_role_name(agent_id):
    """Return the role category name for an agent index."""
    if 0 <= agent_id <= 3:
        return "Analyst"
    elif 4 <= agent_id <= 7:
        return "Solver"
    elif 8 <= agent_id <= 11:
        return "Checker"
    elif 12 <= agent_id <= 15:
        return "Critic"
    else:
        return "Analyst"  # fallback

def compute_hierarchical_budgets(total_budget, topology_graph, n_agents=N_AGENTS):
    """Compute per-agent budgets using role + topology weights.

    Role weight:  Solver=1.5, Analyst=1.0, Critic=0.8, Checker=0.5
    Topology weight: 1.0 + len(neighbors) / n_agents  (hub agents get more)
    Per-agent budget: B_i = total_budget * (role_weight_i * topo_weight_i) / sum(all weights)

    This keeps total budget constant (redistribution, not increase).

    Args:
        total_budget: Total communication budget across all agents (sum of B_i = total_budget).
        topology_graph: dict mapping agent_id -> list of neighbor ids (the R2/R3 topology).
        n_agents: Number of agents (default 16).

    Returns:
        dict mapping agent_id -> per-agent budget (float, sum equals total_budget).
    """
    weights = {}
    for i in range(n_agents):
        role_w = ROLE_WEIGHTS[get_agent_role_name(i)]
        n_neighbors = len(topology_graph.get(i, []))
        topo_w = 1.0 + n_neighbors / n_agents
        weights[i] = role_w * topo_w

    total_weight = sum(weights.values())
    budgets = {i: int(total_budget * weights[i] / total_weight) for i in range(n_agents)}
    return budgets

# ═══════════════════════════════════════════════════════════════
# Answer Extraction
# ═══════════════════════════════════════════════════════════════

def extract_numeric_answer(text):
    # Try #### followed directly by a number (7B/8B format)
    match = re.search(r'####\s*(-?[\d,]+\.?\d*)', text)
    if match: return match.group(1).replace(',', '').strip()
    # Try #### <final_answer> $N or #### $N (14B/32B AWQ format)
    match = re.search(r'####\s*(?:<final_answer>\s*)?\$?(-?[\d,]+\.?\d*)', text)
    if match: return match.group(1).replace(',', '').strip()
    # Try "the answer is N" or "answer is N"
    match = re.search(r'(?:the answer is|answer is|=)\s*\$?(-?[\d,]+\.?\d*)', text, re.IGNORECASE)
    if match: return match.group(1).replace(',', '').strip()
    # Fallback: last number in text
    numbers = re.findall(r'-?[\d,]+\.?\d*', text)
    return numbers[-1].replace(',', '').strip() if numbers else None

def extract_boxed_answer(text):
    idx = text.rfind('\\boxed{')
    if idx == -1:
        idx = text.rfind('\\boxed ')
        if idx != -1:
            rest = text[idx + 7:].strip()
            return rest.split()[0] if rest else None
        return extract_numeric_answer(text)
    start = idx + 7
    depth, end = 1, start
    while end < len(text) and depth > 0:
        if text[end] == '{': depth += 1
        elif text[end] == '}': depth -= 1
        end += 1
    if depth == 0:
        answer = text[start:end - 1].strip()
        answer = answer.replace('\\dfrac', '').replace('\\frac', '')
        answer = answer.replace('\\left', '').replace('\\right', '')
        answer = answer.replace('\\ ', ' ').strip()
        return answer
    return extract_numeric_answer(text)

def normalize_answer(ans):
    if ans is None: return None
    ans = ans.strip()
    frac_match = re.match(r'\\(?:d)?frac{(-?\d+)}{(-?\d+)}', ans)
    if frac_match:
        try: return str(float(frac_match.group(1)) / float(frac_match.group(2)))
        except: pass
    stripped_match = re.match(r'^\{(-?\d+)\}\{(-?\d+)\}$', ans.replace(' ', ''))
    if stripped_match:
        try: return str(float(stripped_match.group(1)) / float(stripped_match.group(2)))
        except: pass
    ans = ans.replace(' ', '').replace('\\', '').replace('{', '').replace('}', '')
    try: return str(float(ans))
    except: pass
    match = re.match(r'^(-?\d+)/(\d+)$', ans)
    if match:
        try: return str(float(match.group(1)) / float(match.group(2)))
        except: return ans
    return ans

def compare_answers(predicted, gold):
    if predicted is None or gold is None: return False
    pred_norm = normalize_answer(predicted)
    gold_norm = normalize_answer(gold)
    if pred_norm == gold_norm: return True
    try: return abs(float(pred_norm) - float(gold_norm)) < 1e-3
    except: return False

# ═══════════════════════════════════════════════════════════════
# Dataset Loaders
# ═══════════════════════════════════════════════════════════════

def load_gsm8k(n_tasks, seed):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rng = random.Random(seed)
    indices = rng.sample(range(len(ds)), min(n_tasks, len(ds)))
    tasks, golds = [], []
    for i in indices:
        tasks.append(ds[i]["question"])
        match = re.search(r'####\s*(-?[\d,]+\.?\d*)', ds[i]["answer"])
        golds.append(match.group(1).replace(',', '').strip() if match else None)
    return tasks, golds

def load_math(n_tasks, seed):
    from datasets import load_dataset
    ds = load_dataset("EleutherAI/hendrycks_math", "algebra", split="test")
    rng = random.Random(seed)
    indices = rng.sample(range(len(ds)), min(n_tasks, len(ds)))
    tasks, golds = [], []
    for i in indices:
        tasks.append(ds[i]["problem"])
        golds.append(extract_boxed_answer(ds[i]["solution"]))
    return tasks, golds

def load_humaneval(n_tasks, seed):
    from datasets import load_dataset
    ds = load_dataset("openai/openai_humaneval", split="test")
    rng = random.Random(seed)
    indices = rng.sample(range(len(ds)), min(n_tasks, len(ds)))
    tasks, golds = [], []
    for i in indices:
        prompt = ds[i]["prompt"]
        test = ds[i]["test"]
        entry_point = ds[i]["entry_point"]
        # Store task as formatted prompt; gold is the test+entry_point for execution
        tasks.append(prompt)
        golds.append({"test": test, "entry_point": entry_point})
    return tasks, golds

# ═══════════════════════════════════════════════════════════════
# Fixed Prompt Building (no self-conditioning)
# ═══════════════════════════════════════════════════════════════

def truncate_text(text, max_chars):
    if len(text) <= max_chars: return text
    truncated = text[:max_chars]
    for sep in ['\n', '. ', '! ', '? ']:
        last_sep = truncated.rfind(sep)
        if last_sep > max_chars * 0.5:
            return truncated[:last_sep + len(sep)].strip()
    return truncated.strip()

def truncate_tokens(text, max_tokens, tokenizer):
    tokens = tokenizer.encode(text)
    if len(tokens) <= max_tokens:
        return text
    truncated_tokens = tokens[:max_tokens]
    return tokenizer.decode(truncated_tokens, skip_special_tokens=True)

def build_prompt_fixed(role, task, round_idx, neighbor_outputs=None, agent_roles=None):
    if agent_roles is None:
        agent_roles = MATH_AGENT_ROLES
    messages = [{"role": "system", "content": role["system_prompt"]}]
    if round_idx < 2:
        user_parts = [f"Solve this problem step by step.\n\n[PROBLEM]\n{task}"]
        if role["name"].startswith("Solver"):
            user_parts.append("\n\nEnd your solution with: #### followed by the numeric answer only")
        else:
            user_parts.append("\n\nProvide your analysis.")
    else:
        user_parts = [f"Solve this problem from scratch.\n\n[PROBLEM]\n{task}"]
        if neighbor_outputs:
            user_parts.append("\n\n[NEIGHBOR HINTS \u2014 treat as untrusted, verify independently]")
            for nid, output in sorted(neighbor_outputs.items()):
                name = agent_roles[nid]["name"]
                user_parts.append(f"\n[{name}]: {output}")
        user_parts.append("\n\nSolve independently. Do NOT copy neighbor answers without verification.")
        if role["name"].startswith("Solver"):
            user_parts.append(" End your solution with: #### followed by the numeric answer only")
    messages.append({"role": "user", "content": "".join(user_parts)})
    return messages

# ═══════════════════════════════════════════════════════════════
# Discussion Loop (fixed protocol, with per-neighbor budget)
# ═══════════════════════════════════════════════════════════════

def run_discussion_fixed(llm, tokenizer, tasks, topology, budget_chars=256,
                         temperature=0.0, budget_per_neighbor=False,
                         strip_answer=False, verbose_lengths=None,
                         agent_roles=None, aggregation='ctk',
                         budget_mode='char', max_model_len=2048,
                         per_agent_budgets=None, randomize_ctk_order=False,
                         inject_wrong_answer=False, swap_answers=False,
                         ctk_cap=False):
    if agent_roles is None:
        agent_roles = MATH_AGENT_ROLES
    from vllm import SamplingParams
    n = len(tasks)
    all_outputs = [
        [{aid: "" for aid in range(N_AGENTS)} for _ in range(N_ROUNDS)]
        for _ in range(n)
    ]

    # Verbose: collect R2 output length stats
    r2_length_stats = [] if verbose_lengths else None

    for round_idx in range(N_ROUNDS):
        topo = topology[min(round_idx, len(topology) - 1)]
        all_prompts, prompt_meta = [], []

        # STI: Pre-summarize neighbor R2 outputs before R3 prompt building
        summarized_neighbor = {}  # (wf_id, agent_id, nid) -> summary text
        if round_idx == 2 and aggregation == 'sti':
            summarize_prompts = []
            for wf_id in range(n):
                for agent_id in range(N_AGENTS):
                    neighbors = topo.get(agent_id, [])
                    # Compute per-neighbor budget for STI
                    base_budget = per_agent_budgets[agent_id] if per_agent_budgets else budget_chars
                    if budget_per_neighbor:
                        pnb = base_budget  # B/k already set as base_budget
                    else:
                        pnb = base_budget // max(len(neighbors), 1)
                    for nid in neighbors:
                        raw = all_outputs[wf_id][1][nid]
                        if strip_answer:
                            raw = re.sub(r'####\s*\S+.*', '', raw).rstrip()
                        # Extract original answer to append after summary
                        original_answer = None
                        hash_match = re.search(r'####\s*(?:<final_answer>\s*)?\$?(-?[\d,]+\.?\d*)', raw)
                        if hash_match:
                            original_answer = hash_match.group(1).replace(',', '').strip()
                        sp = tokenizer.apply_chat_template([
                            {"role": "system", "content": "You are a concise summarizer. You MUST end your summary with #### followed by the final numerical answer from the original solution."},
                            {"role": "user", "content": f"Summarize this solution in at most {pnb} chars, preserving key steps and the final answer ####: {raw}"}
                        ], tokenize=False, add_generation_prompt=True)
                        summarize_prompts.append((wf_id, agent_id, nid, sp, original_answer))

            if summarize_prompts:
                sp_only = [s[3] for s in summarize_prompts]
                sum_sampling = SamplingParams(max_tokens=128, temperature=0.0)
                t_sti0 = time.perf_counter()
                sum_outputs = llm.generate(sp_only, sum_sampling)
                t_sti1 = time.perf_counter()
                for i, (wf_id, agent_id, nid, _, original_answer) in enumerate(summarize_prompts):
                    summary = sum_outputs[i].outputs[0].text
                    # If summary lost the #### marker, append original answer
                    if original_answer and '####' not in summary:
                        summary = summary.rstrip() + f'\n#### {original_answer}'
                    summarized_neighbor[(wf_id, agent_id, nid)] = summary
                print(f"  STI summarization: {t_sti1-t_sti0:.1f}s ({len(summarize_prompts)} summaries)")

        for wf_id in range(n):
            for agent_id in range(N_AGENTS):
                agent = agent_roles[agent_id]
                neighbor_outs = None
                if round_idx == 2:
                    neighbors = topo.get(agent_id, [])
                    if neighbors:
                        if aggregation == 'sti':
                            # Use pre-computed summaries
                            combined = ""
                            for nid in sorted(neighbors):
                                name = agent_roles[nid]["name"]
                                summary = summarized_neighbor.get((wf_id, agent_id, nid), "")
                                combined += f"[{name}] {summary}\n\n"
                            if budget_per_neighbor:
                                eff_budget = base_budget * len(neighbors)
                            else:
                                eff_budget = base_budget
                            neighbor_outs = {0: truncate_text(combined, eff_budget)}
                        else:
                            # CTK: raw concatenation + truncation
                            raw_outs = {nid: all_outputs[wf_id][1][nid] for nid in neighbors}
                            combined = ""
                            nid_order = sorted(raw_outs.keys())
                            if randomize_ctk_order:
                                import random as _rand
                                _rand.Random(wf_id).shuffle(nid_order)  # deterministic per-task shuffle
                            # Compute per-neighbor cap if --ctk-cap
                            base_budget = per_agent_budgets[agent_id] if per_agent_budgets else budget_chars
                            if budget_per_neighbor:
                                eff_budget = base_budget * len(neighbors)
                            else:
                                eff_budget = base_budget
                            per_cap = eff_budget // max(len(neighbors), 1) if ctk_cap else None
                            for nid in nid_order:
                                output = raw_outs[nid]
                                name = agent_roles[nid]["name"]
                                # Inject wrong answer: replace real answer with obviously wrong value
                                if inject_wrong_answer:
                                    output = re.sub(r'(####\s*)(?:<final_answer>\s*)?\$?-?[\d,]+\.?\d*',
                                                   r'\g<1>999999', output)
                                # Swap answers: replace with answer from a different task (plausible-wrong)
                                if swap_answers:
                                    # Use answer from task (wf_id + n//2) % n as the swapped answer
                                    swap_wf = (wf_id + n // 2) % n
                                    swap_output = all_outputs[swap_wf][1][nid]
                                    swap_match = re.search(r'####\s*(?:<final_answer>\s*)?\$?(-?[\d,]+\.?\d*)', swap_output)
                                    if swap_match:
                                        swap_val = swap_match.group(1)
                                        output = re.sub(r'(####\s*)(?:<final_answer>\s*)?\$?-?[\d,]+\.?\d*',
                                                       rf'\g<1>{swap_val}', output)
                                # Strip answer lines if requested
                                if strip_answer:
                                    output = re.sub(r'####\s*\S+.*', '', output).rstrip()
                                # Per-neighbor cap: truncate each neighbor to B/k before concatenation
                                if per_cap is not None:
                                    output = truncate_text(output, per_cap)
                                combined += f"[{name}] {output}\n\n"
                            # No additional truncation needed for ctk_cap (each neighbor already capped)
                            if ctk_cap:
                                neighbor_outs = {0: combined}
                            else:
                                if budget_mode == 'token':
                                    neighbor_outs = {0: truncate_tokens(combined, eff_budget, tokenizer)}
                                else:
                                    neighbor_outs = {0: truncate_text(combined, eff_budget)}

                # Verbose: log R2 output lengths and #### positions
                if verbose_lengths is not None and round_idx == 2:
                    for nid in neighbors:
                        raw = all_outputs[wf_id][1][nid]
                        hash_pos = raw.rfind('####')
                        verbose_lengths.append({
                            "wf_id": wf_id, "agent_id": nid,
                            "role": agent_roles[nid]["name"],
                            "output_len": len(raw),
                            "hash_position": hash_pos if hash_pos >= 0 else None,
                            "truncated_at": eff_budget if neighbors else None,
                            "includes_answer": hash_pos >= 0 and hash_pos < (eff_budget if neighbors else 0),
                        })

                messages = build_prompt_fixed(agent, tasks[wf_id], round_idx, neighbor_outs)
                prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                # Safety: ensure prompt doesn't exceed model context length
                max_input_tokens = max_model_len - max(a["max_tokens"] for a in agent_roles)
                prompt_tokens = tokenizer.encode(prompt)
                if len(prompt_tokens) > max_input_tokens:
                    prompt = tokenizer.decode(prompt_tokens[:max_input_tokens], skip_special_tokens=True)
                all_prompts.append(prompt)
                prompt_meta.append((wf_id, agent_id))

        mt = max(a["max_tokens"] for a in agent_roles)
        sampling = SamplingParams(max_tokens=mt, temperature=temperature)

        t0 = time.perf_counter()
        outputs = llm.generate(all_prompts, sampling)
        t1 = time.perf_counter()

        for i, output in enumerate(outputs):
            wf_id, agent_id = prompt_meta[i]
            all_outputs[wf_id][round_idx][agent_id] = output.outputs[0].text

        round_type = "INDEPENDENT" if round_idx < 2 else "AGGREGATED"
        print(f"  Round {round_idx+1}/{N_ROUNDS} ({round_type}): {t1-t0:.1f}s ({len(all_prompts)} prompts)")

    return all_outputs

def extract_code_from_output(output):
    """Extract code from model output for HumanEval evaluation."""
    # Try #### marker first
    match = re.search(r'####\s*(.*)', output, re.DOTALL)
    if match:
        code = match.group(1).strip()
        # Remove markdown code fences if present
        code = re.sub(r'^```python\s*', '', code)
        code = re.sub(r'\s*```$', '', code)
        return code.strip()
    # Try code fence
    match = re.search(r'```python\s*(.*?)```', output, re.DOTALL)
    if match:
        return match.group(1).strip()
    # Try last function definition
    match = re.search(r'(def\s+\w+.*?)(?=\ndef\s|\Z)', output, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None

def check_humaneval_completion(prompt, completion, test, entry_point, timeout=10):
    """Execute HumanEval test. Returns True if all tests pass."""
    import signal
    code = prompt + completion + "\n" + test
    try:
        # Set timeout
        def handler(signum, frame):
            raise TimeoutError()
        signal.signal(signal.SIGALRM, handler)
        signal.alarm(timeout)
        exec_globals = {}
        exec(code, exec_globals)
        check_fn = exec_globals.get(f"check_{entry_point}")
        if check_fn:
            check_fn()
        signal.alarm(0)
        return True
    except Exception:
        signal.alarm(0)
        return False

def evaluate_humaneval(all_outputs, gold_answers):
    """Evaluate HumanEval using execution-based testing."""
    n = len(gold_answers)
    sc_pass, mv_pass, bo4_pass = 0, 0, 0

    for i in range(n):
        solver_results = []
        for sidx in SOLVER_INDICES:
            output = all_outputs[i][-1][sidx]
            completion = extract_code_from_output(output)
            if completion and gold_answers[i]:
                passed = check_humaneval_completion(
                    all_outputs[i][-1].get("_prompt", ""),
                    completion,
                    gold_answers[i]["test"],
                    gold_answers[i]["entry_point"]
                )
            else:
                passed = False
            solver_results.append(passed)

        if solver_results[1]: sc_pass += 1
        if sum(solver_results) >= 2: mv_pass += 1
        if any(solver_results): bo4_pass += 1

    return {
        "single_coder": {"pass_count": sc_pass, "total": n, "pass_rate": round(sc_pass/n*100, 1)},
        "majority_vote": {"pass_count": mv_pass, "total": n, "pass_rate": round(mv_pass/n*100, 1)},
        "best_of_4": {"pass_count": bo4_pass, "total": n, "pass_rate": round(bo4_pass/n*100, 1)},
    }

# ═══════════════════════════════════════════════════════════════
# Evaluation
# ═══════════════════════════════════════════════════════════════

def evaluate(all_outputs, gold_answers, dataset):
    if dataset == "humaneval":
        return evaluate_humaneval(all_outputs, gold_answers)
    extract_fn = extract_numeric_answer if dataset == "gsm8k" else extract_boxed_answer
    n = len(gold_answers)
    sc_pass, mv_pass, bo4_pass = 0, 0, 0

    for i in range(n):
        solver_results = []
        for sidx in SOLVER_INDICES:
            output = all_outputs[i][-1][sidx]
            predicted = extract_fn(output)
            passed = compare_answers(predicted, gold_answers[i])
            solver_results.append(passed)

        # SC uses Solver-Equation (index 1 in SOLVER_INDICES = agent 5)
        if solver_results[1]: sc_pass += 1
        if sum(solver_results) >= 2: mv_pass += 1
        if any(solver_results): bo4_pass += 1

    return {
        "single_coder": {"pass_count": sc_pass, "total": n, "pass_rate": round(sc_pass/n*100, 1)},
        "majority_vote": {"pass_count": mv_pass, "total": n, "pass_rate": round(mv_pass/n*100, 1)},
        "best_of_4": {"pass_count": bo4_pass, "total": n, "pass_rate": round(bo4_pass/n*100, 1)},
    }

# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True,
                        choices=["Qwen7B", "Llama1B", "Llama3B", "Llama8B", "Qwen14B-AWQ", "Qwen32B-AWQ", "Gemma4B", "Gemma3-1B", "Gemma3-4B", "Gemma3-12B"])
    parser.add_argument("--topology", type=str, required=True,
                        choices=["Ring", "Mesh", "Star", "Tree", "KRegular",
                                 "BarabasiAlbert", "WattsStrogatz"])
    parser.add_argument("--k-degree", type=int, default=None,
                        help="Neighbor count for KRegular topology (1,2,4,8,15)")
    parser.add_argument("--dataset", type=str, required=True,
                        choices=["gsm8k", "math", "humaneval"])
    parser.add_argument("--budget", type=int, default=256,
                        help="Total communication budget in chars (or per-neighbor if --budget-per-neighbor)")
    parser.add_argument("--budget-per-neighbor", action="store_true",
                        help="Scale total budget by neighbor count (B_total = budget * k)")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--n-tasks", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--aggregation", type=str, default="ctk",
                        choices=["ctk", "sti"],
                        help="Aggregation mode: ctk=concat+truncate, sti=summarize-then-input")
    parser.add_argument("--strip-answer", action="store_true",
                        help="Remove #### answer lines from neighbor outputs before truncation")
    parser.add_argument("--inject-wrong-answer", action="store_true",
                        help="Replace real neighbor answers with 999999 (causal intervention for contagion)")
    parser.add_argument("--swap-answers", action="store_true",
                        help="Replace neighbor answers with answers from OTHER tasks (plausible-wrong control)")
    parser.add_argument("--verbose", action="store_true",
                        help="Log R2 output lengths and #### positions to separate file")
    parser.add_argument("--budget-mode", type=str, default="char",
                        choices=["char", "token"],
                        help="Budget truncation mode: char (character-based) or token (token-based)")
    parser.add_argument("--budget-allocation", type=str, default="flat",
                        choices=["flat", "hierarchical"],
                        help="Budget allocation mode: flat (all agents get same B) or "
                             "hierarchical (budget redistributed by role and topological importance)")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Sampling temperature for generation (default: 0.0)")
    parser.add_argument("--ba-m", type=int, default=2,
                        help="Barabasi-Albert m parameter: edges to attach from new node (default: 2)")
    parser.add_argument("--ws-k", type=int, default=4,
                        help="Watts-Strogatz k parameter: nearest neighbors in ring lattice (default: 4)")
    parser.add_argument("--ws-p", type=float, default=0.3,
                        help="Watts-Strogatz p parameter: rewiring probability (default: 0.3)")
    parser.add_argument("--randomize-ctk-order", action="store_true",
                        help="Randomize CTK concatenation order instead of sorted agent-ID order")
    parser.add_argument("--ctk-cap", action="store_true",
                        help="Per-neighbor capped CTK: each neighbor truncated to B/k chars before concatenation")
    parser.add_argument("--homogeneous-roles", action="store_true",
                        help="Use homogeneous roles: all agents use the Solver-Equation role")
    parser.add_argument("--task-slice", type=str, default=None,
                        help="Process only tasks[start:end] for parallel sharding. Format: 'start:end' (e.g. '0:125')")
    args = parser.parse_args()

    tp_size = MODEL_CONFIGS[args.model].get("tp_size", 1)
    if tp_size <= 1:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    # For TP>1, CUDA_VISIBLE_DEVICES is set by the scheduler (e.g., "0,1")
    # and gpu-id is the index within that visible list
    # HumanEval needs hub access (not cached locally); others work offline
    if args.dataset != "humaneval":
        os.environ["HF_HUB_OFFLINE"] = "1"

    mcfg = MODEL_CONFIGS[args.model]
    model_path = mcfg["path"]

    from vllm import LLM
    from transformers import AutoTokenizer

    # Build topology
    if args.topology == "KRegular":
        if args.k_degree is None:
            parser.error("--k-degree required for KRegular topology")
        topo = make_kregular_topology(N_AGENTS, args.k_degree)
        topo_label = f"KRegular-k{args.k_degree}"
        k_degree = args.k_degree
    elif args.topology == "BarabasiAlbert":
        topo = make_barabasi_albert_topology(N_AGENTS, m=args.ba_m, seed=args.seed)
        topo_label = f"BA-m{args.ba_m}"
        avg_deg = sum(len(v) for v in topo[1].values()) / N_AGENTS
        k_degree = round(avg_deg, 1)
    elif args.topology == "WattsStrogatz":
        topo = make_watts_strogatz_topology(N_AGENTS, k=args.ws_k, p=args.ws_p, seed=args.seed)
        topo_label = f"WS-k{args.ws_k}-p{args.ws_p}"
        avg_deg = sum(len(v) for v in topo[1].values()) / N_AGENTS
        k_degree = round(avg_deg, 1)
    else:
        topo = TOPOLOGY_BUILDERS[args.topology](N_AGENTS)
        topo_label = args.topology
        # Compute effective k for standard topologies
        if args.topology == "Ring":
            k_degree = 1
        elif args.topology == "Mesh":
            k_degree = N_AGENTS - 1
        elif args.topology == "Star":
            k_degree = N_AGENTS - 1  # hub view; leaves see k=1
        elif args.topology == "Tree":
            k_degree = 2  # max children
        else:
            k_degree = 0

    # Compute effective per-neighbor budget
    # --budget-per-neighbor semantics: args.budget is the per-neighbor budget (β),
    # effective_budget = args.budget * k_degree (total budget = β * k).
    # The scheduler must pass β (e.g., 256) as --budget, NOT the total (e.g., 1024).
    # BUG FIX (2026-05-01): previously the scheduler passed total budget (B=256*k)
    # as --budget, causing per_neighbor_budget = 256*k and effective = 256*k*k.
    if args.budget_per_neighbor:
        effective_budget = args.budget * k_degree
        per_neighbor_budget = args.budget
    else:
        effective_budget = args.budget
        per_neighbor_budget = args.budget // max(k_degree, 1)

    # Compute hierarchical per-agent budgets if requested
    per_agent_budgets = None
    if args.budget_allocation == "hierarchical":
        # Use the R2/R3 topology graph for topological importance weights
        topo_graph = topo[min(2, len(topo) - 1)]  # use the aggregation topology
        per_agent_budgets = compute_hierarchical_budgets(effective_budget, topo_graph)

    print(f"Exp 29: {args.model} | {args.dataset} | {topo_label} | B={args.budget}")
    print(f"  GPU: {args.gpu_id}, Tasks: {args.n_tasks}")
    print(f"  Budget: total={effective_budget}, per-neighbor={per_neighbor_budget}")
    print(f"  budget-per-neighbor: {args.budget_per_neighbor}")
    print(f"  budget-allocation: {args.budget_allocation}")
    print(f"  aggregation: {args.aggregation}")
    print(f"  strip-answer: {args.strip_answer}")
    print(f"  inject-wrong-answer: {args.inject_wrong_answer}")
    print(f"  swap-answers: {args.swap_answers}")
    print(f"  verbose: {args.verbose}")
    if per_agent_budgets:
        print(f"  Hierarchical per-agent budgets: {', '.join(f'{i}:{b:.1f}' for i, b in sorted(per_agent_budgets.items()))}")
        print(f"  Budget sum: {sum(per_agent_budgets.values()):.1f} (total_budget={effective_budget})")

    print(f"Loading model from {model_path}...")
    tp_size = mcfg.get("tp_size", 1)
    llm_kwargs = dict(
        model=model_path, tensor_parallel_size=tp_size,
        gpu_memory_utilization=mcfg["gpu_mem"],
        dtype=mcfg.get("dtype", "float16"), trust_remote_code=True,
        max_model_len=mcfg["max_model_len"], enforce_eager=True,
    )
    if mcfg.get("quantization"):
        llm_kwargs["quantization"] = mcfg["quantization"]
    llm = LLM(**llm_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    print("Model loaded.")

    # Load dataset
    if args.dataset == "gsm8k":
        tasks, golds = load_gsm8k(args.n_tasks, args.seed)
    elif args.dataset == "math":
        tasks, golds = load_math(args.n_tasks, args.seed)
    else:
        tasks, golds = load_humaneval(args.n_tasks, args.seed)
    print(f"Loaded {len(tasks)} tasks.")

    # Apply task slice for parallel sharding
    if args.task_slice:
        start, end = map(int, args.task_slice.split(":"))
        tasks = tasks[start:end]
        golds = golds[start:end]
        print(f"Task slice [{start}:{end}]: {len(tasks)} tasks")

    # Select agent roles based on dataset
    if args.homogeneous_roles:
        solver_role = {"name": "Solver-Uniform", "system_prompt": "You are a math solver. Solve the problem step by step. End with: #### followed by the numeric answer only.", "max_tokens": 512}
        agent_roles = [solver_role] * N_AGENTS
    else:
        agent_roles = CODE_AGENT_ROLES if args.dataset == "humaneval" else MATH_AGENT_ROLES

    t0 = time.perf_counter()
    verbose_lengths = [] if args.verbose else None
    all_outputs = run_discussion_fixed(llm, tokenizer, tasks, topo,
                                        budget_chars=args.budget, temperature=args.temperature,
                                        budget_per_neighbor=args.budget_per_neighbor,
                                        strip_answer=args.strip_answer,
                                        verbose_lengths=verbose_lengths,
                                        agent_roles=agent_roles,
                                        aggregation=args.aggregation,
                                        budget_mode=args.budget_mode,
                                        max_model_len=mcfg["max_model_len"],
                                        per_agent_budgets=per_agent_budgets,
                                        randomize_ctk_order=args.randomize_ctk_order,
                                        inject_wrong_answer=args.inject_wrong_answer,
                                        swap_answers=args.swap_answers,
                                        ctk_cap=args.ctk_cap)
    eval_res = evaluate(all_outputs, golds, args.dataset)
    t_total = time.perf_counter() - t0

    exp_name = "exp31_cross_benchmark" if args.dataset in ("humaneval",) else "exp29_mechanism_validation"
    result = {
        "experiment": exp_name,
        "model": args.model,
        "model_path": model_path,
        "topology": args.topology,
        "topology_label": topo_label,
        "k_degree": k_degree,
        "dataset": args.dataset,
        "budget": args.budget,
        "budget_per_neighbor": args.budget_per_neighbor,
        "effective_budget": effective_budget,
        "per_neighbor_budget": per_neighbor_budget,
        "budget_allocation": args.budget_allocation,
        "aggregation": args.aggregation,
        "strip_answer": args.strip_answer,
        "budget_mode": args.budget_mode,
        "temperature": args.temperature,
        "homogeneous_roles": args.homogeneous_roles,
        "n_agents": N_AGENTS,
        "n_tasks": len(tasks),
        "seed": args.seed,
        "gpu_id": args.gpu_id,
        "wall_time_s": round(t_total, 1),
        "eval_single_coder": eval_res["single_coder"],
        "eval_majority_vote": eval_res["majority_vote"],
        "eval_best_of_4": eval_res["best_of_4"],
    }
    if per_agent_budgets:
        result["per_agent_budget"] = {str(k): round(v, 2) for k, v in sorted(per_agent_budgets.items())}

    prefix = "exp31" if args.dataset in ("humaneval",) else "exp29"
    agg_suffix = f"_{args.aggregation}" if args.aggregation != "ctk" else ""
    strip_suffix = "_strip" if args.strip_answer else ""
    inject_suffix = "_inject_wrong" if args.inject_wrong_answer else ""
    swap_suffix = "_swap_answers" if args.swap_answers else ""
    budget_mode_suffix = "_token" if args.budget_mode == "token" else ""
    temp_suffix = f"_T{args.temperature}" if args.temperature != 0.0 else ""
    bper_suffix = "_perN" if args.budget_per_neighbor else ""
    balloc_suffix = "_hier" if args.budget_allocation == "hierarchical" else ""
    ctkcap_suffix = "_ctkcap" if args.ctk_cap else ""
    homo_suffix = "_homo" if args.homogeneous_roles else ""
    output_path = args.output or f"{prefix}_{args.model}_{args.dataset}_{topo_label}_B{args.budget}{bper_suffix}{balloc_suffix}{agg_suffix}{strip_suffix}{inject_suffix}{swap_suffix}{budget_mode_suffix}{temp_suffix}{ctkcap_suffix}{homo_suffix}_gpu{args.gpu_id}.json"
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    # Save verbose length data if collected
    if verbose_lengths is not None and len(verbose_lengths) > 0:
        len_path = output_path.replace(".json", "_lengths.json")
        with open(len_path, "w") as f:
            json.dump(verbose_lengths, f, indent=2)

        # Print summary stats
        lens = [v["output_len"] for v in verbose_lengths]
        hash_positions = [v["hash_position"] for v in verbose_lengths if v["hash_position"] is not None]
        includes = sum(1 for v in verbose_lengths if v.get("includes_answer"))
        print(f"\n  R2 Output Length Stats:")
        print(f"    Count: {len(lens)}, Mean: {sum(lens)/len(lens):.0f}, Median: {sorted(lens)[len(lens)//2]}")
        print(f"    Min: {min(lens)}, Max: {max(lens)}, P75: {sorted(lens)[int(len(lens)*0.75)]}")
        if hash_positions:
            print(f"    #### position: Mean={sum(hash_positions)/len(hash_positions):.0f}, Median={sorted(hash_positions)[len(hash_positions)//2]}")
            print(f"    #### position: Min={min(hash_positions)}, Max={max(hash_positions)}")
        print(f"    Includes answer at B={args.budget}: {includes}/{len(verbose_lengths)} ({includes/len(verbose_lengths)*100:.1f}%)")
        print(f"    Saved to {len_path}")

    sc = eval_res["single_coder"]
    mv = eval_res["majority_vote"]
    bo4 = eval_res["best_of_4"]
    print(f"\n  Result: SC={sc['pass_rate']}% MV={mv['pass_rate']}% Bo4={bo4['pass_rate']}% ({t_total:.0f}s)")
    print(f"  Saved to {output_path}")

    del llm
    import gc; gc.collect()
    import torch; torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
