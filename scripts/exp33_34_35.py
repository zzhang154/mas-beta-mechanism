#!/usr/bin/env python3
"""
Exp 33-35: Round-Count Ablation, Agent-Count Ablation, Length-Matched Contagion Control

Extends exp29_mechanism_validation.py with:
  - Exp 33: --n-rounds (4-6) — does topology affect quality with more rounds?
  - Exp 34: --n-agents (8-48) — does B/k finding hold at different agent counts?
  - Exp 35: --contagion-mode (strip-pad, random) — isolate answer contagion from context dilution

Usage:
  # Exp 33: round-count ablation
  python exp33_34_35.py --model Qwen7B --topology Ring --n-rounds 4 --dataset gsm8k --gpu-id 0
  python exp33_34_35.py --model Qwen7B --topology Mesh --n-rounds 6 --dataset gsm8k --gpu-id 1

  # Exp 34: agent-count ablation
  python exp33_34_35.py --model Qwen7B --topology Ring --n-agents 32 --dataset gsm8k --gpu-id 0
  python exp33_34_35.py --model Qwen7B --topology Mesh --n-agents 8 --budget-per-neighbor --dataset gsm8k --gpu-id 1

  # Exp 35: length-matched contagion control
  python exp33_34_35.py --model Qwen7B --topology Ring --budget 768 --contagion-mode strip-pad --dataset gsm8k --gpu-id 0
  python exp33_34_35.py --model Qwen7B --topology Ring --budget 768 --contagion-mode random --dataset gsm8k --gpu-id 1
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

def make_erdosrenyi_topology(n, avg_k, seed=42):
    """Erdős–Rényi G(n,p) with expected degree ≈ avg_k. Returns [empty, graph, graph]."""
    import random
    rng = random.Random(seed)
    p = min(avg_k / max(n - 1, 1), 1.0)
    empty = {i: [] for i in range(n)}
    graph = {i: [] for i in range(n)}
    for i in range(n):
        for j in range(n):
            if i != j and rng.random() < p:
                graph[j].append(i)  # j receives from i
    # Ensure every node has at least 1 neighbor (avoid isolated nodes)
    for i in range(n):
        if not graph[i]:
            neighbor = (i + 1) % n
            graph[i].append(neighbor)
    for i in range(n):
        graph[i] = sorted(set(graph[i]))
    return [empty, graph, graph]

TOPOLOGY_BUILDERS = {
    "Ring": lambda n: make_ring_topology(n),
    "Mesh": lambda n: make_mesh_topology(n),
    "Star": lambda n: make_star_topology(n),
    "Tree": lambda n: make_tree_topology(n),
    "ErdosRenyi": lambda n: make_erdosrenyi_topology(n, avg_k=4),
}

def make_barabasi_albert_topology(n, m=2, seed=42):
    """Barabasi-Albert preferential attachment graph. Each new node attaches to m existing nodes."""
    import random
    rng = random.Random(seed)
    empty = {i: [] for i in range(n)}
    # Start with m+1 fully connected nodes
    graph = {i: [] for i in range(n)}
    if n <= m:
        for i in range(n):
            graph[i] = [j for j in range(n) if j != i]
        return [empty, graph, graph]
    # Initial clique of m+1 nodes
    for i in range(m + 1):
        graph[i] = [j for j in range(m + 1) if j != i]
    # Add remaining nodes with preferential attachment
    degrees = [len(graph[i]) for i in range(n)]
    for new_node in range(m + 1, n):
        # Select m targets with probability proportional to degree
        targets = set()
        attempts = 0
        while len(targets) < m and attempts < 1000:
            total_deg = sum(degrees[:new_node])
            if total_deg == 0:
                target = rng.randint(0, new_node - 1)
            else:
                r = rng.random() * total_deg
                cumsum = 0
                target = 0
                for i in range(new_node):
                    cumsum += degrees[i]
                    if cumsum > r:
                        target = i
                        break
            targets.add(target)
            attempts += 1
        for t in targets:
            graph[new_node].append(t)
            graph[t].append(new_node)
            degrees[new_node] += 1
            degrees[t] += 1
    # Convert to directed (j receives from i)
    directed = {i: sorted(set(graph[i])) for i in range(n)}
    return [empty, directed, directed]

def make_watts_strogatz_topology(n, k=4, p=0.3, seed=42):
    """Watts-Strogatz small-world graph. k=initial neighbors per side, p=rewiring probability."""
    import random
    rng = random.Random(seed)
    empty = {i: [] for i in range(n)}
    # Start with ring lattice: each node connected to k/2 neighbors on each side
    graph = {i: [] for i in range(n)}
    half_k = k // 2
    for i in range(n):
        for offset in range(1, half_k + 1):
            j = (i + offset) % n
            graph[i].append(j)
            graph[j].append(i)
    # Rewire each edge with probability p
    for i in range(n):
        new_neighbors = []
        for j in graph[i]:
            if rng.random() < p:
                # Rewire to random node (not self, not already connected)
                candidates = [x for x in range(n) if x != i and x not in graph[i] and x not in new_neighbors]
                if candidates:
                    new_j = rng.choice(candidates)
                    new_neighbors.append(new_j)
                else:
                    new_neighbors.append(j)
            else:
                new_neighbors.append(j)
        graph[i] = list(set(new_neighbors))
    # Ensure no self-loops
    for i in range(n):
        graph[i] = [j for j in set(graph[i]) if j != i]
    # Convert to directed (j receives from i)
    directed = {i: sorted(graph[i]) for i in range(n)}
    return [empty, directed, directed]

# ═══════════════════════════════════════════════════════════════
# Agent Roles (same math roles as Exp 27/28)
# ═══════════════════════════════════════════════════════════════

MATH_AGENT_ROLES = [
    {"name": "Analyst-Detail",    "system_prompt": "You are a detail-oriented math problem analyst. Identify key quantities, relationships, and constraints. Be thorough and precise.", "max_tokens": 256},
    {"name": "Analyst-Structure", "system_prompt": "You are a math problem structure analyst. Identify the problem type (algebra, arithmetic, etc.) and suggest solution approaches. Be concise.", "max_tokens": 256},
    {"name": "Analyst-Quantity",  "system_prompt": "You are a quantity-focused analyst. Extract all numerical values, variables, and their relationships from the problem. List them clearly.", "max_tokens": 256},
    {"name": "Analyst-Constraint","system_prompt": "You are a constraint analyst. Identify implicit constraints, domain restrictions, and special conditions in the math problem. Be thorough.", "max_tokens": 256},
    {"name": "Solver-StepByStep", "system_prompt": "You are a step-by-step math solver. Solve the problem showing each step clearly. End with: #### <final_answer>. Show all work.", "max_tokens": 512},
    {"name": "Solver-Equation",   "system_prompt": "You are an equation-based solver. Set up equations from the problem, solve them systematically. End with: #### <final_answer>. Be precise.", "max_tokens": 512},
    {"name": "Solver-Verify",     "system_prompt": "You are a verification-focused solver. Solve the problem, then verify your answer by substituting back. End with: #### <final_answer>.", "max_tokens": 512},
    {"name": "Solver-Estimate",   "system_prompt": "You are an estimation-aware solver. Solve the problem precisely, then check if the answer is reasonable. End with: #### <final_answer>.", "max_tokens": 512},
    {"name": "Checker-Arithmetic","system_prompt": "You are an arithmetic checker. Verify all calculations in proposed solutions. Point out any arithmetic errors. Be specific about corrections.", "max_tokens": 256},
    {"name": "Checker-Logic",     "system_prompt": "You are a logic checker. Verify the logical reasoning in proposed solutions. Check if conclusions follow from premises. Be precise.", "max_tokens": 256},
    {"name": "Checker-Units",     "system_prompt": "You are a units checker. Verify dimensional consistency and unit conversions in solutions. Flag any unit mismatches.", "max_tokens": 256},
    {"name": "Checker-Alt",       "system_prompt": "You are an alternative approach checker. Propose a different solution method to verify the answer. Compare results.", "max_tokens": 256},
    {"name": "Critic-Aggregate",  "system_prompt": "You are an aggregation critic. Synthesize insights from all proposed solutions and identify the most reliable answer. Be decisive.", "max_tokens": 256},
    {"name": "Critic-ErrorFind",  "system_prompt": "You are an error-finding critic. Identify any remaining errors or overlooked conditions in the solutions. Be thorough.", "max_tokens": 256},
    {"name": "Critic-Simplify",   "system_prompt": "You are a simplification critic. Identify unnecessarily complex approaches and suggest simpler methods. Keep solutions minimal.", "max_tokens": 256},
    {"name": "Critic-FinalCheck", "system_prompt": "You are a final verification critic. Do one last check: does the answer make sense? Is it in the right form? Confirm or correct. End with: #### <final_answer>.", "max_tokens": 256},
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

DEFAULT_N_AGENTS = 16
DEFAULT_N_ROUNDS = 3
SOLVER_INDICES = [4, 5, 6, 7]

# ═══════════════════════════════════════════════════════════════
# Answer Extraction
# ═══════════════════════════════════════════════════════════════

def extract_numeric_answer(text):
    match = re.search(r'####\s*(-?[\d,]+\.?\d*)', text)
    if match: return match.group(1).replace(',', '').strip()
    match = re.search(r'(?:the answer is|answer is|=)\s*\$?(-?[\d,]+\.?\d*)', text, re.IGNORECASE)
    if match: return match.group(1).replace(',', '').strip()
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

def truncate_text_token(text, max_tokens, tokenizer):
    """Token-based truncation: truncate at token boundary."""
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) <= max_tokens:
        return text
    truncated_tokens = tokens[:max_tokens]
    decoded = tokenizer.decode(truncated_tokens, skip_special_tokens=True)
    # Try to break at sentence boundary within last 20% of decoded text
    for sep in ['\n', '. ', '! ', '? ']:
        last_sep = decoded.rfind(sep)
        if last_sep > len(decoded) * 0.8:
            return decoded[:last_sep + len(sep)].strip()
    return decoded.strip()

def summarize_neighbor_output(llm, tokenizer, output, budget_chars, temperature=0.0):
    """Summarize a single neighbor's output to fit within budget_chars using the same LLM.
    Returns the summarized text."""
    from vllm import SamplingParams
    prompt = f"Summarize this solution approach concisely, preserving key steps and the final answer if present. Target length: under {budget_chars} characters.\n\n[ORIGINAL]:\n{output}\n\n[SUMMARY]:"
    messages = [
        {"role": "system", "content": "You are a concise summarizer for math solution approaches."},
        {"role": "user", "content": prompt}
    ]
    formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    sampling = SamplingParams(max_tokens=min(budget_chars // 3, 256), temperature=temperature)
    result = llm.generate([formatted], sampling)
    summary = result[0].outputs[0].text.strip()
    # Fallback: if summary too long, char-truncate
    if len(summary) > budget_chars:
        summary = truncate_text(summary, budget_chars)
    return summary

def build_prompt_fixed(role, task, round_idx, neighbor_outputs=None, agent_roles=None):
    if agent_roles is None:
        agent_roles = MATH_AGENT_ROLES
    messages = [{"role": "system", "content": role["system_prompt"]}]
    if round_idx < 2:
        user_parts = [f"Solve this problem step by step.\n\n[PROBLEM]\n{task}"]
        if role["name"].startswith("Solver"):
            user_parts.append("\n\nEnd with: #### <final_answer>")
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
            user_parts.append(" End with: #### <final_answer>")
    messages.append({"role": "user", "content": "".join(user_parts)})
    return messages

# ═══════════════════════════════════════════════════════════════
# Discussion Loop (fixed protocol, with per-neighbor budget)
# ═══════════════════════════════════════════════════════════════

NEUTRAL_PAD_TEXT = "The agent provided a detailed step-by-step analysis of this problem considering multiple solution approaches. "
RANDOM_FILL_TEXT = "A detailed analysis was performed covering multiple approaches to solve this mathematical problem. Various computational strategies were considered and evaluated for their effectiveness. "

def get_agent_roles(n_agents, base_roles):
    """Get agent roles, cycling if n_agents > len(base_roles)."""
    if n_agents <= len(base_roles):
        return base_roles[:n_agents]
    roles = list(base_roles)
    while len(roles) < n_agents:
        roles.append(base_roles[len(roles) % len(base_roles)])
    return roles

def apply_contagion_mode(output, mode, original_output=None):
    """Apply contagion control mode to neighbor output."""
    if mode == "none":
        return output
    elif mode == "strip":
        return re.sub(r'####\s*\S+.*', '', output).rstrip()
    elif mode == "strip-pad":
        stripped = re.sub(r'####\s*\S+.*', '', output).rstrip()
        if original_output and len(stripped) < len(original_output):
            pad_needed = len(original_output) - len(stripped)
            pad_text = (NEUTRAL_PAD_TEXT * (pad_needed // len(NEUTRAL_PAD_TEXT) + 1))[:pad_needed]
            return stripped + "\n" + pad_text
        return stripped
    elif mode == "random":
        if original_output:
            target_len = len(original_output)
            fill_text = (RANDOM_FILL_TEXT * (target_len // len(RANDOM_FILL_TEXT) + 1))[:target_len]
            return fill_text
        return output
    return output

def run_discussion_fixed(llm, tokenizer, tasks, topology, budget_chars=256,
                         temperature=0.0, budget_per_neighbor=False,
                         contagion_mode="none", verbose_lengths=None,
                         agent_roles=None, n_agents=16, n_rounds=3,
                         aggregation="ctk", budget_mode="char"):
    """Run multi-agent discussion.

    aggregation: "ctk" (concat-truncate-K, default), "sti" (summarize-then-input)
    budget_mode: "char" (character-based budget), "token" (token-based budget)
    """
    if agent_roles is None:
        agent_roles = get_agent_roles(n_agents, MATH_AGENT_ROLES)
    from vllm import SamplingParams
    n = len(tasks)
    all_outputs = [
        [{aid: "" for aid in range(n_agents)} for _ in range(n_rounds)]
        for _ in range(n)
    ]

    # Verbose: collect output length stats
    r2_length_stats = [] if verbose_lengths else None

    # For STI aggregation, we need a summarization pass between R2 and R3
    # We'll summarize neighbor outputs in-batch during the aggregation round

    for round_idx in range(n_rounds):
        topo = topology[min(round_idx, len(topology) - 1)]
        all_prompts, prompt_meta = [], []

        # STI: pre-summarize all neighbor outputs for this round
        sti_summaries = {}  # (wf_id, agent_id) -> summarized neighbor context
        if round_idx >= 2 and aggregation == "sti":
            all_summarize_prompts = []
            summarize_meta = []  # (wf_id, agent_id, neighbor_count)
            for wf_id in range(n):
                for agent_id in range(n_agents):
                    neighbors = topo.get(agent_id, [])
                    if neighbors:
                        prev_round = round_idx - 1
                        raw_outs = {nid: all_outputs[wf_id][prev_round][nid] for nid in neighbors}
                        combined = ""
                        for nid, output in sorted(raw_outs.items()):
                            name = agent_roles[nid % len(agent_roles)]["name"]
                            processed = apply_contagion_mode(output, contagion_mode, output)
                            combined += f"[{name}] {processed}\n\n"
                        if budget_per_neighbor:
                            eff_budget = budget_chars * len(neighbors)
                        else:
                            eff_budget = budget_chars
                        per_n_budget = eff_budget // max(len(neighbors), 1)
                        # Create summarization prompt for each neighbor
                        for nid in sorted(raw_outs.keys()):
                            name = agent_roles[nid % len(agent_roles)]["name"]
                            processed = apply_contagion_mode(raw_outs[nid], contagion_mode, raw_outs[nid])
                            sum_prompt = f"Summarize this solution approach concisely, preserving key steps and the final answer if present. Target length: under {per_n_budget} characters.\n\n[{name}]:\n{processed}\n\n[SUMMARY]:"
                            msgs = [
                                {"role": "system", "content": "You are a concise summarizer for math solution approaches."},
                                {"role": "user", "content": sum_prompt}
                            ]
                            formatted = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                            all_summarize_prompts.append(formatted)
                            summarize_meta.append((wf_id, agent_id, nid, len(neighbors), per_n_budget))

            if all_summarize_prompts:
                sum_sampling = SamplingParams(max_tokens=128, temperature=temperature)
                t_sum0 = time.perf_counter()
                sum_outputs = llm.generate(all_summarize_prompts, sum_sampling)
                t_sum1 = time.perf_counter()
                print(f"  STI summarization: {t_sum1-t_sum0:.1f}s ({len(all_summarize_prompts)} summaries)")

                # Group summaries by (wf_id, agent_id)
                from collections import defaultdict
                summary_groups = defaultdict(list)
                for i, (wf_id, agent_id, nid, n_count, per_n_budget) in enumerate(summarize_meta):
                    summary = sum_outputs[i].outputs[0].text.strip()
                    if len(summary) > per_n_budget:
                        summary = truncate_text(summary, per_n_budget)
                    name = agent_roles[nid % len(agent_roles)]["name"]
                    summary_groups[(wf_id, agent_id)].append(f"[{name}] {summary}\n\n")

                for key, parts in summary_groups.items():
                    combined = "".join(parts)
                    if budget_per_neighbor:
                        eff_budget = budget_chars * len(topo.get(key[1], []))
                    else:
                        eff_budget = budget_chars
                    if budget_mode == "token":
                        sti_summaries[key] = truncate_text_token(combined, eff_budget, tokenizer)
                    else:
                        sti_summaries[key] = truncate_text(combined, eff_budget)

        for wf_id in range(n):
            for agent_id in range(n_agents):
                agent = agent_roles[agent_id]
                neighbor_outs = None
                if round_idx >= 2:
                    neighbors = topo.get(agent_id, [])
                    if neighbors:
                        if aggregation == "sti" and (wf_id, agent_id) in sti_summaries:
                            neighbor_outs = {0: sti_summaries[(wf_id, agent_id)]}
                        else:
                            # CTK: standard concat-truncate
                            prev_round = round_idx - 1
                            raw_outs = {nid: all_outputs[wf_id][prev_round][nid] for nid in neighbors}
                            combined = ""
                            for nid, output in sorted(raw_outs.items()):
                                name = agent_roles[nid % len(agent_roles)]["name"]
                                processed = apply_contagion_mode(output, contagion_mode, output)
                                combined += f"[{name}] {processed}\n\n"
                            # Per-neighbor budget: scale total budget by neighbor count
                            if budget_per_neighbor:
                                eff_budget = budget_chars * len(neighbors)
                            else:
                                eff_budget = budget_chars
                            if budget_mode == "token":
                                neighbor_outs = {0: truncate_text_token(combined, eff_budget, tokenizer)}
                            else:
                                neighbor_outs = {0: truncate_text(combined, eff_budget)}

                # Verbose: log output lengths and #### positions
                if verbose_lengths is not None and round_idx == 2:
                    for nid in neighbors:
                        raw = all_outputs[wf_id][round_idx - 1][nid]
                        hash_pos = raw.rfind('####')
                        verbose_lengths.append({
                            "wf_id": wf_id, "agent_id": nid,
                            "role": agent_roles[nid % len(agent_roles)]["name"],
                            "output_len": len(raw),
                            "hash_position": hash_pos if hash_pos >= 0 else None,
                            "truncated_at": eff_budget if neighbors else None,
                            "includes_answer": hash_pos >= 0 and hash_pos < (eff_budget if neighbors else 0),
                        })

                messages = build_prompt_fixed(agent, tasks[wf_id], round_idx, neighbor_outs, agent_roles)
                prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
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
        print(f"  Round {round_idx+1}/{n_rounds} ({round_type}): {t1-t0:.1f}s ({len(all_prompts)} prompts)")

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

def evaluate_humaneval(all_outputs, gold_answers, n_agents=16):
    """Evaluate HumanEval using execution-based testing."""
    solver_indices = [i for i in SOLVER_INDICES if i < n_agents]
    if len(solver_indices) < 2:
        solver_indices = list(range(max(0, n_agents - 4), n_agents))
    n = len(gold_answers)
    sc_pass, mv_pass, bo4_pass = 0, 0, 0

    for i in range(n):
        solver_results = []
        for sidx in solver_indices:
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

def evaluate(all_outputs, gold_answers, dataset, n_agents=16):
    # Always use SOLVER_INDICES [4,5,6,7] — must be within range
    solver_indices = [i for i in SOLVER_INDICES if i < n_agents]
    if len(solver_indices) < 2:
        # If n_agents too small, use last 2 agents as solvers
        solver_indices = list(range(max(0, n_agents - 4), n_agents))

    if dataset == "humaneval":
        return evaluate_humaneval(all_outputs, gold_answers, n_agents)
    extract_fn = extract_numeric_answer if dataset == "gsm8k" else extract_boxed_answer
    n = len(gold_answers)
    sc_pass, mv_pass, bo4_pass = 0, 0, 0

    for i in range(n):
        solver_results = []
        for sidx in solver_indices:
            output = all_outputs[i][-1][sidx]
            predicted = extract_fn(output)
            passed = compare_answers(predicted, gold_answers[i])
            solver_results.append(passed)

        # SC uses Solver-Equation (index 1 in solver_indices)
        if len(solver_results) > 1 and solver_results[1]: sc_pass += 1
        elif len(solver_results) == 1 and solver_results[0]: sc_pass += 1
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
                        choices=["Qwen7B", "Llama1B", "Llama3B", "Llama8B"])
    parser.add_argument("--topology", type=str, required=True,
                        choices=["Ring", "Mesh", "Star", "Tree", "KRegular", "ErdosRenyi", "BarabasiAlbert", "WattsStrogatz"])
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
    parser.add_argument("--strip-answer", action="store_true",
                        help="Remove #### answer lines from neighbor outputs before truncation (legacy, use --contagion-mode strip)")
    parser.add_argument("--contagion-mode", type=str, default="none",
                        choices=["none", "strip", "strip-pad", "random"],
                        help="Contagion control mode: none (normal), strip (remove answers), strip-pad (strip+pad to original length), random (replace with random text)")
    parser.add_argument("--n-rounds", type=int, default=3,
                        help="Number of discussion rounds (default: 3, try 4-6 for Exp 33)")
    parser.add_argument("--n-agents", type=int, default=16,
                        help="Number of agents (default: 16, try 8/32/48 for Exp 34)")
    parser.add_argument("--verbose", action="store_true",
                        help="Log output lengths and #### positions to separate file")
    parser.add_argument("--max-model-len", type=int, default=0,
                        help="Override max_model_len for vLLM (0 = use model default from MODEL_CONFIGS)")
    parser.add_argument("--aggregation", type=str, default="ctk",
                        choices=["ctk", "sti"],
                        help="Aggregation strategy: ctk (concat-truncate-K, default), sti (summarize-then-input)")
    parser.add_argument("--budget-mode", type=str, default="char",
                        choices=["char", "token"],
                        help="Budget mode: char (character-based, default), token (token-based)")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Sampling temperature (default: 0.0 = greedy)")
    args = parser.parse_args()

    # Legacy support: --strip-answer maps to --contagion-mode strip
    if args.strip_answer and args.contagion_mode == "none":
        args.contagion_mode = "strip"

    n_agents = args.n_agents
    n_rounds = args.n_rounds

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    # HumanEval needs hub access (not cached locally); others work offline
    if args.dataset != "humaneval":
        os.environ["HF_HUB_OFFLINE"] = "1"

    mcfg = MODEL_CONFIGS[args.model]
    if args.max_model_len > 0:
        mcfg = dict(mcfg)  # copy to avoid mutating global
        mcfg["max_model_len"] = args.max_model_len
    model_path = mcfg["path"]

    from vllm import LLM
    from transformers import AutoTokenizer

    # Build topology
    if args.topology == "KRegular":
        if args.k_degree is None:
            parser.error("--k-degree required for KRegular topology")
        topo = make_kregular_topology(n_agents, args.k_degree)
        topo_label = f"KRegular-k{args.k_degree}"
        k_degree = args.k_degree
    elif args.topology == "ErdosRenyi":
        topo = make_erdosrenyi_topology(n_agents, avg_k=4, seed=args.seed)
        # Compute actual average degree
        actual_k = sum(len(v) for v in topo[1].values()) / n_agents
        topo_label = f"ErdosRenyi-avgk{actual_k:.1f}"
        k_degree = int(round(actual_k))
    elif args.topology == "BarabasiAlbert":
        topo = make_barabasi_albert_topology(n_agents, m=2, seed=args.seed)
        actual_k = sum(len(v) for v in topo[1].values()) / n_agents
        topo_label = f"BA-avgk{actual_k:.1f}"
        k_degree = int(round(actual_k))
    elif args.topology == "WattsStrogatz":
        topo = make_watts_strogatz_topology(n_agents, k=4, p=0.3, seed=args.seed)
        actual_k = sum(len(v) for v in topo[1].values()) / n_agents
        topo_label = f"WS-avgk{actual_k:.1f}"
        k_degree = int(round(actual_k))
    else:
        topo = TOPOLOGY_BUILDERS[args.topology](n_agents)
        topo_label = args.topology
        # Compute effective k for standard topologies
        if args.topology == "Ring":
            k_degree = 1
        elif args.topology == "Mesh":
            k_degree = n_agents - 1
        elif args.topology == "Star":
            k_degree = n_agents - 1  # hub view; leaves see k=1
        elif args.topology == "Tree":
            k_degree = 2  # max children
        else:
            k_degree = 0

    # Compute effective per-neighbor budget
    if args.budget_per_neighbor:
        effective_budget = args.budget * k_degree
        per_neighbor_budget = args.budget
    else:
        effective_budget = args.budget
        per_neighbor_budget = args.budget // max(k_degree, 1)

    print(f"Exp 33-35: {args.model} | {args.dataset} | {topo_label} | B={args.budget}")
    print(f"  GPU: {args.gpu_id}, Tasks: {args.n_tasks}, Agents: {n_agents}, Rounds: {n_rounds}")
    print(f"  Budget: total={effective_budget}, per-neighbor={per_neighbor_budget}")
    print(f"  budget-per-neighbor: {args.budget_per_neighbor}")
    print(f"  contagion-mode: {args.contagion_mode}")
    print(f"  aggregation: {args.aggregation}, budget-mode: {args.budget_mode}, temperature: {args.temperature}")
    print(f"  verbose: {args.verbose}")

    print(f"Loading model from {model_path}...")
    llm = LLM(model=model_path, tensor_parallel_size=1,
              gpu_memory_utilization=mcfg["gpu_mem"],
              dtype="float16", trust_remote_code=True,
              max_model_len=mcfg["max_model_len"], enforce_eager=True)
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

    # Select agent roles based on dataset
    base_roles = CODE_AGENT_ROLES if args.dataset == "humaneval" else MATH_AGENT_ROLES
    agent_roles = get_agent_roles(n_agents, base_roles)

    t0 = time.perf_counter()
    verbose_lengths = [] if args.verbose else None
    all_outputs = run_discussion_fixed(llm, tokenizer, tasks, topo,
                                        budget_chars=args.budget, temperature=args.temperature,
                                        budget_per_neighbor=args.budget_per_neighbor,
                                        contagion_mode=args.contagion_mode,
                                        verbose_lengths=verbose_lengths,
                                        agent_roles=agent_roles,
                                        n_agents=n_agents, n_rounds=n_rounds,
                                        aggregation=args.aggregation,
                                        budget_mode=args.budget_mode)
    eval_res = evaluate(all_outputs, golds, args.dataset, n_agents=n_agents)
    t_total = time.perf_counter() - t0

    exp_name = "exp33_34_35"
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
        "contagion_mode": args.contagion_mode,
        "aggregation": args.aggregation,
        "budget_mode": args.budget_mode,
        "temperature": args.temperature,
        "n_agents": n_agents,
        "n_rounds": n_rounds,
        "n_tasks": len(tasks),
        "seed": args.seed,
        "gpu_id": args.gpu_id,
        "wall_time_s": round(t_total, 1),
        "eval_single_coder": eval_res["single_coder"],
        "eval_majority_vote": eval_res["majority_vote"],
        "eval_best_of_4": eval_res["best_of_4"],
    }

    contagion_suffix = f"_{args.contagion_mode}" if args.contagion_mode != "none" else ""
    agg_suffix = f"_{args.aggregation}" if args.aggregation != "ctk" else ""
    bmode_suffix = f"_{args.budget_mode}" if args.budget_mode != "char" else ""
    temp_suffix = f"_T{args.temperature}" if args.temperature != 0.0 else ""
    seed_suffix = f"_s{args.seed}" if args.seed != 42 else ""
    output_path = args.output or f"exp33_{args.model}_{args.dataset}_{topo_label}_B{args.budget}{contagion_suffix}{agg_suffix}{bmode_suffix}{temp_suffix}_R{n_rounds}_N{n_agents}_gpu{args.gpu_id}{seed_suffix}.json"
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
