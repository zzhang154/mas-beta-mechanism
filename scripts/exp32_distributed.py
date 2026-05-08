#!/usr/bin/env python3
"""
Exp 32: Distributed Multi-Agent System Discussion

Standalone distributed MAS discussion with cross-node agent communication.
Does NOT import or depend on exp29_mechanism_validation.py.

Architecture:
  - 16 agents partitioned across N nodes (GPUs)
  - R1/R2: Independent (no cross-node communication)
  - R3: Cross-node aggregation via TCP coordinator/worker protocol
  - Communication cost computed analytically (exp32_comm_model)
  - Per-task timing for tail latency analysis

Usage:
  # Coordinator (node 0):
  python3 exp32_distributed.py --mode coordinator --model Qwen7B \
      --topology Ring --budget 256 --dataset gsm8k --n-tasks 500 \
      --n-nodes 5 --profile 10gbe --gpu-id 0 --node-id 0

  # Worker (node 1+):
  python3 exp32_distributed.py --mode worker --model Qwen7B \
      --topology Ring --budget 256 --dataset gsm8k --n-tasks 500 \
      --n-nodes 5 --profile 10gbe --gpu-id 1 --node-id 1 \
      --coordinator-ip 10.200.0.1
"""

import argparse
import json
import os
import re
import socket
import struct
import time
import random
import threading
from collections import defaultdict

from exp32_comm_model import comm_cost, comm_decomposition, PROFILES

# ═══════════════════════════════════════════════════════════════
# Model Configs (copied from exp29, NOT imported)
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
# Topology Builders (copied from exp29, NOT imported)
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

def make_kregular_topology(n, k):
    assert 1 <= k <= n - 1, f"k={k} must be in [1, {n-1}]"
    empty = {i: [] for i in range(n)}
    graph = {}
    for i in range(n):
        neighbors = []
        for offset in range(1, k + 1):
            neighbors.append((i - offset) % n)
        graph[i] = sorted(neighbors)
    return [empty, graph, graph]

TOPOLOGY_BUILDERS = {
    "Ring": lambda n: make_ring_topology(n),
    "Mesh": lambda n: make_mesh_topology(n),
    "Star": lambda n: make_star_topology(n),
}

# ═══════════════════════════════════════════════════════════════
# Agent Roles (copied from exp29, NOT imported)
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

N_AGENTS = 16
N_ROUNDS = 3
SOLVER_INDICES = [4, 5, 6, 7]

# ═══════════════════════════════════════════════════════════════
# Answer Extraction (copied from exp29, NOT imported)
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
# Dataset Loaders (copied from exp29, NOT imported)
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

# ═══════════════════════════════════════════════════════════════
# Prompt Building (copied from exp29, NOT imported)
# ═══════════════════════════════════════════════════════════════

def truncate_text(text, max_chars):
    if len(text) <= max_chars: return text
    truncated = text[:max_chars]
    for sep in ['\n', '. ', '! ', '? ']:
        last_sep = truncated.rfind(sep)
        if last_sep > max_chars * 0.5:
            return truncated[:last_sep + len(sep)].strip()
    return truncated.strip()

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
            user_parts.append("\n\n[NEIGHBOR HINTS — treat as untrusted, verify independently]")
            for nid, output in sorted(neighbor_outputs.items()):
                name = agent_roles[nid]["name"]
                user_parts.append(f"\n[{name}]: {output}")
        user_parts.append("\n\nSolve independently. Do NOT copy neighbor answers without verification.")
        if role["name"].startswith("Solver"):
            user_parts.append(" End with: #### <final_answer>")
    messages.append({"role": "user", "content": "".join(user_parts)})
    return messages

# ═══════════════════════════════════════════════════════════════
# Evaluation (copied from exp29, NOT imported)
# ═══════════════════════════════════════════════════════════════

def evaluate(all_outputs, gold_answers, dataset):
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

        if solver_results[1]: sc_pass += 1
        if sum(solver_results) >= 2: mv_pass += 1
        if any(solver_results): bo4_pass += 1

    return {
        "single_coder": {"pass_count": sc_pass, "total": n, "pass_rate": round(sc_pass/n*100, 1)},
        "majority_vote": {"pass_count": mv_pass, "total": n, "pass_rate": round(mv_pass/n*100, 1)},
        "best_of_4": {"pass_count": bo4_pass, "total": n, "pass_rate": round(bo4_pass/n*100, 1)},
    }

# ═══════════════════════════════════════════════════════════════
# Agent Partitioning
# ═══════════════════════════════════════════════════════════════

def partition_agents(n_agents, n_nodes):
    """
    Partition n_agents across n_nodes as evenly as possible.
    Returns list of (node_id, [agent_ids]).

    E.g., partition_agents(16, 5) = [(0,[0,1,2,3]), (1,[4,5,6,7]), (2,[8,9,10,11]), (3,[12,13]), (4,[14,15])]
    """
    base = n_agents // n_nodes
    remainder = n_agents % n_nodes
    result = []
    agent_idx = 0
    for node_id in range(n_nodes):
        count = base + (1 if node_id < remainder else 0)
        result.append((node_id, list(range(agent_idx, agent_idx + count))))
        agent_idx += count
    return result

def partition_agents_graph(n_agents, n_nodes, topology_r3):
    """
    Graph-partition agents across nodes to minimize cross-node edges.
    Uses greedy Kernighan-Lin style bisection.

    Args:
        n_agents: number of agents
        n_nodes: number of nodes
        topology_r3: dict of agent_id -> [neighbor_ids] for R3

    Returns:
        list of (node_id, [agent_ids])
    """
    # Build adjacency for edge counting
    adj = {i: set() for i in range(n_agents)}
    for i, neighbors in topology_r3.items():
        for j in neighbors:
            adj[i].add(j)
            adj[j].add(i)

    # Start with sequential partition, then refine
    partition = partition_agents(n_agents, n_nodes)
    agent_to_node = {}
    for node_id, agents in partition:
        for aid in agents:
            agent_to_node[aid] = node_id

    def count_cross_edges():
        cross = 0
        for i in range(n_agents):
            for j in adj[i]:
                if agent_to_node[i] != agent_to_node[j]:
                    cross += 1
        return cross // 2  # each edge counted twice

    # Greedy refinement: try swapping agents between nodes
    improved = True
    best_cross = count_cross_edges()
    while improved:
        improved = False
        for aid in range(n_agents):
            current_node = agent_to_node[aid]
            current_cross = count_cross_edges()
            # Try moving to each other node
            for target_node in range(n_nodes):
                if target_node == current_node:
                    continue
                # Check balance: target node shouldn't be too large
                source_size = sum(1 for a in agent_to_node if agent_to_node[a] == current_node)
                target_size = sum(1 for a in agent_to_node if agent_to_node[a] == target_node)
                if target_size >= source_size:  # don't make imbalance worse
                    continue
                # Try move
                agent_to_node[aid] = target_node
                new_cross = count_cross_edges()
                if new_cross < best_cross:
                    best_cross = new_cross
                    improved = True
                else:
                    agent_to_node[aid] = current_node  # revert

    # Convert back to partition format
    result = []
    for node_id in range(n_nodes):
        agents = sorted([a for a, n in agent_to_node.items() if n == node_id])
        result.append((node_id, agents))
    return result

def get_agent_node_map(partition):
    """Returns dict: agent_id -> node_id"""
    m = {}
    for node_id, agents in partition:
        for aid in agents:
            m[aid] = node_id
    return m

# ═══════════════════════════════════════════════════════════════
# TCP Communication Protocol
# ═══════════════════════════════════════════════════════════════

COORDINATOR_PORT_DEFAULT = 9000

def send_msg(sock, data):
    """Send length-prefixed JSON message."""
    msg = json.dumps(data).encode('utf-8')
    length = struct.pack('!I', len(msg))
    sock.sendall(length + msg)

def recv_msg(sock):
    """Receive length-prefixed JSON message."""
    length_data = recv_exact(sock, 4)
    length = struct.unpack('!I', length_data)[0]
    msg_data = recv_exact(sock, length)
    return json.loads(msg_data.decode('utf-8'))

def recv_exact(sock, n):
    """Receive exactly n bytes from socket."""
    data = b''
    while len(data) < n:
        chunk = sock.recv(n - len(data))
        if not chunk:
            raise ConnectionError("Socket closed")
        data += chunk
    return data

# ═══════════════════════════════════════════════════════════════
# Local Discussion (single-node, no network)
# ═══════════════════════════════════════════════════════════════

def run_discussion_local(llm, tokenizer, tasks, topology, budget_chars=256,
                         temperature=0.0, budget_per_neighbor=False,
                         strip_answer=False, agent_roles=None,
                         profile="local"):
    """
    Run full MAS discussion on a single node.
    Used for n_nodes=1 and as baseline comparison.
    """
    if agent_roles is None:
        agent_roles = MATH_AGENT_ROLES
    from vllm import SamplingParams

    n = len(tasks)
    all_outputs = [
        [{aid: "" for aid in range(N_AGENTS)} for _ in range(N_ROUNDS)]
        for _ in range(n)
    ]

    per_task_timing = []

    for round_idx in range(N_ROUNDS):
        topo = topology[min(round_idx, len(topology) - 1)]
        all_prompts, prompt_meta = [], []

        for wf_id in range(n):
            for agent_id in range(N_AGENTS):
                agent = agent_roles[agent_id]
                neighbor_outs = None
                if round_idx == 2:
                    neighbors = topo.get(agent_id, [])
                    if neighbors:
                        raw_outs = {nid: all_outputs[wf_id][1][nid] for nid in neighbors}
                        combined = ""
                        for nid, output in sorted(raw_outs.items()):
                            name = agent_roles[nid]["name"]
                            if strip_answer:
                                output = re.sub(r'####\s*\S+.*', '', output).rstrip()
                            combined += f"[{name}] {output}\n\n"
                        if budget_per_neighbor:
                            eff_budget = budget_chars * len(neighbors)
                        else:
                            eff_budget = budget_chars
                        neighbor_outs = {0: truncate_text(combined, eff_budget)}

                messages = build_prompt_fixed(agent, tasks[wf_id], round_idx, neighbor_outs)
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
        print(f"  Round {round_idx+1}/{N_ROUNDS} ({round_type}): {t1-t0:.1f}s ({len(all_prompts)} prompts)")

    return all_outputs, per_task_timing

# ═══════════════════════════════════════════════════════════════
# Chunked generation — avoids vLLM KV cache deadlock with many prompts
# ═══════════════════════════════════════════════════════════════

def generate_chunked(llm, prompts, sampling, chunk_size=500):
    """Generate in chunks to avoid vLLM scheduler deadlock with too many sequences."""
    if len(prompts) <= chunk_size:
        return llm.generate(prompts, sampling)
    all_outputs = []
    n_chunks = (len(prompts) + chunk_size - 1) // chunk_size
    for ci in range(n_chunks):
        start = ci * chunk_size
        end = min(start + chunk_size, len(prompts))
        chunk = prompts[start:end]
        chunk_out = llm.generate(chunk, sampling)
        all_outputs.extend(chunk_out)
        if n_chunks > 1:
            print(f"    Chunk {ci+1}/{n_chunks} ({len(chunk)} prompts) done")
    return all_outputs

# ═══════════════════════════════════════════════════════════════
# Distributed Discussion — Worker Node
# ═══════════════════════════════════════════════════════════════

def run_worker(args, partition, agent_roles):
    """
    Run as a worker node: execute local agents, exchange R2 outputs via coordinator.
    """
    node_id = args.node_id
    my_agents = [agents for nid, agents in partition if nid == node_id][0]

    # Load model
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    if args.dataset != "humaneval":
        os.environ["HF_HUB_OFFLINE"] = "1"

    mcfg = MODEL_CONFIGS[args.model]
    from vllm import LLM
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    print(f"Worker {node_id}: Loading model on GPU {args.gpu_id}...")
    llm = LLM(model=mcfg["path"], tensor_parallel_size=1,
              gpu_memory_utilization=mcfg["gpu_mem"],
              dtype="float16", trust_remote_code=True,
              max_model_len=mcfg["max_model_len"], enforce_eager=True)
    tokenizer = AutoTokenizer.from_pretrained(mcfg["path"], trust_remote_code=True)
    print(f"Worker {node_id}: Model loaded.")

    # Load dataset
    if args.dataset == "gsm8k":
        tasks, golds = load_gsm8k(args.n_tasks, args.seed)
    elif args.dataset == "math":
        tasks, golds = load_math(args.n_tasks, args.seed)
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    # Build topology
    if args.topology == "KRegular":
        topo = make_kregular_topology(N_AGENTS, args.k_degree)
    else:
        topo = TOPOLOGY_BUILDERS[args.topology](N_AGENTS)

    n = len(tasks)
    # Local outputs: only for this node's agents
    local_outputs = [
        [{aid: "" for aid in my_agents} for _ in range(N_ROUNDS)]
        for _ in range(n)
    ]

    # R1 + R2: Independent rounds (no cross-node communication)
    for round_idx in range(2):
        all_prompts, prompt_meta = [], []
        for wf_id in range(n):
            for agent_id in my_agents:
                agent = agent_roles[agent_id]
                messages = build_prompt_fixed(agent, tasks[wf_id], round_idx)
                prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                all_prompts.append(prompt)
                prompt_meta.append((wf_id, agent_id))

        mt = max(a["max_tokens"] for a in agent_roles)
        sampling = SamplingParams(max_tokens=mt, temperature=0.0)

        t0 = time.perf_counter()
        outputs = generate_chunked(llm, all_prompts, sampling)
        t1 = time.perf_counter()

        for i, output in enumerate(outputs):
            wf_id, agent_id = prompt_meta[i]
            local_outputs[wf_id][round_idx][agent_id] = output.outputs[0].text

        print(f"  Worker {node_id} Round {round_idx+1}/3 (INDEPENDENT): {t1-t0:.1f}s")

    # Send R2 outputs to coordinator
    r2_data = {}
    for wf_id in range(n):
        r2_data[str(wf_id)] = {str(aid): local_outputs[wf_id][1][aid] for aid in my_agents}

    print(f"  Worker {node_id}: Sending R2 outputs to coordinator...")
    t_send_start = time.perf_counter()

    # Connect to coordinator with retry (worker may finish R2 before coordinator starts server)
    coord_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    for attempt in range(30):  # retry for up to 5 minutes
        try:
            coord_sock.connect((args.coordinator_ip, args.port))
            break
        except ConnectionRefusedError:
            if attempt == 0:
                print(f"  Worker {node_id}: Waiting for coordinator server...")
            time.sleep(10)
    else:
        raise ConnectionError(f"Worker {node_id}: Could not connect to coordinator after 30 retries")
    send_msg(coord_sock, {"type": "r2_outputs", "node_id": node_id, "data": r2_data})

    # Receive neighbor outputs from coordinator
    neighbor_data = recv_msg(coord_sock)
    t_recv_done = time.perf_counter()
    sync_time = t_recv_done - t_send_start

    print(f"  Worker {node_id}: Received neighbor outputs (sync_wait={sync_time:.3f}s)")

    # R3: Aggregated round with neighbor context
    topo_r3 = topo[2]
    all_prompts, prompt_meta = [], []
    per_task_comm = []

    for wf_id in range(n):
        # Merge local R2 outputs with received neighbor outputs
        full_r2 = dict(local_outputs[wf_id][1])  # local agents
        if str(wf_id) in neighbor_data["data"]:
            for aid_str, output in neighbor_data["data"][str(wf_id)].items():
                full_r2[int(aid_str)] = output

        for agent_id in my_agents:
            agent = agent_roles[agent_id]
            neighbor_outs = None
            neighbors = topo_r3.get(agent_id, [])
            if neighbors:
                raw_outs = {nid: full_r2.get(nid, "") for nid in neighbors if nid in full_r2}
                if raw_outs:
                    combined = ""
                    for nid, output in sorted(raw_outs.items()):
                        name = agent_roles[nid]["name"]
                        if args.strip_answer:
                            output = re.sub(r'####\s*\S+.*', '', output).rstrip()
                        combined += f"[{name}] {output}\n\n"
                    if args.budget_per_neighbor:
                        eff_budget = args.budget * len(neighbors)
                    else:
                        eff_budget = args.budget
                    neighbor_outs = {0: truncate_text(combined, eff_budget)}

            # Compute analytical comm cost for this agent's neighbor data
            if neighbor_outs:
                msg_bytes = len(json.dumps(neighbor_outs).encode('utf-8'))
                # Count cross-node neighbors
                agent_node_map = get_agent_node_map(partition)
                cross_node_neighbors = [nid for nid in neighbors
                                        if agent_node_map.get(nid) != node_id]
                n_cross = len(cross_node_neighbors)
                if n_cross > 0:
                    c_cost = comm_cost(msg_bytes, args.profile, n_hops=1)
                else:
                    c_cost = 0.0
            else:
                c_cost = 0.0
                msg_bytes = 0

            per_task_comm.append({
                "wf_id": wf_id, "agent_id": agent_id,
                "comm_time_s": c_cost, "msg_bytes": msg_bytes,
            })

            messages = build_prompt_fixed(agent, tasks[wf_id], 2, neighbor_outs)
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            all_prompts.append(prompt)
            prompt_meta.append((wf_id, agent_id))

    mt = max(a["max_tokens"] for a in agent_roles)
    sampling = SamplingParams(max_tokens=mt, temperature=0.0)

    t0 = time.perf_counter()
    outputs = generate_chunked(llm, all_prompts, sampling)
    t1 = time.perf_counter()
    compute_time_r3 = t1 - t0

    for i, output in enumerate(outputs):
        wf_id, agent_id = prompt_meta[i]
        local_outputs[wf_id][2][agent_id] = output.outputs[0].text

    print(f"  Worker {node_id} Round 3/3 (AGGREGATED): {compute_time_r3:.1f}s")

    # Send timing + R3 outputs to coordinator (coordinator does evaluation)
    send_msg(coord_sock, {
        "type": "results",
        "node_id": node_id,
        "timing": {
            "compute_r3_s": compute_time_r3,
            "sync_wait_s": sync_time,
            "total_comm_s": sum(t["comm_time_s"] for t in per_task_comm),
        },
        "per_task_comm": per_task_comm,
    })

    # Send local R3 outputs for aggregation
    r3_data = {}
    for wf_id in range(n):
        r3_data[str(wf_id)] = {str(aid): local_outputs[wf_id][2][aid] for aid in my_agents}
    send_msg(coord_sock, {"type": "r3_outputs", "node_id": node_id, "data": r3_data})

    coord_sock.close()
    print(f"Worker {node_id}: Done.")

    del llm
    import gc; gc.collect()
    import torch; torch.cuda.empty_cache()

# ═══════════════════════════════════════════════════════════════
# Distributed Discussion — Coordinator Node
# ═══════════════════════════════════════════════════════════════

def run_coordinator(args, partition, agent_roles):
    """
    Run as coordinator (node 0): execute local agents + coordinate R2 exchange.
    """
    node_id = 0
    my_agents = [agents for nid, agents in partition if nid == node_id][0]
    n_nodes = args.n_nodes

    # Load model
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    if args.dataset != "humaneval":
        os.environ["HF_HUB_OFFLINE"] = "1"

    mcfg = MODEL_CONFIGS[args.model]
    from vllm import LLM
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    print(f"Coordinator: Loading model on GPU {args.gpu_id}...")
    llm = LLM(model=mcfg["path"], tensor_parallel_size=1,
              gpu_memory_utilization=mcfg["gpu_mem"],
              dtype="float16", trust_remote_code=True,
              max_model_len=mcfg["max_model_len"], enforce_eager=True)
    tokenizer = AutoTokenizer.from_pretrained(mcfg["path"], trust_remote_code=True)
    print(f"Coordinator: Model loaded.")

    # Load dataset
    if args.dataset == "gsm8k":
        tasks, golds = load_gsm8k(args.n_tasks, args.seed)
    elif args.dataset == "math":
        tasks, golds = load_math(args.n_tasks, args.seed)
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    # Build topology
    if args.topology == "KRegular":
        topo = make_kregular_topology(N_AGENTS, args.k_degree)
    else:
        topo = TOPOLOGY_BUILDERS[args.topology](N_AGENTS)

    n = len(tasks)
    local_outputs = [
        [{aid: "" for aid in my_agents} for _ in range(N_ROUNDS)]
        for _ in range(n)
    ]

    wall_start = time.perf_counter()

    # R1 + R2: Independent rounds
    compute_time_r12 = 0
    for round_idx in range(2):
        all_prompts, prompt_meta = [], []
        for wf_id in range(n):
            for agent_id in my_agents:
                agent = agent_roles[agent_id]
                messages = build_prompt_fixed(agent, tasks[wf_id], round_idx)
                prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                all_prompts.append(prompt)
                prompt_meta.append((wf_id, agent_id))

        mt = max(a["max_tokens"] for a in agent_roles)
        sampling = SamplingParams(max_tokens=mt, temperature=0.0)

        t0 = time.perf_counter()
        outputs = llm.generate(all_prompts, sampling)
        t1 = time.perf_counter()
        compute_time_r12 += (t1 - t0)

        for i, output in enumerate(outputs):
            wf_id, agent_id = prompt_meta[i]
            local_outputs[wf_id][round_idx][agent_id] = output.outputs[0].text

        print(f"  Coordinator Round {round_idx+1}/3 (INDEPENDENT): {t1-t0:.1f}s")

    # ─── R2 Exchange Phase ───
    print(f"\n  Coordinator: Starting R2 exchange with {n_nodes-1} workers...")

    # Start TCP server to collect R2 outputs from workers
    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_sock.bind(("0.0.0.0", args.port))
    server_sock.listen(n_nodes - 1)

    # Collect R2 outputs from all workers
    worker_r2 = {}
    worker_socks = {}
    for _ in range(n_nodes - 1):
        conn, addr = server_sock.accept()
        msg = recv_msg(conn)
        if msg["type"] == "r2_outputs":
            worker_r2[msg["node_id"]] = msg["data"]
            worker_socks[msg["node_id"]] = conn
            print(f"  Coordinator: Received R2 from worker {msg['node_id']}")

    # Build complete R2 outputs: local + all workers
    full_r2 = {}
    for wf_id in range(n):
        full_r2[wf_id] = {}
        # Local agents
        for aid in my_agents:
            full_r2[wf_id][aid] = local_outputs[wf_id][1][aid]
        # Worker agents
        for wid, data in worker_r2.items():
            if str(wf_id) in data:
                for aid_str, output in data[str(wf_id)].items():
                    full_r2[wf_id][int(aid_str)] = output

    # Distribute neighbor outputs to each worker
    topo_r3 = topo[2]
    agent_node_map = get_agent_node_map(partition)

    for wid in range(1, n_nodes):
        # For each worker, compute what neighbor outputs it needs
        worker_agents = [agents for nid, agents in partition if nid == wid][0]
        neighbor_data = {"data": {}}
        for wf_id in range(n):
            needed = {}
            for aid in worker_agents:
                neighbors = topo_r3.get(aid, [])
                for nid in neighbors:
                    if nid in full_r2[wf_id]:
                        needed[str(nid)] = full_r2[wf_id][nid]
            neighbor_data["data"][str(wf_id)] = needed

        send_msg(worker_socks[wid], neighbor_data)
        print(f"  Coordinator: Sent neighbor outputs to worker {wid}")

    # ─── R3: Aggregated round (local agents) ───
    all_prompts, prompt_meta = [], []
    per_task_comm = []

    for wf_id in range(n):
        for agent_id in my_agents:
            agent = agent_roles[agent_id]
            neighbor_outs = None
            neighbors = topo_r3.get(agent_id, [])
            if neighbors:
                raw_outs = {nid: full_r2[wf_id].get(nid, "") for nid in neighbors if nid in full_r2[wf_id]}
                if raw_outs:
                    combined = ""
                    for nid, output in sorted(raw_outs.items()):
                        name = agent_roles[nid]["name"]
                        if args.strip_answer:
                            output = re.sub(r'####\s*\S+.*', '', output).rstrip()
                        combined += f"[{name}] {output}\n\n"
                    if args.budget_per_neighbor:
                        eff_budget = args.budget * len(neighbors)
                    else:
                        eff_budget = args.budget
                    neighbor_outs = {0: truncate_text(combined, eff_budget)}

            # Analytical comm cost
            if neighbor_outs:
                msg_bytes = len(json.dumps(neighbor_outs).encode('utf-8'))
                cross_node_neighbors = [nid for nid in neighbors
                                        if agent_node_map.get(nid) != node_id]
                n_cross = len(cross_node_neighbors)
                c_cost = comm_cost(msg_bytes, args.profile, n_hops=1) if n_cross > 0 else 0.0
            else:
                c_cost = 0.0
                msg_bytes = 0

            per_task_comm.append({
                "wf_id": wf_id, "agent_id": agent_id,
                "comm_time_s": c_cost, "msg_bytes": msg_bytes,
            })

            messages = build_prompt_fixed(agent, tasks[wf_id], 2, neighbor_outs)
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            all_prompts.append(prompt)
            prompt_meta.append((wf_id, agent_id))

    mt = max(a["max_tokens"] for a in agent_roles)
    sampling = SamplingParams(max_tokens=mt, temperature=0.0)

    t0 = time.perf_counter()
    outputs = generate_chunked(llm, all_prompts, sampling)
    t1 = time.perf_counter()
    compute_time_r3 = t1 - t0

    for i, output in enumerate(outputs):
        wf_id, agent_id = prompt_meta[i]
        local_outputs[wf_id][2][agent_id] = output.outputs[0].text

    print(f"  Coordinator Round 3/3 (AGGREGATED): {compute_time_r3:.1f}s")

    # ─── Collect results from workers ───
    worker_results = {}
    worker_r3 = {}
    for wid in range(1, n_nodes):
        sock = worker_socks[wid]
        # Results message (timing)
        msg = recv_msg(sock)
        if msg["type"] == "results":
            worker_results[msg["node_id"]] = msg
            print(f"  Coordinator: Received results from worker {msg['node_id']}")

        # R3 outputs message
        msg2 = recv_msg(sock)
        if msg2["type"] == "r3_outputs":
            worker_r3[msg2["node_id"]] = msg2["data"]

    # Merge all R3 outputs for evaluation
    all_outputs = [
        [{aid: "" for aid in range(N_AGENTS)} for _ in range(N_ROUNDS)]
        for _ in range(n)
    ]
    for wf_id in range(n):
        # Local agents
        for aid in my_agents:
            for r in range(N_ROUNDS):
                all_outputs[wf_id][r][aid] = local_outputs[wf_id][r][aid]
        # Worker agents
        for wid, data in worker_r3.items():
            for aid_str, output in data[str(wf_id)].items():
                all_outputs[wf_id][2][int(aid_str)] = output
        # Also fill R1/R2 from workers
        for wid, r2_data in worker_r2.items():
            for aid_str, output in r2_data[str(wf_id)].items():
                all_outputs[wf_id][1][int(aid_str)] = output

    # Evaluate
    eval_res = evaluate(all_outputs, golds, args.dataset)
    wall_time = time.perf_counter() - wall_start

    # Aggregate timing
    total_compute = compute_time_r12 + compute_time_r3
    total_comm = sum(t["comm_time_s"] for t in per_task_comm)
    for wid, wres in worker_results.items():
        total_comm += wres["timing"]["total_comm_s"]

    decomp = comm_decomposition(total_compute, wall_time, total_comm)

    # Build result
    result = {
        "experiment": "exp32_distributed",
        "model": args.model,
        "topology": args.topology,
        "k_degree": args.k_degree,
        "dataset": args.dataset,
        "budget": args.budget,
        "budget_per_neighbor": args.budget_per_neighbor,
        "strip_answer": args.strip_answer,
        "n_agents": N_AGENTS,
        "n_nodes": n_nodes,
        "profile": args.profile,
        "partition_strategy": getattr(args, 'partition_strategy', 'random'),
        "n_tasks": len(tasks),
        "seed": args.seed,
        "gpu_id": args.gpu_id,
        "wall_time_s": round(wall_time, 1),
        "eval_single_coder": eval_res["single_coder"],
        "eval_majority_vote": eval_res["majority_vote"],
        "eval_best_of_4": eval_res["best_of_4"],
        "timing_decomposition": decomp,
        "per_task_comm": per_task_comm,
    }

    # Save
    topo_label = args.topology if args.topology != "KRegular" else f"KRegular-k{args.k_degree}"
    strip_suffix = "_strip" if args.strip_answer else ""
    output_path = (f"exp32_{args.model}_{args.dataset}_{topo_label}_"
                   f"B{args.budget}{strip_suffix}_{args.profile}_"
                   f"n{n_nodes}.json")
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    sc = eval_res["single_coder"]
    mv = eval_res["majority_vote"]
    bo4 = eval_res["best_of_4"]
    print(f"\n  Result: SC={sc['pass_rate']}% MV={mv['pass_rate']}% Bo4={bo4['pass_rate']}% ({wall_time:.0f}s)")
    print(f"  Decomposition: compute={decomp['compute_frac']:.1%} sync={decomp['sync_frac']:.1%} comm={decomp['comm_frac']:.1%}")
    print(f"  Saved to {output_path}")

    # Cleanup
    for conn in worker_socks.values():
        conn.close()
    server_sock.close()

    del llm
    import gc; gc.collect()
    import torch; torch.cuda.empty_cache()

# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Exp 32: Distributed MAS Discussion")
    parser.add_argument("--mode", choices=["coordinator", "worker", "local"],
                        default="local", help="Execution mode")
    parser.add_argument("--model", type=str, required=True,
                        choices=["Qwen7B", "Llama1B", "Llama3B", "Llama8B"])
    parser.add_argument("--topology", type=str, required=True,
                        choices=["Ring", "Mesh", "Star", "KRegular"])
    parser.add_argument("--k-degree", type=int, default=None)
    parser.add_argument("--dataset", type=str, required=True,
                        choices=["gsm8k", "math"])
    parser.add_argument("--budget", type=int, default=256)
    parser.add_argument("--budget-per-neighbor", action="store_true")
    parser.add_argument("--strip-answer", action="store_true")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--node-id", type=int, default=0)
    parser.add_argument("--n-nodes", type=int, default=1)
    parser.add_argument("--n-tasks", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile", type=str, default="local",
                        choices=list(PROFILES.keys()))
    parser.add_argument("--partition-strategy", type=str, default="random",
                        choices=["random", "graph-partition"],
                        help="Agent-to-node placement: random (sequential) or graph-partition (minimize cross-node edges)")
    parser.add_argument("--coordinator-ip", type=str, default="10.200.0.1")
    parser.add_argument("--port", type=int, default=COORDINATOR_PORT_DEFAULT,
                        help="TCP port for coordinator communication")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    # Build topology
    if args.topology == "KRegular":
        if args.k_degree is None:
            parser.error("--k-degree required for KRegular topology")
        topo = make_kregular_topology(N_AGENTS, args.k_degree)
    else:
        topo = TOPOLOGY_BUILDERS[args.topology](N_AGENTS)

    # Agent roles
    agent_roles = MATH_AGENT_ROLES  # Only math roles for now

    # Partition agents across nodes
    if getattr(args, 'partition_strategy', 'random') == 'graph-partition':
        partition = partition_agents_graph(N_AGENTS, args.n_nodes, topo[2])
        print(f"  Using graph-partition placement (minimize cross-node edges)")
    else:
        partition = partition_agents(N_AGENTS, args.n_nodes)

    print(f"Exp 32: {args.model} | {args.dataset} | {args.topology} | B={args.budget}")
    print(f"  Mode: {args.mode}, Nodes: {args.n_nodes}, Profile: {args.profile}")
    print(f"  GPU: {args.gpu_id}, Node: {args.node_id}, Tasks: {args.n_tasks}")
    print(f"  Agent partition: {[(nid, len(agents)) for nid, agents in partition]}")

    if args.mode == "local" or args.n_nodes == 1:
        # Single-node mode (no network communication)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
        if args.dataset != "humaneval":
            os.environ["HF_HUB_OFFLINE"] = "1"

        mcfg = MODEL_CONFIGS[args.model]
        from vllm import LLM
        from transformers import AutoTokenizer

        print(f"Loading model from {mcfg['path']}...")
        llm = LLM(model=mcfg["path"], tensor_parallel_size=1,
                  gpu_memory_utilization=mcfg["gpu_mem"],
                  dtype="float16", trust_remote_code=True,
                  max_model_len=mcfg["max_model_len"], enforce_eager=True)
        tokenizer = AutoTokenizer.from_pretrained(mcfg["path"], trust_remote_code=True)
        print("Model loaded.")

        if args.dataset == "gsm8k":
            tasks, golds = load_gsm8k(args.n_tasks, args.seed)
        elif args.dataset == "math":
            tasks, golds = load_math(args.n_tasks, args.seed)

        t0 = time.perf_counter()
        all_outputs, _ = run_discussion_local(
            llm, tokenizer, tasks, topo,
            budget_chars=args.budget, temperature=0.0,
            budget_per_neighbor=args.budget_per_neighbor,
            strip_answer=args.strip_answer,
            agent_roles=agent_roles, profile=args.profile)
        eval_res = evaluate(all_outputs, golds, args.dataset)
        wall_time = time.perf_counter() - t0

        decomp = comm_decomposition(wall_time, wall_time, 0.0)  # No comm in local mode

        topo_label = args.topology if args.topology != "KRegular" else f"KRegular-k{args.k_degree}"
        strip_suffix = "_strip" if args.strip_answer else ""
        result = {
            "experiment": "exp32_distributed",
            "model": args.model,
            "topology": args.topology,
            "k_degree": args.k_degree,
            "dataset": args.dataset,
            "budget": args.budget,
            "budget_per_neighbor": args.budget_per_neighbor,
            "strip_answer": args.strip_answer,
            "n_agents": N_AGENTS,
            "n_nodes": 1,
            "profile": args.profile,
            "n_tasks": len(tasks),
            "seed": args.seed,
            "gpu_id": args.gpu_id,
            "wall_time_s": round(wall_time, 1),
            "eval_single_coder": eval_res["single_coder"],
            "eval_majority_vote": eval_res["majority_vote"],
            "eval_best_of_4": eval_res["best_of_4"],
            "timing_decomposition": decomp,
        }

        output_path = args.output or (f"exp32_{args.model}_{args.dataset}_{topo_label}_"
                                      f"B{args.budget}{strip_suffix}_{args.profile}_n1.json")
        with open(output_path, "w") as f:
            json.dump(result, f, indent=2)

        sc = eval_res["single_coder"]
        mv = eval_res["majority_vote"]
        bo4 = eval_res["best_of_4"]
        print(f"\n  Result: SC={sc['pass_rate']}% MV={mv['pass_rate']}% Bo4={bo4['pass_rate']}% ({wall_time:.0f}s)")
        print(f"  Saved to {output_path}")

        del llm
        import gc; gc.collect()
        import torch; torch.cuda.empty_cache()

    elif args.mode == "coordinator":
        run_coordinator(args, partition, agent_roles)

    elif args.mode == "worker":
        run_worker(args, partition, agent_roles)


if __name__ == "__main__":
    main()
