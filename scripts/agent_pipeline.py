#!/usr/bin/env python3
"""
Agent pipeline definitions for TopoSched POC.

5-agent fixed pipeline: Planner → Researcher → Coder → Reviewer → Integrator
3-agent collapsed: (Planner+Researcher) → (Coder+Reviewer) → Integrator

DAG structure (for priority computation):
    Planner(0) → Researcher(1) → Coder(2) → Reviewer(3) → Integrator(4)
"""

# --- DAG Structure ---
DAG_EDGES = {
    0: [1],   # Planner → Researcher
    1: [2],   # Researcher → Coder
    2: [3],   # Coder → Reviewer
    3: [4],   # Reviewer → Integrator
    4: [],    # Integrator (sink)
}

# DAG node properties (for static priority computation)
DAG_NODE_PROPS = {
    0: {"depth": 0, "out_degree": 1},  # Planner: source node
    1: {"depth": 1, "out_degree": 1},  # Researcher
    2: {"depth": 2, "out_degree": 1},  # Coder
    3: {"depth": 3, "out_degree": 1},  # Reviewer
    4: {"depth": 4, "out_degree": 0},  # Integrator: sink node
}

# --- 5-Agent Fixed Pipeline ---
PIPELINE_AGENTS = [
    {
        "name": "Planner",
        "system_prompt": "You are a planning agent. Break down the given task into 3 concrete sub-tasks. Be concise, output one sub-task per line.",
        "max_tokens": 256,
    },
    {
        "name": "Researcher",
        "system_prompt": "You are a research agent. Given a plan, provide key facts and data for each sub-task. Output one fact per line.",
        "max_tokens": 512,
    },
    {
        "name": "Coder",
        "system_prompt": "You are a coding agent. Given research facts, write pseudocode or code snippets to accomplish each sub-task. Be concise.",
        "max_tokens": 512,
    },
    {
        "name": "Reviewer",
        "system_prompt": "You are a review agent. Check the code for correctness and efficiency. List issues found and improvements. Be concise.",
        "max_tokens": 256,
    },
    {
        "name": "Integrator",
        "system_prompt": "You are an integration agent. Combine the plan, research, code, and review into a final summary. Output 3-5 bullet points.",
        "max_tokens": 256,
    },
]

# --- 3-Agent Collapsed Pipeline ---
COLLAPSED_AGENTS = [
    {
        "name": "Planner+Researcher",
        "system_prompt": (
            "You are a combined planning and research agent. "
            "First break down the task into 3 sub-tasks, then provide key facts for each. "
            "Format: [PLAN] sub-tasks, then [FACTS] research data. Be concise."
        ),
        "max_tokens": 512,
    },
    {
        "name": "Coder+Reviewer",
        "system_prompt": (
            "You are a combined coding and review agent. "
            "Given plan and research, write code for each sub-task, then self-review for correctness. "
            "Format: [CODE] snippets, then [REVIEW] issues and fixes. Be concise."
        ),
        "max_tokens": 512,
    },
    {
        "name": "Integrator",
        "system_prompt": "You are an integration agent. Combine the plan, research, code, and review into a final summary. Output 3-5 bullet points.",
        "max_tokens": 256,
    },
]

# --- Task prompts for concurrent workflows ---
# Loaded from HumanEval benchmark for realistic evaluation
def _load_humaneval_tasks(n=10):
    """Load n HumanEval tasks as workflow inputs."""
    from human_eval.data import read_problems
    problems = read_problems()
    keys = sorted(problems.keys())[:n]
    tasks = []
    for k in keys:
        p = problems[k]
        task = (
            f"Implement the following Python function:\n\n"
            f"{p['prompt']}\n\n"
            f"Provide a complete, correct implementation that passes all tests. "
            f"Only output the function body, no additional explanation."
        )
        tasks.append(task)
    return tasks


# Default synthetic tasks (fallback if HumanEval not installed)
_WORKFLOW_TASKS_SYNTHETIC = [
    "Design a distributed key-value store that supports 1M ops/sec with strong consistency.",
    "Build a real-time recommendation system for an e-commerce platform with 10M users.",
    "Implement a fault-tolerant task scheduler for a cluster of 100 GPU nodes.",
    "Create an auto-scaling microservice orchestrator that minimizes cold-start latency.",
    "Design a log aggregation pipeline that processes 1TB/day with sub-second query latency.",
]

try:
    WORKFLOW_TASKS = _load_humaneval_tasks(n=10)
except ImportError:
    WORKFLOW_TASKS = _WORKFLOW_TASKS_SYNTHETIC

# --- GPU assignment plans ---
# 2 GPU nodes: agents distributed across GPUs
# Fixed 5-agent: agents 0,1,2 on GPU0; agents 3,4 on GPU1
# Collapsed 3-agent: agents 0,1 on GPU0; agent 2 on GPU1
FIXED_GPU_MAP = [0, 0, 0, 1, 1]  # agent_idx -> gpu_idx
COLLAPSED_GPU_MAP = [0, 0, 1]     # agent_idx -> gpu_idx


def count_cross_node_transfers(gpu_map):
    """Count how many agent transitions cross GPU boundaries."""
    count = 0
    for i in range(len(gpu_map) - 1):
        if gpu_map[i] != gpu_map[i + 1]:
            count += 1
    return count


def estimate_kv_tokens(n_agents, context_tokens=3000):
    """Estimate total KV cache token requirement for a workflow."""
    return n_agents * context_tokens
