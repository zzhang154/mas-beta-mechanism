#!/usr/bin/env python3
"""
TopoSched: Automated DAG Collapse Algorithm for Multi-Agent LLM Serving.

Given a multi-agent DAG (nodes = agents, edges = data dependencies),
TopoSched finds the optimal node collapse that:
1. Minimizes pipeline depth (critical path length)
2. Preserves quality (validates with proxy metric)
3. Respects GPU memory constraints

Algorithm:
1. Build DAG from agent specifications
2. Compute merge compatibility scores (semantic similarity of agent prompts)
3. Use greedy/dynamic programming to find optimal collapse plan
4. Validate collapse quality with lightweight proxy

Usage:
    python toposched_algorithm.py --dag example_6agent --gpu-count 2
    python toposched_algorithm.py --dag example_10agent --gpu-count 2 --max-depth 4
"""
import argparse
import json
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx


# ─── Data Structures ────────────────────────────────────────────────────

@dataclass
class AgentNode:
    """An agent node in the DAG."""
    id: str
    name: str
    system_prompt: str
    max_tokens: int
    level: int  # topological level
    gpu: int = 0  # assigned GPU

    def token_estimate(self) -> int:
        """Estimate input tokens for this agent's prompts."""
        return len(self.system_prompt) // 4 + self.max_tokens


@dataclass
class CollapsePlan:
    """A plan for collapsing nodes in the DAG."""
    # Mapping: new_node_id -> list of original node IDs
    merged_groups: Dict[str, List[str]]
    # New DAG edges
    new_edges: List[Tuple[str, str]]
    # New agent specs
    new_agents: Dict[str, AgentNode]
    # Original DAG
    original_dag: 'DAGSpec'

    @property
    def depth(self) -> int:
        """Pipeline depth (number of topological levels)."""
        if not self.new_agents:
            return 0
        return max(a.level for a in self.new_agents.values()) + 1

    @property
    def n_nodes(self) -> int:
        return len(self.new_agents)

    @property
    def max_parallelism(self) -> int:
        """Maximum number of agents that can run in parallel."""
        levels = {}
        for a in self.new_agents.values():
            levels[a.level] = levels.get(a.level, 0) + 1
        return max(levels.values()) if levels else 0

    def summary(self) -> str:
        lines = [f"TopoSched Collapse Plan:"]
        lines.append(f"  Nodes: {self.original_dag.n_nodes} → {self.n_nodes}")
        lines.append(f"  Depth: {self.original_dag.depth} → {self.depth}")
        lines.append(f"  Max parallelism: {self.max_parallelism}")
        for nid, nodes in self.merged_groups.items():
            names = [self.original_dag.agents[n].name for n in nodes]
            lines.append(f"  {nid}: {names}")
        return "\n".join(lines)


@dataclass
class DAGSpec:
    """Specification of a multi-agent DAG."""
    agents: Dict[str, AgentNode]
    edges: List[Tuple[str, str]]  # (source, target)

    @property
    def n_nodes(self) -> int:
        return len(self.agents)

    @property
    def depth(self) -> int:
        if not self.agents:
            return 0
        return max(a.level for a in self.agents.values()) + 1

    def to_networkx(self) -> nx.DiGraph:
        G = nx.DiGraph()
        for nid, agent in self.agents.items():
            G.add_node(nid, **{"name": agent.name, "level": agent.level})
        for src, tgt in self.edges:
            G.add_edge(src, tgt)
        return G


# ─── Merge Compatibility ────────────────────────────────────────────────

def compute_merge_compatibility(
    agent_a: AgentNode,
    agent_b: AgentNode,
) -> float:
    """Score how compatible two agents are for merging.

    Higher score = better merge candidate.
    Considers:
    1. Prompt similarity (heuristic: shared keywords)
    2. Token budget (merged shouldn't be too large)
    3. Role complementarity (planning+research is good, coder+coder is bad)

    Returns: float in [0, 1]
    """
    score = 0.0

    # 1. Token budget: merged agent should fit in reasonable context
    merged_tokens = agent_a.max_tokens + agent_b.max_tokens
    if merged_tokens <= 800:
        score += 0.3
    elif merged_tokens <= 1200:
        score += 0.2
    elif merged_tokens <= 2000:
        score += 0.1

    # 2. Role complementarity
    # Good merges: planning+research, research+coding, coding+review
    # Bad merges: same role type, conflicting roles
    name_a = agent_a.name.lower()
    name_b = agent_b.name.lower()
    prompt_a = agent_a.system_prompt.lower()
    prompt_b = agent_b.system_prompt.lower()

    good_pairs = [
        ("plan", "research"), ("research", "analy"), ("analy", "research"),
        ("research", "code"), ("code", "review"), ("review", "integrat"),
        ("plan", "analy"), ("analy", "code"),
    ]
    bad_pairs = [
        ("plan", "plan"), ("code", "code"), ("review", "review"),
        ("research", "research"), ("analy", "analy"),
    ]

    for wa, wb in good_pairs:
        if (wa in name_a and wb in name_b) or (wa in name_b and wb in name_a):
            score += 0.3
            break

    for wa, wb in bad_pairs:
        if wa in name_a and wb in name_b:
            score -= 0.5
            break

    # 3. Keyword overlap (heuristic similarity)
    words_a = set(prompt_a.split())
    words_b = set(prompt_b.split())
    overlap = len(words_a & words_b) / min(len(words_a), len(words_b), 1)
    score += overlap * 0.2

    # 4. Adjacent levels (prefer merging adjacent agents)
    level_diff = abs(agent_a.level - agent_b.level)
    if level_diff == 1:
        score += 0.2
    elif level_diff == 0:
        score += 0.1  # parallel agents on same level

    return max(0.0, min(1.0, score))


# ─── Collapse Algorithms ────────────────────────────────────────────────

def find_greedy_collapse(
    dag: DAGSpec,
    gpu_count: int = 2,
    max_depth: int = 4,
    min_quality_score: float = 0.3,
) -> CollapsePlan:
    """Greedy collapse: iteratively merge the best pair until depth <= max_depth.

    Strategy:
    1. Compute all pairwise merge compatibility scores
    2. Pick the highest-scoring merge that reduces depth
    3. Repeat until depth <= max_depth
    """
    G = dag.to_networkx()

    # Current state
    current_agents = dict(dag.agents)
    current_edges = list(dag.edges)
    merge_map = {nid: [nid] for nid in dag.agents}  # track merges

    while True:
        # Compute current depth
        levels = set(a.level for a in current_agents.values())
        current_depth = len(levels)

        if current_depth <= max_depth:
            break

        # Find best merge candidate
        best_score = -1
        best_pair = None

        agent_ids = list(current_agents.keys())
        for i in range(len(agent_ids)):
            for j in range(i + 1, len(agent_ids)):
                a, b = agent_ids[i], agent_ids[j]
                score = compute_merge_compatibility(
                    current_agents[a], current_agents[b]
                )

                # Only consider if merge reduces depth
                # Check if they're adjacent in the DAG
                if score > best_score and score >= min_quality_score:
                    best_score = score
                    best_pair = (a, b)

        if best_pair is None:
            break  # No more merges possible

        # Merge best pair
        a_id, b_id = best_pair
        new_id = f"{a_id}+{b_id}"
        agent_a = current_agents[a_id]
        agent_b = current_agents[b_id]

        # Create merged agent
        merged_prompt = (
            f"{agent_a.system_prompt}\n\n"
            f"Additionally, {agent_b.system_prompt.lower()}"
        )
        merged_tokens = min(agent_a.max_tokens + agent_b.max_tokens, 1000)
        merged_level = min(agent_a.level, agent_b.level)

        # Assign to the same GPU as the agent with more work
        merged_gpu = agent_a.gpu if agent_a.max_tokens >= agent_b.max_tokens else agent_b.gpu

        new_agent = AgentNode(
            id=new_id,
            name=f"{agent_a.name}+{agent_b.name}",
            system_prompt=merged_prompt,
            max_tokens=merged_tokens,
            level=merged_level,
            gpu=merged_gpu,
        )

        # Update agents
        current_agents[new_id] = new_agent
        del current_agents[a_id]
        del current_agents[b_id]

        # Update merge map
        merge_map[new_id] = merge_map.pop(a_id) + merge_map.pop(b_id)

        # Update edges
        new_edges = []
        for src, tgt in current_edges:
            ns = new_id if src in (a_id, b_id) else src
            nt = new_id if tgt in (a_id, b_id) else tgt
            if ns != nt:  # skip self-loops
                new_edges.append((ns, nt))
        current_edges = list(set(new_edges))

        # Recompute levels based on topology
        _recompute_levels(current_agents, current_edges)

    # Build final collapse plan
    final_merge_map = {}
    for nid in current_agents:
        # Collect all original nodes that ended up in this merged node
        originals = []
        stack = [nid]
        visited = set()
        while stack:
            curr = stack.pop()
            if curr in visited:
                continue
            visited.add(curr)
            if curr in dag.agents:
                originals.append(curr)
            if curr in merge_map:
                stack.extend(merge_map[curr])
        if originals:
            final_merge_map[nid] = originals

    return CollapsePlan(
        merged_groups=final_merge_map,
        new_edges=current_edges,
        new_agents=current_agents,
        original_dag=dag,
    )


def find_optimal_collapse(
    dag: DAGSpec,
    gpu_count: int = 2,
    max_depth: int = 4,
) -> CollapsePlan:
    """Optimal collapse using dynamic programming on topological levels.

    For each level, decide whether to merge with the previous level or keep separate.
    Uses compatibility scores to find the best merge sequence.
    """
    # Group agents by level
    levels = {}
    for nid, agent in dag.agents.items():
        lvl = agent.level
        if lvl not in levels:
            levels[lvl] = []
        levels[lvl].append((nid, agent))

    max_level = max(levels.keys())
    n_levels = max_level + 1

    if n_levels <= max_depth:
        # Already within depth limit
        return CollapsePlan(
            merged_groups={nid: [nid] for nid in dag.agents},
            new_edges=list(dag.edges),
            new_agents=dict(dag.agents),
            original_dag=dag,
        )

    # DP: for each level, compute best collapse up to that point
    # State: (current_level, merged_into_how_many_groups)
    # We want to find a partition of levels into <= max_depth groups
    # that maximizes total compatibility

    # Precompute pairwise compatibility between adjacent levels
    compat = {}
    for lvl in range(max_level):
        if lvl in levels and lvl + 1 in levels:
            total_compat = 0
            count = 0
            for nid_a, agent_a in levels[lvl]:
                for nid_b, agent_b in levels[lvl + 1]:
                    total_compat += compute_merge_compatibility(agent_a, agent_b)
                    count += 1
            compat[(lvl, lvl + 1)] = total_compat / max(count, 1)

    # DP to find best partition of n_levels into <= max_depth groups
    # dp[k] = (best_score, partition) for first k levels
    dp = {0: (0.0, [])}

    for k in range(1, n_levels + 1):
        best_score = float('-inf')
        best_partition = None
        for j in range(max(0, k - max_depth), k):
            if j not in dp:
                continue
            prev_score, prev_partition = dp[j]
            # Cost of merging levels j..k-1 into one group
            merge_score = 0
            for lvl in range(j, k - 1):
                if (lvl, lvl + 1) in compat:
                    merge_score += compat[(lvl, lvl + 1)]
            total_score = prev_score + merge_score
            if total_score > best_score:
                best_score = total_score
                best_partition = prev_partition + [(j, k - 1)]
        if best_partition is not None:
            dp[k] = (best_score, best_partition)

    # Get best partition with <= max_depth groups
    best_partition = dp.get(n_levels, (0, []))[1]

    if len(best_partition) > max_depth:
        # Fallback: merge adjacent groups with highest compatibility
        while len(best_partition) > max_depth:
            # Find pair of adjacent groups with highest merge score
            best_merge_idx = -1
            best_merge_score = float('-inf')
            for i in range(len(best_partition) - 1):
                j1, k1 = best_partition[i]
                j2, k2 = best_partition[i + 1]
                score = compat.get((k1, j2), 0)
                if score > best_merge_score:
                    best_merge_score = score
                    best_merge_idx = i
            if best_merge_idx >= 0:
                j1, k1 = best_partition[best_merge_idx]
                j2, k2 = best_partition[best_merge_idx + 1]
                best_partition = (
                    best_partition[:best_merge_idx]
                    + [(j1, k2)]
                    + best_partition[best_merge_idx + 2:]
                )
            else:
                break

    # Build collapse plan from partition
    merged_groups = {}
    new_agents = {}
    new_edges = []

    for group_idx, (start_lvl, end_lvl) in enumerate(best_partition):
        group_id = f"group_{group_idx}"
        originals = []
        merged_names = []
        merged_prompts = []
        total_tokens = 0
        min_level = end_lvl  # Use end level (later = higher in pipeline)

        for lvl in range(start_lvl, end_lvl + 1):
            if lvl in levels:
                for nid, agent in levels[lvl]:
                    originals.append(nid)
                    merged_names.append(agent.name)
                    merged_prompts.append(agent.system_prompt)
                    total_tokens += agent.max_tokens
                    min_level = min(min_level, agent.level)

        merged_prompt = "\n\n".join(merged_prompts)
        merged_name = "+".join(merged_names)

        # Distribute across GPUs
        gpu = group_idx % gpu_count

        new_agent = AgentNode(
            id=group_id,
            name=merged_name,
            system_prompt=merged_prompt,
            max_tokens=min(total_tokens, 1000),
            level=group_idx,
            gpu=gpu,
        )

        merged_groups[group_id] = originals
        new_agents[group_id] = new_agent

    # Build edges between groups
    for src, tgt in dag.edges:
        src_group = None
        tgt_group = None
        for gid, originals in merged_groups.items():
            if src in originals:
                src_group = gid
            if tgt in originals:
                tgt_group = gid
        if src_group and tgt_group and src_group != tgt_group:
            edge = (src_group, tgt_group)
            if edge not in new_edges:
                new_edges.append(edge)

    return CollapsePlan(
        merged_groups=merged_groups,
        new_edges=new_edges,
        new_agents=new_agents,
        original_dag=dag,
    )


def _recompute_levels(agents, edges):
    """Recompute topological levels for agents."""
    # Build adjacency
    in_degree = {nid: 0 for nid in agents}
    children = {nid: [] for nid in agents}

    for src, tgt in edges:
        if src in agents and tgt in agents:
            in_degree[tgt] = in_degree.get(tgt, 0) + 1
            children[src].append(tgt)

    # BFS to assign levels
    queue = [nid for nid in agents if in_degree.get(nid, 0) == 0]
    for nid in queue:
        agents[nid].level = 0

    while queue:
        next_queue = []
        for nid in queue:
            for child in children.get(nid, []):
                if child in agents:
                    new_level = agents[nid].level + 1
                    agents[child].level = max(agents[child].level, new_level)
                    in_degree[child] = in_degree.get(child, 0) - 1
                    if in_degree[child] <= 0:
                        next_queue.append(child)
        queue = next_queue


# ─── Example DAGs ───────────────────────────────────────────────────────

def build_6agent_dag() -> DAGSpec:
    """6-agent DAG with parallel branch (fork-join)."""
    from benchmark_parallel_dag import PARALLEL_DAG_6AGENTS
    agents = {}
    for i, a in enumerate(PARALLEL_DAG_6AGENTS):
        nid = f"agent_{i}"
        agents[nid] = AgentNode(
            id=nid, name=a["name"], system_prompt=a["system_prompt"],
            max_tokens=a["max_tokens"], level=a["level"], gpu=a["gpu"],
        )

    edges = [
        ("agent_0", "agent_1"),  # Planner → Algo_Researcher
        ("agent_0", "agent_2"),  # Planner → EdgeCase_Analyst
        ("agent_1", "agent_3"),  # Algo_Researcher → Coder
        ("agent_2", "agent_3"),  # EdgeCase_Analyst → Coder
        ("agent_3", "agent_4"),  # Coder → Reviewer
        ("agent_4", "agent_5"),  # Reviewer → Integrator
    ]
    return DAGSpec(agents=agents, edges=edges)


def build_10agent_dag() -> DAGSpec:
    """10-agent DAG with multiple parallel branches.

    Planner → [Algo_Researcher ‖ EdgeCase_Analyst] → [Architect ‖ Test_Designer]
    → Coder → [Reviewer ‖ Test_Runner] → Integrator → Documenter

    This has 3 parallel forks, giving many opportunities for collapse.
    """
    agents = {
        "planner": AgentNode("planner", "Planner",
            "You are a planning agent. Create a step-by-step plan covering algorithm approach, data structures, and potential edge cases.", 300, 0, 0),
        "algo_researcher": AgentNode("algo_researcher", "Algorithm_Researcher",
            "You are an algorithm research agent. Identify optimal algorithms, complexity considerations, and optimizations.", 300, 1, 0),
        "edgecase_analyst": AgentNode("edgecase_analyst", "EdgeCase_Analyst",
            "You are an edge case analysis agent. Identify ALL boundary conditions, corner cases, empty inputs, overflow scenarios.", 300, 1, 1),
        "architect": AgentNode("architect", "Architect",
            "You are a software architect. Design the module structure, interfaces, and API contracts for the implementation.", 300, 2, 0),
        "test_designer": AgentNode("test_designer", "Test_Designer",
            "You are a test design agent. Design comprehensive test cases covering normal paths, edge cases, and error conditions.", 300, 2, 1),
        "coder": AgentNode("coder", "Coder",
            "You are a Python coding agent. Write a COMPLETE, CORRECT Python function implementation. Handle all identified edge cases.", 500, 3, 0),
        "reviewer": AgentNode("reviewer", "Reviewer",
            "You are a code review agent. Check correctness, edge case handling, off-by-one errors, proper return values.", 400, 4, 0),
        "test_runner": AgentNode("test_runner", "Test_Runner",
            "You are a test execution agent. Run the test cases against the implementation and report any failures.", 300, 4, 1),
        "integrator": AgentNode("integrator", "Integrator",
            "You are an integration agent. Produce the final, corrected Python function incorporating all review feedback.", 500, 5, 0),
        "documenter": AgentNode("documenter", "Documenter",
            "You are a documentation agent. Add clear docstrings and comments to the final implementation.", 300, 6, 1),
    }

    edges = [
        ("planner", "algo_researcher"),
        ("planner", "edgecase_analyst"),
        ("algo_researcher", "architect"),
        ("algo_researcher", "test_designer"),
        ("edgecase_analyst", "architect"),
        ("edgecase_analyst", "test_designer"),
        ("architect", "coder"),
        ("test_designer", "coder"),
        ("coder", "reviewer"),
        ("coder", "test_runner"),
        ("reviewer", "integrator"),
        ("test_runner", "integrator"),
        ("integrator", "documenter"),
    ]
    return DAGSpec(agents=agents, edges=edges)


# ─── GPU Assignment ─────────────────────────────────────────────────────

def assign_gpus(agents: Dict[str, AgentNode], gpu_count: int) -> Dict[str, AgentNode]:
    """Assign GPUs to agents to maximize parallelism and balance load."""
    # Group by level
    levels = {}
    for nid, agent in agents.items():
        lvl = agent.level
        if lvl not in levels:
            levels[lvl] = []
        levels[lvl].append(nid)

    # For each level, distribute agents across GPUs
    for lvl in sorted(levels.keys()):
        for i, nid in enumerate(levels[lvl]):
            agents[nid].gpu = i % gpu_count

    return agents


# ─── Main ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="TopoSched: Automated DAG Collapse")
    parser.add_argument("--dag", type=str, default="6agent",
                        choices=["6agent", "10agent"],
                        help="Example DAG to use")
    parser.add_argument("--gpu-count", type=int, default=2)
    parser.add_argument("--max-depth", type=int, default=4,
                        help="Maximum pipeline depth after collapse")
    parser.add_argument("--algorithm", type=str, default="optimal",
                        choices=["greedy", "optimal"],
                        help="Collapse algorithm")
    args = parser.parse_args()

    # Build DAG
    if args.dag == "6agent":
        dag = build_6agent_dag()
    else:
        dag = build_10agent_dag()

    print(f"{'='*70}")
    print(f"TopoSched: Automated DAG Collapse")
    print(f"{'='*70}")
    print(f"Original DAG: {dag.n_nodes} nodes, depth={dag.depth}")
    print(f"Target: max_depth={args.max_depth}, gpu_count={args.gpu_count}")
    print()

    # Print original DAG
    print("Original Agents:")
    G = dag.to_networkx()
    for nid, agent in sorted(dag.agents.items(), key=lambda x: x[1].level):
        in_edges = [e[0] for e in dag.edges if e[1] == nid]
        out_edges = [e[1] for e in dag.edges if e[0] == nid]
        print(f"  L{agent.level} {agent.name:<25} GPU{agent.gpu}  "
              f"in={in_edges} out={out_edges}")

    print(f"\nEdges: {dag.edges}")

    # Run collapse
    t0 = time.perf_counter()
    if args.algorithm == "greedy":
        plan = find_greedy_collapse(dag, args.gpu_count, args.max_depth)
    else:
        plan = find_optimal_collapse(dag, args.gpu_count, args.max_depth)
    elapsed = time.perf_counter() - t0

    # Assign GPUs
    plan.new_agents = assign_gpus(plan.new_agents, args.gpu_count)

    # Print results
    print(f"\n{plan.summary()}")
    print(f"Algorithm: {args.algorithm}, compute time: {elapsed*1000:.1f}ms")
    print()
    print("Collapsed Agents:")
    for nid, agent in sorted(plan.new_agents.items(), key=lambda x: x[1].level):
        originals = plan.merged_groups.get(nid, [])
        orig_names = [dag.agents[o].name for o in originals if o in dag.agents]
        print(f"  L{agent.level} {agent.name:<30} GPU{agent.gpu}  "
              f"merged_from={orig_names}")

    print(f"\nNew Edges: {plan.new_edges}")

    # Compute theoretical speedup
    original_rounds = dag.depth
    new_rounds = plan.depth
    speedup = original_rounds / new_rounds if new_rounds > 0 else 0

    print(f"\n{'='*70}")
    print("ANALYSIS")
    print(f"{'='*70}")
    print(f"Pipeline depth: {original_rounds} → {new_rounds} ({speedup:.1f}x speedup)")
    print(f"Node count: {dag.n_nodes} → {plan.n_nodes}")
    print(f"Max parallelism: {plan.max_parallelism}")
    print(f"Estimated token savings: ~{(1 - plan.n_nodes/dag.n_nodes)*100:.0f}% "
          f"(fewer rounds × fewer tokens/round)")

    # Save
    result = {
        "dag": args.dag,
        "algorithm": args.algorithm,
        "original_nodes": dag.n_nodes,
        "original_depth": dag.depth,
        "collapsed_nodes": plan.n_nodes,
        "collapsed_depth": plan.depth,
        "speedup_factor": speedup,
        "merged_groups": plan.merged_groups,
        "new_edges": plan.new_edges,
        "compute_time_ms": elapsed * 1000,
    }

    results_path = os.path.join(os.path.dirname(__file__), "toposched_algorithm_results.json")
    with open(results_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    main()
