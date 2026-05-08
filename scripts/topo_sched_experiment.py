#!/usr/bin/env python3
"""
Topology-Aware Scheduling Experiment for Multi-Agent LLM Discussion

Extends the exp29 mechanism validation pipeline with topology-aware Round 3
scheduling. The key insight: for k-regular topologies, FIFO and topo-aware
produce IDENTICAL results (all agents have the same k, all become ready
simultaneously). The difference only appears for heterogeneous-degree
topologies (BA, WS, Star) where some agents have many neighbors and others
have few.

Usage:
  python topo_sched_experiment.py --model Qwen7B --topology BarabasiAlbert --budget 256 --schedule topo-aware --dataset gsm8k --gpu-id 0
  python topo_sched_experiment.py --model Qwen7B --topology Mesh --budget 256 --schedule fifo --dataset gsm8k --gpu-id 1
"""

import argparse
import json
import os
import time
import random
import re
import heapq
from collections import defaultdict

# Import shared infrastructure from exp29
from exp29_mechanism_validation import (
    MODEL_CONFIGS,
    make_ring_topology,
    make_mesh_topology,
    make_star_topology,
    make_tree_topology,
    make_kregular_topology,
    make_barabasi_albert_topology,
    make_watts_strogatz_topology,
    TOPOLOGY_BUILDERS,
    MATH_AGENT_ROLES,
    CODE_AGENT_ROLES,
    N_AGENTS,
    N_ROUNDS,
    SOLVER_INDICES,
    extract_numeric_answer,
    extract_boxed_answer,
    normalize_answer,
    compare_answers,
    load_gsm8k,
    load_math,
    load_humaneval,
    truncate_text,
    truncate_tokens,
    build_prompt_fixed,
    extract_code_from_output,
    check_humaneval_completion,
    evaluate_humaneval,
    evaluate,
)

# ═══════════════════════════════════════════════════════════════
# Topology-Aware Scheduler
# ═══════════════════════════════════════════════════════════════

class TopologyAwareScheduler:
    """
    Schedules R3 agent execution in waves based on neighbor readiness.

    For Round 3, each agent depends on its neighbors' R2 outputs. In FIFO
    mode, all agents are submitted in a single batch. In topo-aware mode,
    agents are scheduled in waves:
      - Wave 1: agents whose ALL k neighbors have completed R2
      - Subsequent waves: agents whose neighbors are all in completed waves

    For k-regular topologies (Ring, Mesh, KRegular), all agents have the
    same degree, so they all become ready simultaneously -- FIFO and
    topo-aware produce identical scheduling. For heterogeneous topologies
    (BA, WS, Star), agents with fewer dependencies can be scheduled first,
    reducing queue wait time.
    """

    def __init__(self, topology, n_agents, schedule_mode="fifo"):
        """
        Args:
            topology: list of 3 adjacency dicts [empty, R2_graph, R3_graph]
            n_agents: number of agents
            schedule_mode: "fifo" or "topo-aware"
        """
        self.topology = topology
        self.n_agents = n_agents
        self.schedule_mode = schedule_mode
        # R3 graph: which neighbors does each agent need?
        self.r3_graph = topology[2]
        # Compute waves for topo-aware scheduling
        self.waves = self._compute_waves()
        # Per-agent scheduling metadata (filled during execution)
        self.r2_completion_times = {}
        self.r3_start_times = {}
        self.r3_end_times = {}

    def _compute_waves(self):
        """
        Compute scheduling waves using topological ordering based on
        dependency count. Agents with fewer dependencies (fewer neighbors
        in R3 graph) go first.

        Returns:
            list of lists, where waves[0] contains agent IDs for wave 0, etc.
        """
        if self.schedule_mode == "fifo":
            # Single wave: all agents at once
            return [list(range(self.n_agents))]

        # Topo-aware: sort by ascending neighbor count
        # In practice, for R3 all neighbors' R2 outputs are already available
        # before R3 starts. The scheduling difference is about WHEN each agent
        # gets its R3 prompt submitted to the GPU -- agents with fewer
        # neighbors have shorter prompts and can be dispatched first.
        #
        # We group agents into waves by dependency depth. An agent can be in
        # wave w if all its neighbors are in waves < w. Since R3 depends on
        # R2 (already complete), depth is based on neighbor count as a proxy
        # for prompt assembly time.
        #
        # For the actual scheduling, we use a priority based on:
        # 1. Number of neighbors (fewer = earlier wave)
        # 2. Agent ID as tiebreaker for determinism

        neighbor_counts = {i: len(self.r3_graph.get(i, [])) for i in range(self.n_agents)}

        # Build dependency graph: agent i depends on neighbors in R3
        # (conceptually -- since R2 is done, this is about assembly order)
        # Group agents by unique neighbor counts for wave assignment
        sorted_agents = sorted(range(self.n_agents),
                               key=lambda a: (neighbor_counts[a], a))

        # Assign waves: agents with same neighbor count are in the same wave
        waves = []
        current_count = None
        for agent in sorted_agents:
            nc = neighbor_counts[agent]
            if nc != current_count:
                waves.append([])
                current_count = nc
            waves[-1].append(agent)

        return waves

    def get_r3_batches(self):
        """
        Return list of (wave_idx, agent_ids) for R3 execution.
        FIFO: single batch with all agents.
        Topo-aware: multiple waves, ordered by ascending dependency.
        """
        return [(w, agents) for w, agents in enumerate(self.waves)]

    def record_r2_completion(self, agent_id, timestamp):
        """Record when an agent's R2 output was generated."""
        self.r2_completion_times[agent_id] = timestamp

    def record_r3_start(self, agent_id, timestamp):
        """Record when an agent's R3 prompt was submitted."""
        self.r3_start_times[agent_id] = timestamp

    def record_r3_end(self, agent_id, timestamp):
        """Record when an agent's R3 output was received."""
        self.r3_end_times[agent_id] = timestamp

    def compute_metrics(self):
        """
        Compute scheduling metrics across all agents.

        Returns:
            dict with wall_time, queue_time, latency percentiles, per-agent details
        """
        if not self.r3_start_times or not self.r3_end_times:
            return {}

        starts = list(self.r3_start_times.values())
        ends = list(self.r3_end_times.values())

        r3_wall_start = min(starts)
        r3_wall_end = max(ends)
        r3_wall_time = r3_wall_end - r3_wall_start

        # Queue time: time from R2 completion to R3 start
        queue_times = []
        for aid in range(self.n_agents):
            if aid in self.r2_completion_times and aid in self.r3_start_times:
                qt = self.r3_start_times[aid] - self.r2_completion_times[aid]
                queue_times.append(max(0.0, qt))

        # Per-agent R3 latency
        latencies = []
        for aid in range(self.n_agents):
            if aid in self.r3_start_times and aid in self.r3_end_times:
                latencies.append(self.r3_end_times[aid] - self.r3_start_times[aid])

        sorted_latencies = sorted(latencies)
        p50 = sorted_latencies[len(sorted_latencies) // 2] if sorted_latencies else 0
        p95_idx = int(len(sorted_latencies) * 0.95)
        p95 = sorted_latencies[min(p95_idx, len(sorted_latencies) - 1)] if sorted_latencies else 0

        per_agent_detail = {}
        for aid in range(self.n_agents):
            per_agent_detail[str(aid)] = {
                "r3_start_time": round(self.r3_start_times.get(aid, 0), 4),
                "r3_end_time": round(self.r3_end_times.get(aid, 0), 4),
                "r3_latency_s": round(
                    self.r3_end_times.get(aid, 0) - self.r3_start_times.get(aid, 0), 4
                ),
                "queue_wait_s": round(
                    max(0, self.r3_start_times.get(aid, 0) - self.r2_completion_times.get(aid, 0)),
                    4,
                ),
                "n_neighbors": len(self.r3_graph.get(aid, [])),
            }

        return {
            "r3_wall_time_s": round(r3_wall_time, 4),
            "r3_queue_time_s": round(sum(queue_times) / len(queue_times), 4) if queue_times else 0,
            "r3_p50_latency_s": round(p50, 4),
            "r3_p95_latency_s": round(p95, 4),
            "n_waves": len(self.waves),
            "schedule_mode": self.schedule_mode,
            "per_agent": per_agent_detail,
        }


# ═══════════════════════════════════════════════════════════════
# Discussion Loop with Topology-Aware Scheduling
# ═══════════════════════════════════════════════════════════════

def run_discussion_scheduled(llm, tokenizer, tasks, topology, budget_chars=256,
                              temperature=0.0, budget_per_neighbor=False,
                              strip_answer=False, agent_roles=None,
                              aggregation='ctk', budget_mode='char',
                              max_model_len=2048, schedule_mode='fifo'):
    """
    Run the 3-round discussion with topology-aware R3 scheduling.

    Rounds 1 and 2 are always batched (independent). Round 3 uses the
    scheduler to determine agent execution order.

    Returns:
        all_outputs: list[task][round][agent_id] -> output text
        schedule_metrics: dict from TopologyAwareScheduler.compute_metrics()
    """
    if agent_roles is None:
        agent_roles = MATH_AGENT_ROLES
    from vllm import SamplingParams

    n = len(tasks)
    all_outputs = [
        [{aid: "" for aid in range(N_AGENTS)} for _ in range(N_ROUNDS)]
        for _ in range(n)
    ]

    scheduler = TopologyAwareScheduler(topology, N_AGENTS, schedule_mode)

    # ── Rounds 1 and 2: standard batched execution (independent) ──
    for round_idx in range(2):
        topo = topology[min(round_idx, len(topology) - 1)]
        all_prompts, prompt_meta = [], []

        for wf_id in range(n):
            for agent_id in range(N_AGENTS):
                agent = agent_roles[agent_id]
                # R1 and R2 have no neighbor inputs
                messages = build_prompt_fixed(agent, tasks[wf_id], round_idx, None)
                prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                max_input_tokens = max_model_len - max(a["max_tokens"] for a in agent_roles)
                prompt_tokens = tokenizer.encode(prompt)
                if len(prompt_tokens) > max_input_tokens:
                    prompt = tokenizer.decode(
                        prompt_tokens[:max_input_tokens], skip_special_tokens=True
                    )
                all_prompts.append(prompt)
                prompt_meta.append((wf_id, agent_id))

        mt = max(a["max_tokens"] for a in agent_roles)
        sampling = SamplingParams(max_tokens=mt, temperature=temperature)

        t0 = time.perf_counter()
        outputs = llm.generate(all_prompts, sampling)
        t1 = time.perf_counter()

        r2_time = time.perf_counter()
        for i, output in enumerate(outputs):
            wf_id, agent_id = prompt_meta[i]
            all_outputs[wf_id][round_idx][agent_id] = output.outputs[0].text
            # Record R2 completion time (same for all agents in a batch)
            if round_idx == 1:
                scheduler.record_r2_completion(agent_id, r2_time)

        round_type = "INDEPENDENT"
        print(f"  Round {round_idx+1}/{N_ROUNDS} ({round_type}): {t1-t0:.1f}s ({len(all_prompts)} prompts)")

    # ── Round 3: topology-aware scheduling ──
    round_idx = 2
    topo = topology[min(round_idx, len(topology) - 1)]

    # STI: Pre-summarize neighbor R2 outputs if needed
    summarized_neighbor = {}
    if aggregation == 'sti':
        summarize_prompts = []
        for wf_id in range(n):
            for agent_id in range(N_AGENTS):
                neighbors = topo.get(agent_id, [])
                if budget_per_neighbor:
                    pnb = budget_chars
                else:
                    pnb = budget_chars // max(len(neighbors), 1)
                for nid in neighbors:
                    raw = all_outputs[wf_id][1][nid]
                    if strip_answer:
                        raw = re.sub(r'####\s*\S+.*', '', raw).rstrip()
                    original_answer = None
                    hash_match = re.search(r'####\s*(-?[\d,]+\.?\d*)', raw)
                    if hash_match:
                        original_answer = hash_match.group(1).replace(',', '').strip()
                    sp = tokenizer.apply_chat_template([
                        {"role": "system", "content": "You are a concise summarizer. You MUST end your summary with the exact line: #### <answer> where <answer> is the final numerical answer from the original solution."},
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
                if original_answer and '####' not in summary:
                    summary = summary.rstrip() + f'\n#### {original_answer}'
                summarized_neighbor[(wf_id, agent_id, nid)] = summary
            print(f"  STI summarization: {t_sti1-t_sti0:.1f}s ({len(summarize_prompts)} summaries)")

    # Build R3 prompts for all agents first (prompt construction is fast)
    r3_prompts = {}  # (wf_id, agent_id) -> prompt_string
    for wf_id in range(n):
        for agent_id in range(N_AGENTS):
            agent = agent_roles[agent_id]
            neighbors = topo.get(agent_id, [])
            neighbor_outs = None

            if neighbors:
                if aggregation == 'sti':
                    combined = ""
                    for nid in sorted(neighbors):
                        name = agent_roles[nid]["name"]
                        summary = summarized_neighbor.get((wf_id, agent_id, nid), "")
                        combined += f"[{name}] {summary}\n\n"
                    if budget_per_neighbor:
                        eff_budget = budget_chars * len(neighbors)
                    else:
                        eff_budget = budget_chars
                    neighbor_outs = {0: truncate_text(combined, eff_budget)}
                else:
                    # CTK: raw concatenation + truncation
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
                    if budget_mode == 'token':
                        neighbor_outs = {0: truncate_tokens(combined, eff_budget, tokenizer)}
                    else:
                        neighbor_outs = {0: truncate_text(combined, eff_budget)}

            messages = build_prompt_fixed(agent, tasks[wf_id], round_idx, neighbor_outs)
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            max_input_tokens = max_model_len - max(a["max_tokens"] for a in agent_roles)
            prompt_tokens = tokenizer.encode(prompt)
            if len(prompt_tokens) > max_input_tokens:
                prompt = tokenizer.decode(
                    prompt_tokens[:max_input_tokens], skip_special_tokens=True
                )
            r3_prompts[(wf_id, agent_id)] = prompt

    # Execute R3 in waves
    r3_batches = scheduler.get_r3_batches()
    mt = max(a["max_tokens"] for a in agent_roles)
    sampling = SamplingParams(max_tokens=mt, temperature=temperature)

    total_r3_prompts = 0
    r3_wall_start = time.perf_counter()

    for wave_idx, agent_ids in r3_batches:
        # For each wave, submit all tasks for the agents in this wave
        wave_prompts = []
        wave_meta = []
        for wf_id in range(n):
            for agent_id in agent_ids:
                wave_prompts.append(r3_prompts[(wf_id, agent_id)])
                wave_meta.append((wf_id, agent_id))

        wave_start = time.perf_counter()
        for agent_id in agent_ids:
            scheduler.record_r3_start(agent_id, wave_start)

        if wave_prompts:
            wave_outputs = llm.generate(wave_prompts, sampling)

        wave_end = time.perf_counter()
        for agent_id in agent_ids:
            scheduler.record_r3_end(agent_id, wave_end)

        for i, output in enumerate(wave_outputs):
            wf_id, agent_id = wave_meta[i]
            all_outputs[wf_id][round_idx][agent_id] = output.outputs[0].text

        total_r3_prompts += len(wave_prompts)
        print(f"  Round 3/3 (AGGREGATED, wave {wave_idx+1}/{len(r3_batches)}): "
              f"{wave_end-wave_start:.1f}s ({len(wave_prompts)} prompts, "
              f"agents: {agent_ids[:4]}{'...' if len(agent_ids) > 4 else ''})")

    r3_wall_end = time.perf_counter()
    print(f"  Round 3 total: {r3_wall_end-r3_wall_start:.1f}s ({total_r3_prompts} prompts, "
          f"{len(r3_batches)} waves)")

    schedule_metrics = scheduler.compute_metrics()

    # Compute throughput: workflows completed per minute
    # Wall time from R3 start to R3 end gives the R3-only throughput
    r3_wall = r3_wall_end - r3_wall_start
    throughput = n / (r3_wall / 60) if r3_wall > 0 else 0
    schedule_metrics["throughput_wf_per_min"] = round(throughput, 2)

    return all_outputs, schedule_metrics


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Topology-aware scheduling experiment for multi-agent LLM discussion"
    )
    parser.add_argument("--model", type=str, required=True,
                        choices=["Qwen7B", "Llama1B", "Llama3B", "Llama8B"])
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
    parser.add_argument("--schedule", type=str, default="fifo",
                        choices=["fifo", "topo-aware"],
                        help="R3 scheduling strategy: fifo (batch all) or topo-aware (wave-based)")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--n-tasks", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--aggregation", type=str, default="ctk",
                        choices=["ctk", "sti"],
                        help="Aggregation mode: ctk=concat+truncate, sti=summarize-then-input")
    parser.add_argument("--strip-answer", action="store_true",
                        help="Remove #### answer lines from neighbor outputs before truncation")
    parser.add_argument("--budget-mode", type=str, default="char",
                        choices=["char", "token"],
                        help="Budget truncation mode: char (character-based) or token (token-based)")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Sampling temperature for generation (default: 0.0)")
    parser.add_argument("--ba-m", type=int, default=2,
                        help="Barabasi-Albert m parameter: edges to attach from new node (default: 2)")
    parser.add_argument("--ws-k", type=int, default=4,
                        help="Watts-Strogatz k parameter: nearest neighbors in ring lattice (default: 4)")
    parser.add_argument("--ws-p", type=float, default=0.3,
                        help="Watts-Strogatz p parameter: rewiring probability (default: 0.3)")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    if args.dataset != "humaneval":
        os.environ["HF_HUB_OFFLINE"] = "1"

    mcfg = MODEL_CONFIGS[args.model]
    model_path = mcfg["path"]

    # ── Build topology ──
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
        if args.topology == "Ring":
            k_degree = 1
        elif args.topology == "Mesh":
            k_degree = N_AGENTS - 1
        elif args.topology == "Star":
            k_degree = N_AGENTS - 1  # hub view; leaves see k=1
        elif args.topology == "Tree":
            k_degree = 2
        else:
            k_degree = 0

    # Compute effective per-neighbor budget
    if args.budget_per_neighbor:
        effective_budget = args.budget * k_degree
        per_neighbor_budget = args.budget
    else:
        effective_budget = args.budget
        per_neighbor_budget = args.budget // max(k_degree, 1)

    # Compute degree statistics for heterogeneous topologies
    degree_stats = {}
    r3_graph = topo[2]
    degrees = [len(r3_graph.get(i, [])) for i in range(N_AGENTS)]
    degree_stats = {
        "min": min(degrees),
        "max": max(degrees),
        "mean": round(sum(degrees) / len(degrees), 2),
        "std": round(
            (sum((d - sum(degrees)/len(degrees))**2 for d in degrees) / len(degrees))**0.5,
            2
        ),
    }

    # Compute scheduling waves for reporting
    scheduler_preview = TopologyAwareScheduler(topo, N_AGENTS, args.schedule)
    wave_info = []
    for w, agents in scheduler_preview.get_r3_batches():
        wave_info.append({
            "wave": w,
            "agents": agents,
            "count": len(agents),
            "degree_range": (
                f"{min(len(r3_graph.get(a, [])) for a in agents)}"
                f"-{max(len(r3_graph.get(a, [])) for a in agents)}"
            ) if agents else "N/A",
        })

    print(f"TopoSched: {args.model} | {args.dataset} | {topo_label} | B={args.budget} | schedule={args.schedule}")
    print(f"  GPU: {args.gpu_id}, Tasks: {args.n_tasks}")
    print(f"  Budget: total={effective_budget}, per-neighbor={per_neighbor_budget}")
    print(f"  budget-per-neighbor: {args.budget_per_neighbor}")
    print(f"  aggregation: {args.aggregation}")
    print(f"  strip-answer: {args.strip_answer}")
    print(f"  Degree stats: min={degree_stats['min']}, max={degree_stats['max']}, "
          f"mean={degree_stats['mean']}, std={degree_stats['std']}")
    print(f"  Scheduling waves: {len(wave_info)}")
    for wi in wave_info:
        print(f"    Wave {wi['wave']}: {wi['count']} agents (degree {wi['degree_range']})")

    # ── Load model ──
    print(f"Loading model from {model_path}...")
    from vllm import LLM
    from transformers import AutoTokenizer

    llm_kwargs = dict(
        model=model_path, tensor_parallel_size=1,
        gpu_memory_utilization=mcfg["gpu_mem"],
        dtype="float16", trust_remote_code=True,
        max_model_len=mcfg["max_model_len"], enforce_eager=True,
    )
    if mcfg.get("quantization"):
        llm_kwargs["quantization"] = mcfg["quantization"]
    llm = LLM(**llm_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    print("Model loaded.")

    # ── Load dataset ──
    if args.dataset == "gsm8k":
        tasks, golds = load_gsm8k(args.n_tasks, args.seed)
    elif args.dataset == "math":
        tasks, golds = load_math(args.n_tasks, args.seed)
    else:
        tasks, golds = load_humaneval(args.n_tasks, args.seed)
    print(f"Loaded {len(tasks)} tasks.")

    # Select agent roles based on dataset
    agent_roles = CODE_AGENT_ROLES if args.dataset == "humaneval" else MATH_AGENT_ROLES

    # ── Run experiment ──
    t0 = time.perf_counter()
    all_outputs, schedule_metrics = run_discussion_scheduled(
        llm, tokenizer, tasks, topo,
        budget_chars=args.budget,
        temperature=args.temperature,
        budget_per_neighbor=args.budget_per_neighbor,
        strip_answer=args.strip_answer,
        agent_roles=agent_roles,
        aggregation=args.aggregation,
        budget_mode=args.budget_mode,
        max_model_len=mcfg["max_model_len"],
        schedule_mode=args.schedule,
    )
    eval_res = evaluate(all_outputs, golds, args.dataset)
    t_total = time.perf_counter() - t0

    # ── Build result JSON ──
    result = {
        "experiment": "topo_sched_experiment",
        "model": args.model,
        "model_path": model_path,
        "topology": args.topology,
        "topology_label": topo_label,
        "k_degree": k_degree,
        "degree_stats": degree_stats,
        "dataset": args.dataset,
        "budget": args.budget,
        "budget_per_neighbor": args.budget_per_neighbor,
        "effective_budget": effective_budget,
        "per_neighbor_budget": per_neighbor_budget,
        "aggregation": args.aggregation,
        "strip_answer": args.strip_answer,
        "budget_mode": args.budget_mode,
        "temperature": args.temperature,
        "schedule_mode": args.schedule,
        "n_waves": len(wave_info),
        "wave_info": wave_info,
        "n_agents": N_AGENTS,
        "n_tasks": len(tasks),
        "seed": args.seed,
        "gpu_id": args.gpu_id,
        "wall_time_s": round(t_total, 1),
        "eval_single_coder": eval_res["single_coder"],
        "eval_majority_vote": eval_res["majority_vote"],
        "eval_best_of_4": eval_res["best_of_4"],
        # Scheduling metrics
        "schedule_metrics": schedule_metrics,
    }

    # ── Save results ──
    agg_suffix = f"_{args.aggregation}" if args.aggregation != "ctk" else ""
    strip_suffix = "_strip" if args.strip_answer else ""
    budget_mode_suffix = "_token" if args.budget_mode == "token" else ""
    temp_suffix = f"_T{args.temperature}" if args.temperature != 0.0 else ""
    bper_suffix = "_perN" if args.budget_per_neighbor else ""
    sched_suffix = f"_{args.schedule}"
    output_path = args.output or (
        f"toposched_{args.model}_{args.dataset}_{topo_label}_B{args.budget}"
        f"{bper_suffix}{agg_suffix}{strip_suffix}{budget_mode_suffix}"
        f"{temp_suffix}{sched_suffix}_gpu{args.gpu_id}.json"
    )
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    sc = eval_res["single_coder"]
    mv = eval_res["majority_vote"]
    bo4 = eval_res["best_of_4"]
    print(f"\n  Result: SC={sc['pass_rate']}% MV={mv['pass_rate']}% Bo4={bo4['pass_rate']}% ({t_total:.0f}s)")
    print(f"  Schedule: {args.schedule}, waves={len(wave_info)}, "
          f"R3 wall={schedule_metrics.get('r3_wall_time_s', 'N/A')}s, "
          f"queue={schedule_metrics.get('r3_queue_time_s', 'N/A')}s, "
          f"p50={schedule_metrics.get('r3_p50_latency_s', 'N/A')}s, "
          f"p95={schedule_metrics.get('r3_p95_latency_s', 'N/A')}s, "
          f"throughput={schedule_metrics.get('throughput_wf_per_min', 'N/A')} wf/min")
    print(f"  Saved to {output_path}")

    del llm
    import gc; gc.collect()
    import torch; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
