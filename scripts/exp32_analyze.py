#!/usr/bin/env python3
"""
Exp 32 Analysis: Scaling efficiency, communication decomposition, tail latency.

Reads exp32_*.json result files and generates:
  1. Scaling efficiency plot (throughput vs nodes)
  2. Communication decomposition (compute/sync/comm bars)
  3. Tail latency CDF
  4. Budget × Network heatmap
"""

import json
import glob
import os
import sys
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


def load_results(pattern="exp32_*.json"):
    """Load all exp32 result JSON files."""
    results = []
    for f in sorted(glob.glob(pattern)):
        try:
            d = json.load(open(f))
            if d.get("experiment") == "exp32_distributed":
                d["_file"] = f
                results.append(d)
        except Exception as e:
            print(f"Warning: Failed to load {f}: {e}")
    return results


def plot_scaling_efficiency(results, outdir="."):
    """Plot throughput and scaling efficiency vs number of nodes."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    profiles = ["local", "10gbe", "ib100g"]
    colors = {"local": "#2196F3", "10gbe": "#FF9800", "ib100g": "#4CAF50"}
    labels = {"local": "NVLink (local)", "10gbe": "10GbE", "ib100g": "IB 100G"}

    for profile in profiles:
        # Group by profile
        data = [(d["n_nodes"], d["wall_time_s"], d["n_tasks"],
                 d["eval_single_coder"]["pass_rate"])
                for d in results
                if d.get("profile") == profile and d.get("budget") == 256]

        if not data:
            continue

        data.sort(key=lambda x: x[0])
        nodes = [d[0] for d in data]
        throughputs = [d[2] / d[1] for d in data]  # tasks/s
        quality = [d[3] for d in data]

        # Throughput
        ax1.plot(nodes, throughputs, 'o-', color=colors[profile],
                 label=labels[profile], linewidth=2, markersize=8)

        # Scaling efficiency
        if len(throughputs) > 0 and throughputs[0] > 0:
            base_tp = throughputs[0]
            efficiency = [tp / (n * base_tp) for tp, n in zip(throughputs, nodes)]
            ax2.plot(nodes, efficiency, 'o-', color=colors[profile],
                     label=labels[profile], linewidth=2, markersize=8)

    ax1.set_xlabel("Number of Nodes", fontsize=12)
    ax1.set_ylabel("Throughput (tasks/s)", fontsize=12)
    ax1.set_title("Data-Parallel Scaling", fontsize=14)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel("Number of Nodes", fontsize=12)
    ax2.set_ylabel("Scaling Efficiency", fontsize=12)
    ax2.set_title("Parallel Efficiency", fontsize=14)
    ax2.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1.1)

    plt.tight_layout()
    path = os.path.join(outdir, "exp32_fig_scaling_efficiency.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_comm_decomposition(results, outdir="."):
    """Plot communication decomposition (compute/sync/comm) by profile and nodes."""
    fig, ax = plt.subplots(figsize=(10, 6))

    profiles = ["local", "10gbe", "ib100g"]
    colors = {"compute_frac": "#2196F3", "sync_frac": "#FF9800", "comm_frac": "#4CAF50"}

    # Group results
    groups = {}
    for d in results:
        if "timing_decomposition" not in d:
            continue
        key = (d.get("profile", "local"), d.get("n_nodes", 1))
        if key not in groups:
            groups[key] = []
        groups[key].append(d["timing_decomposition"])

    # Plot stacked bars
    x_labels = []
    compute_vals = []
    sync_vals = []
    comm_vals = []

    for profile in profiles:
        for n_nodes in sorted(set(k[1] for k in groups if k[0] == profile)):
            key = (profile, n_nodes)
            if key in groups and groups[key]:
                decomp = groups[key][0]  # Take first if multiple
                x_labels.append(f"{profile}\n{n_nodes}N")
                compute_vals.append(decomp.get("compute_frac", 0))
                sync_vals.append(decomp.get("sync_frac", 0))
                comm_vals.append(decomp.get("comm_frac", 0))

    if not x_labels:
        print("No decomposition data found, skipping plot.")
        return

    x = np.arange(len(x_labels))
    width = 0.6

    ax.bar(x, compute_vals, width, label='Compute', color=colors["compute_frac"])
    ax.bar(x, sync_vals, width, bottom=compute_vals, label='Sync Wait', color=colors["sync_frac"])
    ax.bar(x, comm_vals, width, bottom=np.array(compute_vals)+np.array(sync_vals),
           label='Communication', color=colors["comm_frac"])

    ax.set_xlabel("Profile / Nodes", fontsize=12)
    ax.set_ylabel("Fraction of Wall Time", fontsize=12)
    ax.set_title("Communication Decomposition", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=9)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    path = os.path.join(outdir, "exp32_fig_comm_decomposition.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_budget_network_interaction(results, outdir="."):
    """Plot quality as heatmap: budget × network profile."""
    fig, ax = plt.subplots(figsize=(8, 6))

    profiles = ["local", "10gbe", "ib100g"]
    budgets = [256, 512, 768]

    # Build matrix
    matrix = np.full((len(profiles), len(budgets)), np.nan)
    for d in results:
        prof = d.get("profile", "local")
        bud = d.get("budget", 256)
        if prof in profiles and bud in budgets:
            pi = profiles.index(prof)
            bi = budgets.index(bud)
            matrix[pi, bi] = d["eval_single_coder"]["pass_rate"]

    im = ax.imshow(matrix, cmap='YlOrRd', aspect='auto', vmin=30, vmax=80)
    ax.set_xticks(range(len(budgets)))
    ax.set_xticklabels([f"B={b}" for b in budgets])
    ax.set_yticks(range(len(profiles)))
    ax.set_yticklabels(profiles)
    ax.set_title("Quality (SC%) by Budget × Network Profile", fontsize=14)

    # Annotate cells
    for i in range(len(profiles)):
        for j in range(len(budgets)):
            if not np.isnan(matrix[i, j]):
                ax.text(j, i, f"{matrix[i,j]:.1f}%", ha='center', va='center',
                        fontsize=12, fontweight='bold')

    plt.colorbar(im, label="SC%")
    plt.tight_layout()
    path = os.path.join(outdir, "exp32_fig_budget_network.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_tail_latency(results, outdir="."):
    """Plot tail latency CDF for each profile."""
    fig, ax = plt.subplots(figsize=(8, 6))

    profiles = ["local", "10gbe", "ib100g"]
    colors = {"local": "#2196F3", "10gbe": "#FF9800", "ib100g": "#4CAF50"}

    for profile in profiles:
        # Collect per-task comm times
        comm_times = []
        for d in results:
            if d.get("profile") != profile:
                continue
            if "per_task_comm" in d:
                for t in d["per_task_comm"]:
                    comm_times.append(t.get("comm_time_s", 0))

        if not comm_times:
            continue

        comm_times.sort()
        cdf = np.arange(1, len(comm_times) + 1) / len(comm_times)

        ax.plot(np.array(comm_times) * 1e6, cdf, color=colors[profile],
                label=f"{profile} (P50={np.percentile(comm_times,50)*1e6:.1f}us, "
                      f"P95={np.percentile(comm_times,95)*1e6:.1f}us)",
                linewidth=2)

    ax.set_xlabel("Communication Time (us)", fontsize=12)
    ax.set_ylabel("CDF", fontsize=12)
    ax.set_title("Tail Latency: Per-Agent Communication Cost", fontsize=14)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)

    plt.tight_layout()
    path = os.path.join(outdir, "exp32_fig_tail_latency.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def print_summary_table(results):
    """Print summary table of all results."""
    print(f"\n{'='*80}")
    print("Exp 32 Summary")
    print(f"{'='*80}")
    print(f"{'Profile':<10} {'Nodes':<7} {'Budget':<7} {'SC%':<7} {'MV%':<7} {'Bo4%':<7} "
          f"{'Wall(s)':<8} {'Comp%':<7} {'Sync%':<7} {'Comm%':<7}")
    print("-" * 80)

    for d in sorted(results, key=lambda x: (x.get("profile",""), x.get("n_nodes",1), x.get("budget",256))):
        prof = d.get("profile", "local")
        nn = d.get("n_nodes", 1)
        bud = d.get("budget", 256)
        sc = d["eval_single_coder"]["pass_rate"]
        mv = d["eval_majority_vote"]["pass_rate"]
        bo4 = d["eval_best_of_4"]["pass_rate"]
        wall = d.get("wall_time_s", 0)

        decomp = d.get("timing_decomposition", {})
        comp = f"{decomp.get('compute_frac',0):.1%}" if decomp else "N/A"
        sync = f"{decomp.get('sync_frac',0):.1%}" if decomp else "N/A"
        comm = f"{decomp.get('comm_frac',0):.1%}" if decomp else "N/A"

        print(f"{prof:<10} {nn:<7} {bud:<7} {sc:<7} {mv:<7} {bo4:<7} "
              f"{wall:<8.1f} {comp:<7} {sync:<7} {comm:<7}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default=".", help="Directory with exp32_*.json files")
    parser.add_argument("--outdir", default=".", help="Output directory for figures")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Load results
    pattern = os.path.join(args.results_dir, "exp32_*.json")
    results = load_results(pattern)

    if not results:
        print(f"No results found matching {pattern}")
        print("Run experiments first with exp32_run.sh")
        return

    print(f"Loaded {len(results)} results")

    # Print summary
    print_summary_table(results)

    # Generate figures
    plot_scaling_efficiency(results, args.outdir)
    plot_comm_decomposition(results, args.outdir)
    plot_budget_network_interaction(results, args.outdir)
    plot_tail_latency(results, args.outdir)

    print(f"\nAll figures saved to {args.outdir}/")


if __name__ == "__main__":
    main()
