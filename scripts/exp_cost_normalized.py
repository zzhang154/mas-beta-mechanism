#!/usr/bin/env python3
"""
exp_cost_normalized.py
Compute cost-normalized metrics for the AgentSys paper.
Loads exp29, exp30, exp33 result JSONs and produces 4 publication-quality figures
plus a summary table.
"""

import json
import glob
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

BASEDIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# 1. Load all result JSONs
# ---------------------------------------------------------------------------

def load_records():
    patterns = [
        os.path.join(BASEDIR, "exp29_*.json"),
        os.path.join(BASEDIR, "exp30_*.json"),
        os.path.join(BASEDIR, "exp33_*.json"),
    ]
    files = []
    for pat in patterns:
        files.extend(glob.glob(pat))
    files = sorted(set(files))

    records = []
    for fpath in files:
        # Skip non-standard files (e.g. _lengths.json)
        basename = os.path.basename(fpath)
        if "_lengths" in basename:
            continue

        with open(fpath) as fh:
            d = json.load(fh)

        # Filter: only contagion_mode=="none" or absent
        cm = d.get("contagion_mode", "none")
        if cm is not None and cm != "none":
            continue

        # Skip strip-answer runs (separate analysis)
        if d.get("strip_answer", False):
            continue

        # Skip random contagion variant
        if "random" in basename:
            continue
        if "strip-pad" in basename:
            continue

        # Also skip duplicate B4096 v1 (keep v2)
        if "B4096_gpu0.json" in basename and "v2" not in basename:
            continue

        rec = {
            "file": basename,
            "model": d["model"],
            "topology": d.get("topology", ""),
            "topology_label": d.get("topology_label", d.get("topology", "")),
            "k_degree": d.get("k_degree", 1),
            "budget": d["budget"],
            "budget_per_neighbor": d.get("budget_per_neighbor", False),
            "effective_budget": d.get("effective_budget", d["budget"]),
            "per_neighbor_budget": d.get("per_neighbor_budget", d["budget"]),
            "n_agents": d.get("n_agents", 16),
            "n_rounds": d.get("n_rounds", 3),
            "n_tasks": d.get("n_tasks", 500),
            "wall_time_s": d.get("wall_time_s", 0),
            "quality": d["eval_single_coder"]["pass_rate"],
        }
        # Derived metrics
        rec["gpu_seconds"] = rec["wall_time_s"]
        rec["throughput_wf_min"] = rec["n_tasks"] / max(rec["wall_time_s"], 1e-6) * 60
        rec["B_over_k"] = rec["per_neighbor_budget"]
        rec["total_comm_cost"] = rec["effective_budget"]

        records.append(rec)

    print(f"Loaded {len(records)} records from {len(files)} files")
    return records


# ---------------------------------------------------------------------------
# 2. Color / marker maps
# ---------------------------------------------------------------------------

TOPO_COLORS = {
    "Ring": "#1f77b4",
    "KRegular-k1": "#aec7e8",
    "KRegular-k2": "#98df8a",
    "KRegular-k4": "#2ca02c",
    "KRegular-k8": "#ff7f0e",
    "KRegular-k15": "#d62728",
    "Mesh": "#9467bd",
    "ErdosRenyi-avgk4.6": "#8c564b",
}

TOPO_MARKERS = {
    "Ring": "o",
    "KRegular-k1": "v",
    "KRegular-k2": "^",
    "KRegular-k4": "s",
    "KRegular-k8": "D",
    "KRegular-k15": "P",
    "Mesh": "*",
    "ErdosRenyi-avgk4.6": "X",
}

def get_color(topo_label):
    return TOPO_COLORS.get(topo_label, "#888888")

def get_marker(topo_label):
    return TOPO_MARKERS.get(topo_label, "o")


# ---------------------------------------------------------------------------
# 3. Figure 1: Quality vs GPU-seconds scatter
# ---------------------------------------------------------------------------

def fig1_quality_vs_gpuseconds(records, outdir):
    fig, ax = plt.subplots(figsize=(8, 5))

    # Separate equalized (per-neighbor budget) runs for star markers
    equalized = [r for r in records if r["budget_per_neighbor"]]
    normal = [r for r in records if not r["budget_per_neighbor"]]

    for r in normal:
        ax.scatter(
            r["gpu_seconds"],
            r["quality"],
            c=get_color(r["topology_label"]),
            marker=get_marker(r["topology_label"]),
            s=60,
            alpha=0.8,
            edgecolors="white",
            linewidths=0.5,
            label=r["topology_label"],
        )

    for r in equalized:
        ax.scatter(
            r["gpu_seconds"],
            r["quality"],
            c=get_color(r["topology_label"]),
            marker="*",
            s=200,
            alpha=0.9,
            edgecolors="black",
            linewidths=0.8,
            label=r["topology_label"] + " (equalized B/k)",
        )

    # Deduplicate legend
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(),
              fontsize=7, loc="lower left", ncol=2, framealpha=0.9)

    ax.set_xlabel("GPU-seconds (wall time)", fontsize=11)
    ax.set_ylabel("Quality (pass@1, %)", fontsize=11)
    ax.set_title("Quality vs Compute Cost", fontsize=13)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(outdir, "exp_cost_fig1_quality_vs_gpuseconds.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# 4. Figure 2: Quality vs Total Budget (log scale)
# ---------------------------------------------------------------------------

def fig2_quality_vs_total_budget(records, outdir):
    fig, ax = plt.subplots(figsize=(8, 5))

    models = sorted(set(r["model"] for r in records))

    for model in models:
        model_recs = [r for r in records if r["model"] == model]
        for r in model_recs:
            ax.scatter(
                r["effective_budget"],
                r["quality"],
                c=get_color(r["topology_label"]),
                marker=get_marker(r["topology_label"]),
                s=60,
                alpha=0.8,
                edgecolors="white",
                linewidths=0.5,
                label=r["topology_label"],
            )

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(),
              fontsize=7, loc="best", ncol=2, framealpha=0.9)

    ax.set_xscale("log")
    ax.set_xlabel("Effective Budget (total tokens per agent)", fontsize=11)
    ax.set_ylabel("Quality (pass@1, %)", fontsize=11)
    ax.set_title("Quality vs Total Communication Budget", fontsize=13)
    ax.grid(True, alpha=0.3, which="both")

    # Add vertical band for "cliff zone"
    ax.axvspan(600, 900, alpha=0.08, color="red", label="Budget cliff zone")

    plt.tight_layout()
    path = os.path.join(outdir, "exp_cost_fig2_quality_vs_total_budget.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# 5. Figure 3: Equalized cost bars (Llama8B)
# ---------------------------------------------------------------------------

def fig3_equalized_cost_bars(records, outdir):
    # Collect equalized Llama8B records (budget_per_neighbor=True)
    eq = [r for r in records
          if r["model"] == "Llama8B" and r["budget_per_neighbor"]]

    # Ring baseline: use Ring B=256 if available, otherwise KRegular-k1 (=Ring topology)
    ring_base = [r for r in records
                 if r["model"] == "Llama8B"
                 and r["topology_label"] == "Ring"
                 and r["budget"] == 256
                 and not r["budget_per_neighbor"]]
    if not ring_base:
        # Fallback: KRegular-k1 is structurally identical to Ring (k=1)
        ring_base = [r for r in records
                     if r["model"] == "Llama8B"
                     and r["topology_label"] == "KRegular-k1"
                     and r["budget"] == 256
                     and not r["budget_per_neighbor"]]

    conditions = []
    seen_labels = set()

    for r in ring_base:
        lbl = "Ring B=256\n(B/k=256, total=256)"
        if lbl not in seen_labels:
            conditions.append((lbl, r["quality"], r["gpu_seconds"], r["effective_budget"], r["per_neighbor_budget"]))
            seen_labels.add(lbl)

    for r in sorted(eq, key=lambda x: x["effective_budget"]):
        topo = r["topology_label"]
        total_b = r["effective_budget"]
        bpk = r["per_neighbor_budget"]
        lbl = f"{topo}\n(B/k={bpk}, total={total_b})"
        if lbl not in seen_labels:
            conditions.append((lbl, r["quality"], r["gpu_seconds"], total_b, bpk))
            seen_labels.add(lbl)

    if not conditions:
        print("  [WARN] No equalized Llama8B conditions found for fig3")
        return

    labels = [c[0] for c in conditions]
    qualities = [c[1] for c in conditions]
    gpu_secs = [c[2] for c in conditions]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))

    x = np.arange(len(labels))
    bar_width = 0.55
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"][:len(labels)]

    # Left panel: Quality
    bars1 = ax1.bar(x, qualities, bar_width, color=colors, edgecolor="white", linewidth=0.5)
    ax1.set_ylabel("Quality (pass@1, %)", fontsize=11)
    ax1.set_title("Quality", fontsize=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8, ha="center")
    ax1.set_ylim(0, max(qualities) * 1.2)
    for bar, val in zip(bars1, qualities):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 f"{val:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)

    # Right panel: GPU-seconds
    bars2 = ax2.bar(x, gpu_secs, bar_width, color=colors, edgecolor="white", linewidth=0.5)
    ax2.set_ylabel("GPU-seconds", fontsize=11)
    ax2.set_title("Compute Cost", fontsize=12)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8, ha="center")
    ax2.set_ylim(0, max(gpu_secs) * 1.2)
    for bar, val in zip(bars2, gpu_secs):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
                 f"{val:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle("Same B/k=256, Different Total Cost (Llama-8B)", fontsize=13, y=1.02)
    plt.tight_layout()
    path = os.path.join(outdir, "exp_cost_fig3_equalized_cost_bars.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# 6. Figure 4: Throughput vs B/k scatter (sized by quality)
# ---------------------------------------------------------------------------

def fig4_throughput_vs_bpk(records, outdir):
    fig, ax = plt.subplots(figsize=(8, 5))

    models = sorted(set(r["model"] for r in records))
    model_markers = {"Llama1B": "v", "Llama3B": "^", "Llama8B": "s", "Qwen7B": "o"}
    model_colors_map = {"Llama1B": "#7f7f7f", "Llama3B": "#bcbd22", "Llama8B": "#ff7f0e", "Qwen7B": "#1f77b4"}

    for model in models:
        model_recs = [r for r in records if r["model"] == model]
        bpk_vals = [r["B_over_k"] for r in model_recs]
        thr_vals = [r["throughput_wf_min"] for r in model_recs]
        q_vals = [r["quality"] for r in model_recs]
        sizes = [max(20, q * 3) for q in q_vals]

        ax.scatter(
            bpk_vals,
            thr_vals,
            c=model_colors_map.get(model, "#888888"),
            marker=model_markers.get(model, "o"),
            s=sizes,
            alpha=0.7,
            edgecolors="white",
            linewidths=0.5,
            label=model,
        )

    ax.set_xlabel("Per-Neighbor Budget (B/k, tokens)", fontsize=11)
    ax.set_ylabel("Throughput (workflows/min)", fontsize=11)
    ax.set_title("Throughput vs Per-Neighbor Budget (marker size ~ quality)", fontsize=12)
    ax.set_xscale("log")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(fontsize=9)

    plt.tight_layout()
    path = os.path.join(outdir, "exp_cost_fig4_throughput_vs_bpk.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# 7. Summary table
# ---------------------------------------------------------------------------

def print_summary_table(records):
    print("\n" + "=" * 120)
    print(f"{'Model':<10} {'TopoLabel':<18} {'B':>5} {'B/k':>6} {'total_B':>8} "
          f"{'Quality%':>9} {'GPU-s':>9} {'Qual/GPU-s':>11} {'Thr(wf/min)':>12}")
    print("-" * 120)

    # Sort by model, then quality descending
    for rec in sorted(records, key=lambda r: (r["model"], -r["quality"])):
        q_per_gpu = rec["quality"] / max(rec["gpu_seconds"], 1e-6)
        print(f"{rec['model']:<10} {rec['topology_label']:<18} {rec['budget']:>5} "
              f"{rec['B_over_k']:>6} {rec['total_comm_cost']:>8} "
              f"{rec['quality']:>8.1f}% {rec['gpu_seconds']:>9.1f} "
              f"{q_per_gpu:>11.5f} {rec['throughput_wf_min']:>12.2f}")

    print("=" * 120)

    # Highlight key comparison
    print("\n--- Key Comparison: Llama8B Equalized B/k=256 ---")
    llama8_eq = [r for r in records
                 if r["model"] == "Llama8B"
                 and r["budget_per_neighbor"]
                 and r["per_neighbor_budget"] == 256]
    llama8_ring = [r for r in records
                   if r["model"] == "Llama8B"
                   and r["topology_label"] == "Ring"
                   and r["budget"] == 256
                   and not r["budget_per_neighbor"]]
    if not llama8_ring:
        # Fallback: KRegular-k1 is structurally identical to Ring (k=1)
        llama8_ring = [r for r in records
                       if r["model"] == "Llama8B"
                       and r["topology_label"] == "KRegular-k1"
                       and r["budget"] == 256
                       and not r["budget_per_neighbor"]]

    if llama8_ring:
        r = llama8_ring[0]
        print(f"  Ring B=256:            B/k={r['B_over_k']}, total={r['total_comm_cost']}, "
              f"quality={r['quality']:.1f}%, gpu_s={r['gpu_seconds']:.0f}")
    for r in sorted(llama8_eq, key=lambda x: x["effective_budget"]):
        print(f"  {r['topology_label']:<16} B/k={r['B_over_k']}, total={r['total_comm_cost']}, "
              f"quality={r['quality']:.1f}%, gpu_s={r['gpu_seconds']:.0f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    records = load_records()

    if not records:
        print("ERROR: No records loaded.")
        sys.exit(1)

    outdir = BASEDIR

    print("\nGenerating figures...")
    fig1_quality_vs_gpuseconds(records, outdir)
    fig2_quality_vs_total_budget(records, outdir)
    fig3_equalized_cost_bars(records, outdir)
    fig4_throughput_vs_bpk(records, outdir)

    print_summary_table(records)

    print("\nDone.")


if __name__ == "__main__":
    main()
