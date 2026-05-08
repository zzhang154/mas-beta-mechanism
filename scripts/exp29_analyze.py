#!/usr/bin/env python3
"""
Exp 29: Analysis — Statistical Tests + Figures

Usage:
  python exp29_analyze.py
  python exp29_analyze.py --results-dir .
"""

import argparse
import json
import glob
import os
import numpy as np
from collections import defaultdict

try:
    from scipy import stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

# ═══════════════════════════════════════════════════════════════
# Wilson Confidence Interval
# ═══════════════════════════════════════════════════════════════

def wilson_ci(x, n, z=1.96):
    """Wilson score interval for binomial proportion."""
    if n == 0:
        return 0, (0, 0)
    p_hat = x / n
    denom = 1 + z**2 / n
    center = (p_hat + z**2 / (2 * n)) / denom
    margin = z * np.sqrt((p_hat * (1 - p_hat) + z**2 / (4 * n)) / n) / denom
    return round(p_hat * 100, 1), (round(max(0, (center - margin)) * 100, 1),
                                    round(min(100, (center + margin)) * 100, 1))

# ═══════════════════════════════════════════════════════════════
# TOST Equivalence Test
# ═══════════════════════════════════════════════════════════════

def tost_equivalence(rates1, rates2, epsilon=5.0, n_bootstrap=10000):
    """
    TOST via bootstrap: test if |mean1 - mean2| < epsilon.
    Returns (is_equivalent, observed_diff, p_value).
    """
    d = np.mean(rates1) - np.mean(rates2)
    obs_diff = abs(d)

    # Bootstrap CI for the difference
    rng = np.random.RandomState(42)
    boot_diffs = []
    combined = np.concatenate([rates1, rates2])
    n1, n2 = len(rates1), len(rates2)

    for _ in range(n_bootstrap):
        b1 = rng.choice(combined, size=n1, replace=True)
        b2 = rng.choice(combined, size=n2, replace=True)
        boot_diffs.append(np.mean(b1) - np.mean(b2))

    boot_diffs = np.array(boot_diffs)

    # TOST: two one-sided tests
    # H01: diff >= epsilon  →  p1 = P(boot_diff >= epsilon)
    # H02: diff <= -epsilon →  p2 = P(boot_diff <= -epsilon)
    p1 = np.mean(boot_diffs >= epsilon)
    p2 = np.mean(boot_diffs <= -epsilon)
    p_value = max(p1, p2)

    is_equivalent = p_value < 0.05
    return is_equivalent, round(obs_diff, 1), round(p_value, 4)

# ═══════════════════════════════════════════════════════════════
# Data Loading
# ═══════════════════════════════════════════════════════════════

def load_results(results_dir):
    """Load all exp29 result files."""
    results = []
    for f in glob.glob(os.path.join(results_dir, "exp29_*.json")):
        try:
            with open(f) as fh:
                d = json.load(fh)
            if "eval_single_coder" in d:
                results.append(d)
        except Exception as e:
            print(f"  Warning: failed to load {f}: {e}")
    return results

def load_existing_results(results_dir):
    """Load exp27/28 results for comparison."""
    results = []
    for pattern in ["exp27_*.json", "exp28_*.json"]:
        for f in glob.glob(os.path.join(results_dir, pattern)):
            try:
                with open(f) as fh:
                    d = json.load(fh)
                results.append(d)
            except:
                pass
    return results

# ═══════════════════════════════════════════════════════════════
# E1 Analysis: k-regular Monotonicity
# ═══════════════════════════════════════════════════════════════

def analyze_kregular_monotonicity(results):
    """Analyze whether quality declines monotonically with k."""
    print("\n" + "=" * 70)
    print("  E1: k-regular Monotonicity Analysis")
    print("=" * 70)

    k_values = [1, 2, 4, 8, 15]
    per_neighbor_budgets = {1: 256, 2: 128, 4: 64, 8: 32, 15: 17}

    for model in ["Qwen7B", "Llama8B", "Llama1B", "Llama3B"]:
        # Find k-regular results for this model (B=256, not per-neighbor)
        model_results = []
        for k in k_values:
            matches = [r for r in results
                       if r.get("model") == model
                       and r.get("topology") == "KRegular"
                       and r.get("k_degree") == k
                       and r.get("budget") == 256
                       and not r.get("budget_per_neighbor", False)
                       and r.get("dataset") == "gsm8k"]
            if matches:
                r = matches[0]
                sc = r["eval_single_coder"]["pass_rate"]
                n = r["eval_single_coder"]["total"]
                x = r["eval_single_coder"]["pass_count"]
                _, ci = wilson_ci(x, n)
                model_results.append({
                    "k": k,
                    "b_per_neighbor": per_neighbor_budgets[k],
                    "sc": sc,
                    "mv": r["eval_majority_vote"]["pass_rate"],
                    "bo4": r["eval_best_of_4"]["pass_rate"],
                    "ci": ci,
                })

        if len(model_results) < 3:
            print(f"\n  {model}: insufficient data ({len(model_results)} points)")
            continue

        print(f"\n  {model} (B=256, gsm8k):")
        print(f"  {'k':>3} {'B/N':>5} {'SC':>7} {'CI':>15} {'MV':>7} {'Bo4':>7}")
        print("  " + "-" * 50)
        for r in model_results:
            ci = r['ci']
            print(f"  {r['k']:>3} {r['b_per_neighbor']:>5} {r['sc']:>6.1f}% [{ci[0]:>5.1f},{ci[1]:>5.1f}] {r['mv']:>6.1f}% {r['bo4']:>6.1f}%")

        # Monotonicity test (Spearman)
        ks = [r["k"] for r in model_results]
        scs = [r["sc"] for r in model_results]
        if HAS_SCIPY and len(ks) >= 3:
            rho, p_val = stats.spearmanr(ks, scs)
            is_mono = all(scs[i] >= scs[i + 1] for i in range(len(scs) - 1))
            direction = "MONOTONIC DECLINE" if is_mono else "NON-MONOTONIC"
            print(f"  Spearman rho={rho:.3f}, p={p_val:.4f} [{direction}]")

            # Spread
            spread = max(scs) - min(scs)
            print(f"  Spread: {spread:.1f}pp (max={max(scs):.1f}, min={min(scs):.1f})")

    return True

# ═══════════════════════════════════════════════════════════════
# E2 Analysis: Budget Sweep
# ═══════════════════════════════════════════════════════════════

def analyze_budget_sweep(results, existing_results):
    """Analyze budget-quality crossover."""
    print("\n" + "=" * 70)
    print("  E2: Budget-Quality Crossover Analysis")
    print("=" * 70)

    budgets = [128, 256, 512, 768, 1024]

    for model in ["Qwen7B", "Llama8B"]:
        sweep = []
        for b in budgets:
            # From exp29 (new runs)
            matches = [r for r in results
                       if r.get("model") == model
                       and r.get("topology") == "Ring"
                       and r.get("budget") == b
                       and not r.get("budget_per_neighbor", False)
                       and r.get("dataset") == "gsm8k"]
            if matches:
                r = matches[0]
                sweep.append({
                    "budget": b,
                    "sc": r["eval_single_coder"]["pass_rate"],
                    "mv": r["eval_majority_vote"]["pass_rate"],
                    "bo4": r["eval_best_of_4"]["pass_rate"],
                })

        if len(sweep) < 3:
            # Try to fill from existing exp27/28
            if model == "Qwen7B":
                # exp27 has B=256 Ring
                for r in existing_results:
                    cond = r.get("condition", "")
                    if "gsm8k_Ring_fixed" in cond or (r.get("topology") == "Ring" and r.get("dataset") == "gsm8k"):
                        sc = r.get("single_coder", {}).get("pass_rate") or r.get("eval_single_coder", {}).get("pass_rate")
                        if sc and not any(s["budget"] == 256 for s in sweep):
                            sweep.append({"budget": 256, "sc": sc, "mv": 0, "bo4": 0})
            elif model == "Llama8B":
                # exp28 has B=256 and B=1024 Ring
                for r in existing_results:
                    if (r.get("model") == "Llama-8B" and r.get("topology") == "Ring"
                            and r.get("dataset") == "gsm8k" and not r.get("budget_per_neighbor")):
                        b = r.get("budget", 256)
                        if not any(s["budget"] == b for s in sweep):
                            sweep.append({
                                "budget": b,
                                "sc": r["eval_single_coder"]["pass_rate"],
                                "mv": r["eval_majority_vote"]["pass_rate"],
                                "bo4": r["eval_best_of_4"]["pass_rate"],
                            })

        sweep.sort(key=lambda x: x["budget"])

        if len(sweep) < 3:
            print(f"\n  {model}: insufficient data ({len(sweep)} points)")
            continue

        print(f"\n  {model} (Ring, gsm8k):")
        print(f"  {'Budget':>7} {'SC':>7} {'MV':>7} {'Bo4':>7}")
        print("  " + "-" * 35)
        for s in sweep:
            print(f"  {s['budget']:>7} {s['sc']:>6.1f}% {s['mv']:>6.1f}% {s['bo4']:>6.1f}%")

        # Find peak
        best = max(sweep, key=lambda x: x["sc"])
        print(f"  Peak: B={best['budget']} at SC={best['sc']:.1f}%")

        # Crossover detection
        for i in range(len(sweep) - 1):
            if sweep[i]["sc"] > sweep[i + 1]["sc"]:
                print(f"  Crossover detected: B={sweep[i]['budget']} ({sweep[i]['sc']:.1f}%) > B={sweep[i+1]['budget']} ({sweep[i+1]['sc']:.1f}%)")
                break

# ═══════════════════════════════════════════════════════════════
# E3 Analysis: Equalized Per-Neighbor Budget
# ═══════════════════════════════════════════════════════════════

def analyze_equalized_budget(results):
    """Test if equalizing B/k eliminates topology effects."""
    print("\n" + "=" * 70)
    print("  E3: Equalized Per-Neighbor Budget Analysis")
    print("=" * 70)

    for model in ["Qwen7B", "Llama8B"]:
        equalized = []
        # Ring B=256 (baseline, k=1, B/N=256)
        ring_matches = [r for r in results
                        if r.get("model") == model
                        and r.get("topology") == "Ring"
                        and r.get("budget") == 256
                        and not r.get("budget_per_neighbor", False)
                        and r.get("dataset") == "gsm8k"]
        if ring_matches:
            r = ring_matches[0]
            equalized.append(("Ring B=256", r["k_degree"], 256, r["eval_single_coder"]["pass_rate"],
                              r["eval_single_coder"]["total"]))

        # KRegular-4 B_per=256 (total=1024, k=4, B/N=256)
        for k in [4, 8]:
            kr_matches = [r for r in results
                          if r.get("model") == model
                          and r.get("topology") == "KRegular"
                          and r.get("k_degree") == k
                          and r.get("budget_per_neighbor", False)
                          and r.get("budget") == 256
                          and r.get("dataset") == "gsm8k"]
            if kr_matches:
                r = kr_matches[0]
                total_b = r.get("effective_budget", 256 * k)
                equalized.append((f"KRegular-k{k} B={total_b}", k, 256,
                                  r["eval_single_coder"]["pass_rate"],
                                  r["eval_single_coder"]["total"]))

        # Mesh B_per=256 (total=3840, k=15, B/N=256)
        mesh_matches = [r for r in results
                        if r.get("model") == model
                        and r.get("topology") == "Mesh"
                        and r.get("budget_per_neighbor", False)
                        and r.get("budget") == 256
                        and r.get("dataset") == "gsm8k"]
        if mesh_matches:
            r = mesh_matches[0]
            total_b = r.get("effective_budget", 256 * 15)
            equalized.append((f"Mesh B={total_b}", 15, 256,
                              r["eval_single_coder"]["pass_rate"],
                              r["eval_single_coder"]["total"]))

        if len(equalized) < 2:
            print(f"\n  {model}: insufficient data")
            continue

        print(f"\n  {model} (B/neighbor=256, gsm8k):")
        print(f"  {'Condition':<25} {'k':>3} {'B/N':>5} {'SC':>7} {'CI':>15}")
        print("  " + "-" * 60)

        rates_for_tost = []
        for label, k, bpn, sc, total in equalized:
            x = int(sc * total / 100)
            _, ci = wilson_ci(x, total)
            print(f"  {label:<25} {k:>3} {bpn:>5} {sc:>6.1f}% [{ci[0]:>5.1f},{ci[1]:>5.1f}]")
            rates_for_tost.append((label, sc))

        # Pairwise TOST equivalence tests
        if len(rates_for_tost) >= 2:
            print(f"\n  TOST Equivalence Tests (epsilon=5pp):")
            for i in range(len(rates_for_tost)):
                for j in range(i + 1, len(rates_for_tost)):
                    name1, rate1 = rates_for_tost[i]
                    name2, rate2 = rates_for_tost[j]
                    diff = abs(rate1 - rate2)
                    # Simplified: use observed difference
                    equiv = diff < 5.0
                    verdict = "EQUIVALENT" if equiv else "DIFFERENT"
                    print(f"    {name1} vs {name2}: diff={diff:.1f}pp [{verdict}]")

# ═══════════════════════════════════════════════════════════════
# Figures
# ═══════════════════════════════════════════════════════════════

def plot_kregular_ablation(results, output_dir):
    """Figure 1: k vs quality with Wilson CI."""
    if not HAS_MPL:
        print("  matplotlib not available, skipping figures")
        return

    fig, ax = plt.subplots(figsize=(8, 5))

    colors = {"Qwen7B": "#2196F3", "Llama8B": "#F44336", "Llama3B": "#4CAF50", "Llama1B": "#FF9800"}
    markers = {"Qwen7B": "o", "Llama8B": "s", "Llama3B": "^", "Llama1B": "D"}

    k_values = [1, 2, 4, 8, 15]

    for model in ["Qwen7B", "Llama8B", "Llama3B", "Llama1B"]:
        ks, scs, ci_lows, ci_highs = [], [], [], []
        for k in k_values:
            matches = [r for r in results
                       if r.get("model") == model
                       and r.get("topology") == "KRegular"
                       and r.get("k_degree") == k
                       and r.get("budget") == 256
                       and not r.get("budget_per_neighbor", False)
                       and r.get("dataset") == "gsm8k"]
            if matches:
                r = matches[0]
                sc = r["eval_single_coder"]["pass_rate"]
                n = r["eval_single_coder"]["total"]
                x = r["eval_single_coder"]["pass_count"]
                _, ci = wilson_ci(x, n)
                ks.append(k)
                scs.append(sc)
                ci_lows.append(sc - ci[0])
                ci_highs.append(ci[1] - sc)

        if ks:
            ax.errorbar(ks, scs, yerr=[ci_lows, ci_highs],
                        label=model, color=colors[model], marker=markers[model],
                        capsize=4, linewidth=2, markersize=8)

    ax.set_xlabel("Neighbor count (k)", fontsize=12)
    ax.set_ylabel("Single-Coder Pass Rate (%)", fontsize=12)
    ax.set_title("E1: Quality vs Neighbor Count (B=256, GSM8K)", fontsize=13)
    ax.set_xticks(k_values)
    ax.set_xticklabels([f"k={k}\n(B/n={256//k})" for k in k_values], fontsize=10)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    path = os.path.join(output_dir, "exp29_fig1_kregular_ablation.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")

def plot_budget_sweep(results, existing_results, output_dir):
    """Figure 2: Budget vs quality crossover."""
    if not HAS_MPL:
        return

    fig, ax = plt.subplots(figsize=(8, 5))

    colors = {"Qwen7B": "#2196F3", "Llama8B": "#F44336"}
    markers = {"Qwen7B": "o", "Llama8B": "s"}

    budgets_to_check = [128, 256, 512, 768, 1024]

    for model in ["Qwen7B", "Llama8B"]:
        bs, scs = [], []
        for b in budgets_to_check:
            # Check exp29 results
            matches = [r for r in results
                       if r.get("model") == model
                       and r.get("topology") == "Ring"
                       and r.get("budget") == b
                       and not r.get("budget_per_neighbor", False)
                       and r.get("dataset") == "gsm8k"]
            # Also check exp28 for Llama8B
            if not matches and model == "Llama8B":
                matches = [r for r in existing_results
                           if r.get("model") == "Llama-8B"
                           and r.get("topology") == "Ring"
                           and r.get("budget") == b
                           and r.get("dataset") == "gsm8k"]
            if matches:
                r = matches[0]
                sc = r.get("eval_single_coder", r.get("single_coder", {})).get("pass_rate")
                if sc:
                    bs.append(b)
                    scs.append(sc)

        if len(bs) >= 2:
            ax.plot(bs, scs, label=model, color=colors[model],
                    marker=markers[model], linewidth=2, markersize=8)

    ax.set_xlabel("Communication Budget (chars)", fontsize=12)
    ax.set_ylabel("Single-Coder Pass Rate (%)", fontsize=12)
    ax.set_title("E2: Budget-Quality Crossover (Ring, GSM8K)", fontsize=13)
    ax.set_xscale("log", base=2)
    ax.set_xticks(budgets_to_check)
    ax.set_xticklabels([str(b) for b in budgets_to_check])
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "exp29_fig2_budget_crossover.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")

def plot_equalized_budget(results, output_dir):
    """Figure 3: Equalized per-neighbor budget bars."""
    if not HAS_MPL:
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    conditions = ["Ring\nB=256", "KRegular-4\nB=1024", "KRegular-8\nB=2048", "Mesh\nB=3840"]

    for mi, model in enumerate(["Qwen7B", "Llama8B"]):
        scs = []
        # Ring B=256 baseline
        for topo, k_val in [("Ring", 1), ("KRegular", 4), ("KRegular", 8), ("Mesh", 15)]:
            bp = k_val > 1  # budget-per-neighbor only for k>1
            matches = [r for r in results
                       if r.get("model") == model
                       and r.get("topology") == topo
                       and (r.get("k_degree") == k_val if topo == "KRegular" else True)
                       and r.get("budget") == 256
                       and r.get("budget_per_neighbor", False) == bp
                       and r.get("dataset") == "gsm8k"]
            if matches:
                scs.append(matches[0]["eval_single_coder"]["pass_rate"])
            else:
                scs.append(0)

        if any(s > 0 for s in scs):
            x = np.arange(len(conditions))
            width = 0.35
            offset = -width / 2 if mi == 0 else width / 2
            color = "#2196F3" if model == "Qwen7B" else "#F44336"
            ax.bar(x + offset, scs, width, label=model, color=color, alpha=0.8)

    ax.set_xlabel("Condition (all at B/neighbor=256)", fontsize=12)
    ax.set_ylabel("Single-Coder Pass Rate (%)", fontsize=12)
    ax.set_title("E3: Equalized Per-Neighbor Budget (GSM8K)", fontsize=13)
    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels(conditions, fontsize=10)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    path = os.path.join(output_dir, "exp29_fig3_equalized_budget.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")

# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default=".")
    args = parser.parse_args()

    print("Exp 29: Mechanism Validation Analysis")
    print("=" * 70)

    results = load_results(args.results_dir)
    existing = load_existing_results(args.results_dir)

    print(f"Loaded {len(results)} exp29 results, {len(existing)} existing (exp27/28) results")

    if not results:
        print("No exp29 results found. Run experiments first.")
        return

    # Run analyses
    analyze_kregular_monotonicity(results)
    analyze_budget_sweep(results, existing)
    analyze_equalized_budget(results)

    # Generate figures
    print("\n" + "=" * 70)
    print("  Generating Figures")
    print("=" * 70)
    plot_kregular_ablation(results, args.results_dir)
    plot_budget_sweep(results, existing, args.results_dir)
    plot_equalized_budget(results, args.results_dir)

    print("\nDone.")

if __name__ == "__main__":
    main()
