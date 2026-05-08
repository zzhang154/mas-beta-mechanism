#!/usr/bin/env python3
"""
Copy-rate proxy analysis from verbose length data.
Since we only have exp30_Qwen7B_B4096_lengths.json, we compute proxy metrics:
- answer_inclusion_rate: fraction of R3 outputs that include an answer (#### present)
- answer_position_shift: how far #### moves in R3 vs R2
- length_ratio: R3 output length / R2 output length (budget effect)
"""

import json, glob, os, sys
import numpy as np
import matplotlib.pyplot as plt

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

def load_lengths():
    """Load all available verbose length files."""
    files = glob.glob(os.path.join(DATA_DIR, "exp30_*_lengths.json"))
    data = {}
    for f in files:
        with open(f) as fh:
            records = json.load(fh)
        # Extract experiment info from filename
        basename = os.path.basename(f).replace("_lengths.json", "")
        data[basename] = records
    return data

def load_results():
    """Load all exp30 result JSONs + exp29 baselines for B=256/512/768."""
    results = {}
    for pattern in ["exp30_*.json", "exp29_*.json"]:
        for f in glob.glob(os.path.join(DATA_DIR, pattern)):
            if "_lengths" in f:
                continue
            try:
                with open(f) as fh:
                    d = json.load(fh)
                # Normalize eval_single_coder
                esc = d.get('eval_single_coder', {})
                if isinstance(esc, list):
                    esc = esc[0] if esc else {}
                d['eval_single_coder'] = esc
                results[os.path.basename(f)] = d
            except:
                pass
    return results

def analyze_length_data(name, records):
    """Compute proxy copy-rate metrics from verbose length data."""
    if not records:
        return None

    # Separate R2 and R3 records
    r2_records = [r for r in records if r.get('role', '').startswith('R2') or r.get('wf_id', -1) >= 0]
    r3_records = [r for r in records if r.get('role', '').startswith('R3') or r.get('role', '').startswith('Critic')]

    # Actually the records have 'role' field indicating agent role, not round.
    # The round structure is: all 8000 entries are for all agents × all tasks in R2/R3
    # Let's analyze by includes_answer field instead

    total = len(records)
    includes_answer = sum(1 for r in records if r.get('includes_answer', False))
    has_hash = sum(1 for r in records if r.get('hash_position') is not None)

    output_lens = [r['output_len'] for r in records]
    hash_positions = [r['hash_position'] for r in records if r.get('hash_position') is not None]

    return {
        'name': name,
        'total_records': total,
        'includes_answer_count': includes_answer,
        'includes_answer_rate': includes_answer / total * 100 if total > 0 else 0,
        'has_hash_count': has_hash,
        'has_hash_rate': has_hash / total * 100 if total > 0 else 0,
        'mean_output_len': np.mean(output_lens),
        'median_output_len': np.median(output_lens),
        'mean_hash_pos': np.mean(hash_positions) if hash_positions else 0,
        'median_hash_pos': np.median(hash_positions) if hash_positions else 0,
    }

def main():
    print("Loading length data...")
    length_data = load_lengths()
    print(f"  Found {len(length_data)} verbose length files")

    print("Loading results...")
    results = load_results()
    print(f"  Found {len(results)} result files")

    # Analyze each length file
    print("\n" + "="*80)
    print("VERBOSE LENGTH ANALYSIS (Proxy Copy-Rate Metrics)")
    print("="*80)

    all_metrics = []
    for name, records in length_data.items():
        metrics = analyze_length_data(name, records)
        if metrics:
            all_metrics.append(metrics)
            print(f"\n--- {name} ---")
            print(f"  Total records:        {metrics['total_records']}")
            print(f"  Includes answer:      {metrics['includes_answer_count']} ({metrics['includes_answer_rate']:.1f}%)")
            print(f"  Has #### marker:      {metrics['has_hash_count']} ({metrics['has_hash_rate']:.1f}%)")
            print(f"  Mean output length:   {metrics['mean_output_len']:.0f} chars")
            print(f"  Mean #### position:   {metrics['mean_hash_pos']:.0f} chars")

    # Now compute the KEY metric from result files:
    # For B=768 strip vs normal, the quality difference IS the copy-rate proxy
    print("\n" + "="*80)
    print("ANSWER CONTAGION PROXY FROM STRIP-ANSWER EXPERIMENTS")
    print("(Quality recovery when answers are stripped = contagion rate)")
    print("="*80)

    # Group results by model and budget
    from collections import defaultdict
    grouped = defaultdict(list)
    for fname, d in results.items():
        model = d.get('model', '?')
        budget = d.get('budget', 0)
        strip = '_strip' in fname or d.get('strip_answer', False) or d.get('contagion_mode') == 'strip'
        key = (model, budget)
        grouped[key].append({
            'fname': fname,
            'strip': strip,
            'quality': d['eval_single_coder']['pass_rate'],
            'wall_time': d.get('wall_time_s', 0),
        })

    print(f"\n{'Model':10s} | {'Budget':>6s} | {'Normal%':>7s} | {'Strip%':>7s} | {'Delta':>6s} | {'Contagion Rate':>15s}")
    print("-" * 70)

    for (model, budget), runs in sorted(grouped.items()):
        normal_q = [r['quality'] for r in runs if not r['strip']]
        strip_q = [r['quality'] for r in runs if r['strip']]
        if normal_q and strip_q:
            nq = np.mean(normal_q)
            sq = np.mean(strip_q)
            delta = sq - nq
            contagion_rate = delta / nq * 100 if nq > 0 else 0
            print(f"{model:10s} | B={budget:4d} | {nq:7.1f} | {sq:7.1f} | {delta:+5.1f} | {contagion_rate:12.1f}%")
        elif normal_q:
            nq = np.mean(normal_q)
            print(f"{model:10s} | B={budget:4d} | {nq:7.1f} | {'N/A':>7s} | {'N/A':>6s} | {'N/A':>15s}")

    # Generate bar chart
    fig, ax = plt.subplots(figsize=(10, 6))

    # Collect data for bar chart
    bar_data = []
    for (model, budget), runs in sorted(grouped.items()):
        normal_q = [r['quality'] for r in runs if not r['strip']]
        strip_q = [r['quality'] for r in runs if r['strip']]
        if normal_q and strip_q:
            bar_data.append({
                'label': f'{model}\nB={budget}',
                'normal': np.mean(normal_q),
                'strip': np.mean(strip_q),
                'delta': np.mean(strip_q) - np.mean(normal_q),
            })

    if bar_data:
        x = np.arange(len(bar_data))
        width = 0.35
        bars1 = ax.bar(x - width/2, [d['normal'] for d in bar_data], width, label='Normal', color='#4C72B0')
        bars2 = ax.bar(x + width/2, [d['strip'] for d in bar_data], width, label='Strip-Answer', color='#DD8452')

        # Add delta annotations
        for i, d in enumerate(bar_data):
            ax.annotate(f'+{d["delta"]:.1f}pp',
                       xy=(i, max(d['normal'], d['strip']) + 1),
                       ha='center', fontsize=9, fontweight='bold', color='#C44E52')

        ax.set_ylabel('Pass Rate (%)')
        ax.set_title('Answer Contagion Effect: Strip-Answer Recovery\n(Proxy Copy Rate = ΔQ / Q_normal)')
        ax.set_xticks(x)
        ax.set_xticklabels([d['label'] for d in bar_data])
        ax.legend()
        ax.set_ylim(0, max(max(d['normal'], d['strip']) for d in bar_data) + 10)
        plt.tight_layout()

        out_path = os.path.join(DATA_DIR, 'exp_copy_rate_fig1.png')
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        print(f"\nSaved {out_path}")
        plt.close()
    else:
        print("\nNo paired normal/strip data for bar chart")

    print("\n" + "="*80)
    print("NOTE: Direct copy-rate analysis requires verbose output text,")
    print("which is only available for B=4096. The strip-answer quality")
    print("recovery (ΔQ) is used as the primary contagion proxy.")
    print("="*80)

if __name__ == "__main__":
    main()
