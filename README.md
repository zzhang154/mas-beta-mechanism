# Per-Neighbor Budget as a Dominant Confound in Multi-Agent LLM Topology Studies

Code for the paper "Per-Neighbor Information Budget Determines Multi-Agent System Quality Under Truncation Aggregation".

## Structure

```
scripts/          # Experiment and analysis scripts
  exp29_mechanism_validation.py   # Main experiment (k-regular, budget sweep, equalized budget)
  exp33_34_35.py                  # Supplementary (round count, agent count, length-matched control)
  exp32_distributed.py            # Distributed MAS discussion
  exp32_comm_model.py             # Communication cost model
  agent_pipeline.py               # Agent discussion pipeline
  exp_utils.py                    # Shared utilities
  quality_eval.py                 # Evaluation metrics
  toposched_algorithm.py          # Topology scheduling
  topo_sched_experiment.py        # Topology experiment framework
  ctkcap_case_study.py            # CTK-cap aggregation study

  run_exp29_scheduler.sh          # GPU scheduler for exp29
  run_exp30_cliff_diag.sh         # GPU scheduler for budget cliff diagnosis
  run_exp31_cross_benchmark.sh    # GPU scheduler for cross-benchmark
  run_p0p3_p1p5_parallel.sh       # GPU scheduler for multi-seed + ErdosRenyi
  exp32_parallel.sh               # GPU scheduler for distributed experiments

  exp29_analyze.py                # Statistical analysis + figures for exp29
  exp33_35_analyze.py             # Analysis for exp33-35
  exp32_analyze.py                # Analysis for distributed experiments
  exp_cost_normalized.py          # Cost-normalized analysis
  exp_copy_rate.py                # Copy-rate proxy analysis
```

## Requirements

- Python 3.10+
- PyTorch 2.x
- vLLM 0.18.0
- transformers, datasets, networkx, numpy, scipy, matplotlib

## Usage

```bash
# Example: k-regular ablation on GSM8K
python scripts/exp29_mechanism_validation.py \
  --model Qwen7B \
  --topology KRegular \
  --k-degree 4 \
  --budget 256 \
  --dataset gsm8k \
  --n-tasks 500 \
  --seed 42

# Example: equalized per-neighbor budget
python scripts/exp29_mechanism_validation.py \
  --model Qwen7B \
  --topology KRegular \
  --k-degree 8 \
  --budget 2048 \
  --budget-per-neighbor \
  --dataset gsm8k \
  --n-tasks 500 \
  --seed 42
```

## Benchmarks

- GSM8K (grade-school math, 500-task subset)
- MATH algebra (500 tasks)
- HumanEval (164 coding tasks)
- ARC-Challenge (500 tasks)

All datasets are loaded via HuggingFace `datasets` library.
