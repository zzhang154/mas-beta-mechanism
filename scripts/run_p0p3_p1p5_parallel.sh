#!/usr/bin/env bash
# Parallel GPU scheduler for P0-3 (multi-seed Llama8B) + P1-5 (Erdos-Renyi Qwen7B)
# 12 runs total across 5 RTX 4090 GPUs
set -euo pipefail

cd "$(dirname "$0")"
LOGDIR="exp_p0p3_p1p5_logs"
mkdir -p "$LOGDIR"

SCRIPT="exp33_34_35.py"

run_exp() {
    local gpu=$1
    local label=$2
    shift 2
    echo "[$(date +%H:%M:%S)] GPU $gpu: START $label"
    python3 "$SCRIPT" --gpu-id "$gpu" "$@" > "$LOGDIR/gpu${gpu}_${label}.log" 2>&1
    local rc=$?
    if [ $rc -eq 0 ]; then
        echo "[$(date +%H:%M:%S)] GPU $gpu: DONE $label (OK)"
    else
        echo "[$(date +%H:%M:%S)] GPU $gpu: FAIL $label (rc=$rc)"
    fi
    return $rc
}

echo "=== P0-3 + P1-5 Campaign: $(date) ==="
echo "=== 12 runs across 5 GPUs ==="

# GPU 0: KRegular-4 × 3 seeds (serial)
(
    run_exp 0 "KR4_s42" --model Llama8B --topology KRegular --k-degree 4 --budget-per-neighbor --budget 256 --dataset gsm8k --seed 42 --n-tasks 500
    run_exp 0 "KR4_s43" --model Llama8B --topology KRegular --k-degree 4 --budget-per-neighbor --budget 256 --dataset gsm8k --seed 43 --n-tasks 500
    run_exp 0 "KR4_s44" --model Llama8B --topology KRegular --k-degree 4 --budget-per-neighbor --budget 256 --dataset gsm8k --seed 44 --n-tasks 500
) &
PID0=$!

# GPU 1: KRegular-8 × 3 seeds (serial)
(
    run_exp 1 "KR8_s42" --model Llama8B --topology KRegular --k-degree 8 --budget-per-neighbor --budget 256 --dataset gsm8k --seed 42 --n-tasks 500
    run_exp 1 "KR8_s43" --model Llama8B --topology KRegular --k-degree 8 --budget-per-neighbor --budget 256 --dataset gsm8k --seed 43 --n-tasks 500
    run_exp 1 "KR8_s44" --model Llama8B --topology KRegular --k-degree 8 --budget-per-neighbor --budget 256 --dataset gsm8k --seed 44 --n-tasks 500
) &
PID1=$!

# GPU 2: Mesh × 3 seeds (serial)
(
    run_exp 2 "Mesh_s42" --model Llama8B --topology Mesh --budget-per-neighbor --budget 256 --dataset gsm8k --seed 42 --n-tasks 500
    run_exp 2 "Mesh_s43" --model Llama8B --topology Mesh --budget-per-neighbor --budget 256 --dataset gsm8k --seed 43 --n-tasks 500
    run_exp 2 "Mesh_s44" --model Llama8B --topology Mesh --budget-per-neighbor --budget 256 --dataset gsm8k --seed 44 --n-tasks 500
) &
PID2=$!

# GPU 3: ErdosRenyi Qwen7B × 3 seeds (serial)
(
    run_exp 3 "ER_s42" --model Qwen7B --topology ErdosRenyi --budget 256 --dataset gsm8k --seed 42 --n-tasks 500
    run_exp 3 "ER_s43" --model Qwen7B --topology ErdosRenyi --budget 256 --dataset gsm8k --seed 43 --n-tasks 500
    run_exp 3 "ER_s44" --model Qwen7B --topology ErdosRenyi --budget 256 --dataset gsm8k --seed 44 --n-tasks 500
) &
PID3=$!

echo "GPU 4 reserved for retries"
echo "=== Waiting for all GPU jobs ==="
wait $PID0 $PID1 $PID2 $PID3 || true

echo ""
echo "=== Results Summary ==="
PASS=0; FAIL=0
for f in "$LOGDIR"/*.log; do
    if grep -q "pass_rate" "$f" 2>/dev/null; then
        PASS=$((PASS+1))
    else
        FAIL=$((FAIL+1))
        echo "  FAILED: $f"
    fi
done
echo "  PASS: $PASS, FAIL: $FAIL"

echo ""
echo "=== Output JSONs ==="
ls -la exp33_Llama8B_gsm8k_*B256*_gpu*.json 2>/dev/null || echo "  No Llama8B results yet"
ls -la exp33_Qwen7B_gsm8k_ErdosRenyi*.json 2>/dev/null || echo "  No ER results yet"

echo ""
echo "=== Campaign complete: $(date) ==="
