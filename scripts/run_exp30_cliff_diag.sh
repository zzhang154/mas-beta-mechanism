#!/bin/bash
# Exp 30: B=768 Cliff Diagnosis
#
# Diagnostics:
#   D3: R2 output length measurement (B=4096, verbose) — 1 run
#   D2: Answer-stripped B=768 + B=512 controls — 4 runs
#   D1: Fine-grained budget sweep (B=600,640,700,800) — 7 runs
#
# Total: 12 runs, ~15 hours on 5 GPUs
# Priority: D3 > D2 > D1
#
# Monitor: screen -r exp30

set -e
cd /path/to/project
export HF_HUB_OFFLINE=1

LOG_DIR="exp30_logs"
mkdir -p "$LOG_DIR"
QUEUE_FILE="$LOG_DIR/work_queue.txt"
LOCK_FILE="$LOG_DIR/queue.lock"
STATUS_FILE="$LOG_DIR/status.txt"

N_TASKS=500
SEED=42

# ═══════════════════════════════════════════════════════════════
# Build Work Queue (priority: D3 > D2 > D1)
# ═══════════════════════════════════════════════════════════════

build_queue() {
    cat > "$QUEUE_FILE" << 'QUEUE_EOF'
# Format: MODEL TOPOLOGY K_DEGREE BUDGET BUDGET_PER_NEIGHBOR STRIP_ANSWER DATASET
# D3: R2 output length measurement (verbose auto-detected by B=4096)
Qwen7B Ring 1 4096 false false gsm8k
# D2: Answer-stripped B=768 — test contagion hypothesis
Qwen7B Ring 1 768 false true gsm8k
Llama8B Ring 1 768 false true gsm8k
# D2: Answer-stripped B=512 controls
Qwen7B Ring 1 512 false true gsm8k
Llama8B Ring 1 512 false true gsm8k
# D1: Fine-grained budget sweep — Qwen7B
Qwen7B Ring 1 600 false false gsm8k
Qwen7B Ring 1 640 false false gsm8k
Qwen7B Ring 1 700 false false gsm8k
Qwen7B Ring 1 800 false false gsm8k
# D1: Fine-grained budget sweep — Llama8B
Llama8B Ring 1 600 false false gsm8k
Llama8B Ring 1 700 false false gsm8k
Llama8B Ring 1 800 false false gsm8k
QUEUE_EOF

    # Remove comment lines and empty lines
    sed -i '/^#/d' "$QUEUE_FILE"
    sed -i '/^$/d' "$QUEUE_FILE"

    TOTAL=$(wc -l < "$QUEUE_FILE")
    echo "Queue built: $TOTAL tasks"
}

# ═══════════════════════════════════════════════════════════════
# Work Queue Operations (file-based locking)
# ═══════════════════════════════════════════════════════════════

claim_task() {
    (
        flock -w 5 200
        if [ ! -s "$QUEUE_FILE" ]; then
            echo ""
            exit 0
        fi
        TASK=$(head -1 "$QUEUE_FILE")
        sed -i '1d' "$QUEUE_FILE"
        echo "$TASK"
    ) 200>"$LOCK_FILE"
}

# ═══════════════════════════════════════════════════════════════
# GPU Worker
# ═══════════════════════════════════════════════════════════════

gpu_worker() {
    local GPU_ID=$1
    local WORKER_LOG="$LOG_DIR/worker_gpu${GPU_ID}.log"
    local TASKS_DONE=0

    echo "[GPU $GPU_ID] Worker started at $(date)" | tee -a "$STATUS_FILE"

    while true; do
        TASK=$(claim_task)
        if [ -z "$TASK" ]; then
            echo "[GPU $GPU_ID] Queue empty. Done at $(date) ($TASKS_DONE tasks)" | tee -a "$STATUS_FILE"
            break
        fi

        # Parse: MODEL TOPOLOGY K_DEGREE BUDGET BUDGET_PER_NEIGHBOR STRIP_ANSWER DATASET
        MODEL=$(echo "$TASK" | awk '{print $1}')
        TOPOLOGY=$(echo "$TASK" | awk '{print $2}')
        K_DEGREE=$(echo "$TASK" | awk '{print $3}')
        BUDGET=$(echo "$TASK" | awk '{print $4}')
        BUDGET_PER=$(echo "$TASK" | awk '{print $5}')
        STRIP_ANS=$(echo "$TASK" | awk '{print $6}')
        DATASET=$(echo "$TASK" | awk '{print $7}')

        # Build output filename
        OUTFILE="exp30_${MODEL}_${DATASET}_${TOPOLOGY}_B${BUDGET}"
        if [ "$STRIP_ANS" = "true" ]; then
            OUTFILE="${OUTFILE}_strip"
        fi
        OUTFILE="${OUTFILE}_gpu${GPU_ID}.json"

        # Skip if already done (crash recovery)
        if [ -f "$OUTFILE" ]; then
            if python3 -c "import json; d=json.load(open('$OUTFILE')); assert 'eval_single_coder' in d" 2>/dev/null; then
                echo "[GPU $GPU_ID] SKIP: $MODEL B=$BUDGET strip=$STRIP_ANS" | tee -a "$STATUS_FILE"
                continue
            fi
        fi

        LOGFILE="$LOG_DIR/${MODEL}_${DATASET}_${TOPOLOGY}_B${BUDGET}"
        if [ "$STRIP_ANS" = "true" ]; then
            LOGFILE="${LOGFILE}_strip"
        fi
        LOGFILE="${LOGFILE}_gpu${GPU_ID}.log"

        echo "[GPU $GPU_ID] START: $MODEL B=$BUDGET strip=$STRIP_ANS verbose=$VERBOSE at $(date)" | tee -a "$STATUS_FILE"

        # Build command
        CMD="CUDA_VISIBLE_DEVICES=$GPU_ID python3 exp29_mechanism_validation.py"
        CMD="$CMD --model $MODEL --dataset $DATASET --budget $BUDGET"
        CMD="$CMD --topology $TOPOLOGY --k-degree $K_DEGREE"
        CMD="$CMD --gpu-id $GPU_ID --n-tasks $N_TASKS --seed $SEED"
        CMD="$CMD --output $OUTFILE"

        if [ "$BUDGET_PER" = "true" ]; then
            CMD="$CMD --budget-per-neighbor"
        fi

        if [ "$STRIP_ANS" = "true" ]; then
            CMD="$CMD --strip-answer"
        fi

        # Check if this is the D3 verbose run (B=4096)
        if [ "$BUDGET" = "4096" ]; then
            CMD="$CMD --verbose"
        fi

        # Run
        eval "$CMD" > "$LOGFILE" 2>&1
        EXIT_CODE=$?

        if [ $EXIT_CODE -eq 0 ] && [ -f "$OUTFILE" ]; then
            RESULT=$(python3 -c "
import json
d = json.load(open('$OUTFILE'))
sc = d['eval_single_coder']['pass_rate']
mv = d['eval_majority_vote']['pass_rate']
bo4 = d['eval_best_of_4']['pass_rate']
t = d['wall_time_s']
print(f'SC={sc}% MV={mv}% Bo4={bo4}% ({t:.0f}s)')
" 2>/dev/null || echo "RESULT PARSE ERROR")

            TASKS_DONE=$((TASKS_DONE + 1))
            REMAINING=$(wc -l < "$QUEUE_FILE" 2>/dev/null || echo 0)
            echo "[GPU $GPU_ID] DONE ($TASKS_DONE): $MODEL B=$BUDGET strip=$STRIP_ANS $RESULT | Queue: $REMAINING left" | tee -a "$STATUS_FILE"
        else
            echo "[GPU $GPU_ID] FAILED (exit=$EXIT_CODE): $MODEL B=$BUDGET strip=$STRIP_ANS" | tee -a "$STATUS_FILE"
            echo "[GPU $GPU_ID] Last 10 lines:" >> "$STATUS_FILE"
            tail -10 "$LOGFILE" >> "$STATUS_FILE"
        fi

        sleep 5
    done
}

# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

echo "═══════════════════════════════════════════════════════"
echo "  Exp 30: B=768 Cliff Diagnosis"
echo "  Started at $(date)"
echo "═══════════════════════════════════════════════════════"
echo ""

build_queue

echo ""
echo "Queue contents:"
cat -n "$QUEUE_FILE"
echo ""

N_GPUS=5
echo "Launching $N_GPUS GPU workers..."
echo ""

PIDS=()
for gpu in $(seq 0 $((N_GPUS - 1))); do
    gpu_worker $gpu &
    PIDS+=($!)
    sleep 2
done

echo "Workers: PIDs=${PIDS[@]}"
echo ""

TOTAL_INITIAL=$(wc -l < "$QUEUE_FILE" 2>/dev/null || echo 0)
while true; do
    ALL_DONE=true
    for pid in "${PIDS[@]}"; do
        if kill -0 $pid 2>/dev/null; then
            ALL_DONE=false
            break
        fi
    done

    REMAINING=$(wc -l < "$QUEUE_FILE" 2>/dev/null || echo 0)
    COMPLETED=$((TOTAL_INITIAL - REMAINING))
    echo "[$(date +%H:%M:%S)] Progress: $COMPLETED/$TOTAL_INITIAL done, $REMAINING remaining"

    if $ALL_DONE; then
        echo "All workers finished."
        break
    fi

    sleep 120
done

for pid in "${PIDS[@]}"; do
    wait $pid 2>/dev/null || true
done

# ═══════════════════════════════════════════════════════════════
# Final Summary
# ═══════════════════════════════════════════════════════════════

echo ""
echo "═══════════════════════════════════════════════════════"
echo "  EXP 30 COMPLETE at $(date)"
echo "═══════════════════════════════════════════════════════"
echo ""

# Budget sweep summary (combining exp29 + exp30)
echo "=== Full Budget Sweep (exp29 + exp30) ==="
for model in Qwen7B Llama8B; do
    echo "--- $model Ring GSM8K ---"
    printf "%-8s %-8s %8s %8s %8s\n" "Budget" "Strip" "SC" "MV" "Bo4"
    echo "------------------------------------------------"
    for f in exp29_${model}_gsm8k_Ring_B*_gpu*.json exp30_${model}_gsm8k_Ring_B*_gpu*.json; do
        [ -f "$f" ] || continue
        python3 -c "
import json
d = json.load(open('$f'))
b = d['budget']
strip = d.get('strip_answer', False)
sc = d['eval_single_coder']['pass_rate']
mv = d['eval_majority_vote']['pass_rate']
bo4 = d['eval_best_of_4']['pass_rate']
print(f'B={b:<6} {str(strip):<8} {sc:>7.1f}% {mv:>7.1f}% {bo4:>7.1f}%')
" 2>/dev/null
    done | sort -t= -k2 -n
    echo ""
done

# R2 length analysis if available
if [ -f "exp30_Qwen7B_gsm8k_Ring_B4096_gpu0_lengths.json" ]; then
    echo "=== R2 Output Length Analysis ==="
    python3 -c "
import json, numpy as np
data = json.load(open('exp30_Qwen7B_gsm8k_Ring_B4096_gpu0_lengths.json'))
lens = [v['output_len'] for v in data]
hash_pos = [v['hash_position'] for v in data if v['hash_position'] is not None]
print(f'Total R2 outputs: {len(lens)}')
print(f'Output length: mean={np.mean(lens):.0f}, median={np.median(lens):.0f}, min={min(lens)}, max={max(lens)}')
print(f'P25={sorted(lens)[int(len(lens)*0.25)]}, P75={sorted(lens)[int(len(lens)*0.75)]}, P90={sorted(lens)[int(len(lens)*0.90)]}')
if hash_pos:
    print(f'#### position: mean={np.mean(hash_pos):.0f}, median={np.median(hash_pos):.0f}, min={min(hash_pos)}, max={max(hash_pos)}')
    print(f'#### P25={sorted(hash_pos)[int(len(hash_pos)*0.25)]}, P75={sorted(hash_pos)[int(len(hash_pos)*0.75)]}')
# Fraction including answer at different budgets
for b in [256, 512, 600, 640, 700, 768, 800]:
    inc = sum(1 for v in data if v['hash_position'] is not None and v['hash_position'] < b)
    print(f'  B={b}: {inc}/{len(data)} ({inc/len(data)*100:.1f}%) include answer')
" 2>/dev/null
fi

echo ""
echo "Logs: $LOG_DIR/"
echo "Status: $STATUS_FILE"
