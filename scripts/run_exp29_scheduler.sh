#!/bin/bash
# Exp 29: Smart GPU Scheduler — Immediate Fill on GPU Release
#
# Experiments (30 total):
#   E1: k-regular ablation — 10 runs (Qwen7B + Llama8B × k=1,2,4,8,15)
#   E2: Budget sweep — 6 new runs (B=128,512,768 for Qwen7B + Llama8B)
#   E3: Equalized budget — 6 runs (KRegular-4/8 + Mesh with B_per=256)
#   E4: Cross-model k-regular — 8 runs (Llama1B + Llama3B × k=2,4,8)
#
# Strategy:
#   - Work queue with priority ordering
#   - Same-model runs batched (avoid model reload)
#   - GPU freed → immediately picks next task from queue
#   - Crash recovery: skip if output file exists
#
# Monitor: screen -r exp29
# Logs:    exp29_logs/

set -e
cd /path/to/project
export HF_HUB_OFFLINE=1

LOG_DIR="exp29_logs"
mkdir -p "$LOG_DIR"
QUEUE_FILE="$LOG_DIR/work_queue.txt"
LOCK_FILE="$LOG_DIR/queue.lock"
STATUS_FILE="$LOG_DIR/status.txt"

N_TASKS=500
SEED=42

# ═══════════════════════════════════════════════════════════════
# Build Work Queue (priority order: E1 > E3 > E2 > E4)
# ═══════════════════════════════════════════════════════════════

build_queue() {
    cat > "$QUEUE_FILE" << 'QUEUE_EOF'
# E1: k-regular ablation — Qwen7B (B=256, gsm8k)
Qwen7B KRegular 1 256 false gsm8k
Qwen7B KRegular 2 256 false gsm8k
Qwen7B KRegular 4 256 false gsm8k
Qwen7B KRegular 8 256 false gsm8k
Qwen7B KRegular 15 256 false gsm8k
# E1: k-regular ablation — Llama8B (B=256, gsm8k)
Llama8B KRegular 1 256 false gsm8k
Llama8B KRegular 2 256 false gsm8k
Llama8B KRegular 4 256 false gsm8k
Llama8B KRegular 8 256 false gsm8k
Llama8B KRegular 15 256 false gsm8k
# E3: Equalized per-neighbor budget — Qwen7B (B_per=256)
Qwen7B KRegular 4 256 true gsm8k
Qwen7B KRegular 8 256 true gsm8k
Qwen7B Mesh 15 256 true gsm8k
# E3: Equalized per-neighbor budget — Llama8B (B_per=256)
Llama8B KRegular 4 256 true gsm8k
Llama8B KRegular 8 256 true gsm8k
Llama8B Mesh 15 256 true gsm8k
# E2: Budget sweep — Qwen7B (Ring, gsm8k)
Qwen7B Ring 1 128 false gsm8k
Qwen7B Ring 1 512 false gsm8k
Qwen7B Ring 1 768 false gsm8k
# E2: Budget sweep — Llama8B (Ring, gsm8k)
Llama8B Ring 1 128 false gsm8k
Llama8B Ring 1 512 false gsm8k
Llama8B Ring 1 768 false gsm8k
# E4: Cross-model k-regular — Llama1B
Llama1B KRegular 2 256 false gsm8k
Llama1B KRegular 4 256 false gsm8k
Llama1B KRegular 8 256 false gsm8k
# E4: Cross-model k-regular — Llama3B
Llama3B KRegular 2 256 false gsm8k
Llama3B KRegular 4 256 false gsm8k
Llama3B KRegular 8 256 false gsm8k
QUEUE_EOF

    # Remove comment lines and empty lines
    sed -i '/^#/d' "$QUEUE_FILE"
    sed -i '/^$/d' "$QUEUE_FILE"

    TOTAL=$(wc -l < "$QUEUE_FILE")
    echo "Queue built: $TOTAL tasks"
}

# ═══════════════════════════════════════════════════════════════
# Work Queue Operations (file-based, simple locking)
# ═══════════════════════════════════════════════════════════════

# Claim next task from queue (FIFO). Returns empty if queue empty.
claim_task() {
    (
        flock -w 5 200
        if [ ! -s "$QUEUE_FILE" ]; then
            echo ""
            exit 0
        fi
        # Read first line
        TASK=$(head -1 "$QUEUE_FILE")
        # Remove first line
        sed -i '1d' "$QUEUE_FILE"
        echo "$TASK"
    ) 200>"$LOCK_FILE"
}

# ═══════════════════════════════════════════════════════════════
# GPU Worker — continuously pulls tasks from queue
# ═══════════════════════════════════════════════════════════════

gpu_worker() {
    local GPU_ID=$1
    local WORKER_LOG="$LOG_DIR/worker_gpu${GPU_ID}.log"
    local TASKS_DONE=0

    echo "[GPU $GPU_ID] Worker started at $(date)" | tee -a "$STATUS_FILE"

    while true; do
        # Claim next task
        TASK=$(claim_task)
        if [ -z "$TASK" ]; then
            echo "[GPU $GPU_ID] Queue empty. Worker done at $(date) ($TASKS_DONE tasks completed)" | tee -a "$STATUS_FILE"
            break
        fi

        # Parse: MODEL TOPOLOGY K_DEGREE BUDGET BUDGET_PER_NEIGHBOR DATASET
        MODEL=$(echo "$TASK" | awk '{print $1}')
        TOPOLOGY=$(echo "$TASK" | awk '{print $2}')
        K_DEGREE=$(echo "$TASK" | awk '{print $3}')
        BUDGET=$(echo "$TASK" | awk '{print $4}')
        BUDGET_PER=$(echo "$TASK" | awk '{print $5}')
        DATASET=$(echo "$TASK" | awk '{print $6}')

        # Build output filename and check if already done
        if [ "$TOPOLOGY" = "KRegular" ]; then
            TOPO_LABEL="KRegular-k${K_DEGREE}"
        else
            TOPO_LABEL="$TOPOLOGY"
        fi

        OUTFILE="exp29_${MODEL}_${DATASET}_${TOPO_LABEL}_B${BUDGET}"
        if [ "$BUDGET_PER" = "true" ]; then
            OUTFILE="${OUTFILE}_perN"
        fi
        OUTFILE="${OUTFILE}_gpu${GPU_ID}.json"

        # Skip if already completed (crash recovery)
        if [ -f "$OUTFILE" ]; then
            # Verify it's valid JSON with results
            if python3 -c "import json; d=json.load(open('$OUTFILE')); assert 'eval_single_coder' in d" 2>/dev/null; then
                echo "[GPU $GPU_ID] SKIP (already done): $MODEL $TOPO_LABEL B=$BUDGET perN=$BUDGET_PER $DATASET" | tee -a "$STATUS_FILE"
                continue
            fi
        fi

        LOGFILE="$LOG_DIR/${MODEL}_${DATASET}_${TOPO_LABEL}_B${BUDGET}"
        if [ "$BUDGET_PER" = "true" ]; then
            LOGFILE="${LOGFILE}_perN"
        fi
        LOGFILE="${LOGFILE}_gpu${GPU_ID}.log"

        echo "[GPU $GPU_ID] START: $MODEL $TOPO_LABEL B=$BUDGET perN=$BUDGET_PER $DATASET at $(date)" | tee -a "$STATUS_FILE"

        # Build command
        CMD="CUDA_VISIBLE_DEVICES=$GPU_ID python3 exp29_mechanism_validation.py"
        CMD="$CMD --model $MODEL --dataset $DATASET --budget $BUDGET"
        CMD="$CMD --gpu-id $GPU_ID --n-tasks $N_TASKS --seed $SEED"
        CMD="$CMD --output $OUTFILE"

        if [ "$TOPOLOGY" = "KRegular" ]; then
            CMD="$CMD --topology KRegular --k-degree $K_DEGREE"
        else
            CMD="$CMD --topology $TOPOLOGY"
        fi

        if [ "$BUDGET_PER" = "true" ]; then
            CMD="$CMD --budget-per-neighbor"
        fi

        # Run and track
        eval "$CMD" > "$LOGFILE" 2>&1
        EXIT_CODE=$?

        if [ $EXIT_CODE -eq 0 ] && [ -f "$OUTFILE" ]; then
            # Extract result for status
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
            echo "[GPU $GPU_ID] DONE ($TASKS_DONE): $MODEL $TOPO_LABEL B=$BUDGET $RESULT | Queue: $REMAINING left" | tee -a "$STATUS_FILE"
        else
            echo "[GPU $GPU_ID] FAILED (exit=$EXIT_CODE): $MODEL $TOPO_LABEL B=$BUDGET" | tee -a "$STATUS_FILE"
            echo "[GPU $GPU_ID] Last 10 lines of log:" >> "$STATUS_FILE"
            tail -10 "$LOGFILE" >> "$STATUS_FILE"
        fi

        # Brief pause between tasks
        sleep 5
    done
}

# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

echo "═══════════════════════════════════════════════════════"
echo "  Exp 29: Mechanism Validation"
echo "  Started at $(date)"
echo "═══════════════════════════════════════════════════════"
echo ""

# Build queue
build_queue

echo ""
echo "Queue contents:"
cat -n "$QUEUE_FILE"
echo ""

N_GPUS=5
echo "Launching $N_GPUS GPU workers..."
echo ""

# Launch workers in background
PIDS=()
for gpu in $(seq 0 $((N_GPUS - 1))); do
    gpu_worker $gpu &
    PIDS+=($!)
    sleep 2  # Stagger launches to avoid model-load contention
done

echo "Workers launched: PIDs=${PIDS[@]}"
echo ""

# Monitor progress
TOTAL_INITIAL=$(wc -l < "$QUEUE_FILE" 2>/dev/null || echo 0)
while true; do
    # Check if all workers still running
    ALL_DONE=true
    for pid in "${PIDS[@]}"; do
        if kill -0 $pid 2>/dev/null; then
            ALL_DONE=false
            break
        fi
    done

    REMAINING=$(wc -l < "$QUEUE_FILE" 2>/dev/null || echo 0)
    COMPLETED=$((TOTAL_INITIAL - REMAINING))
    echo "[$(date +%H:%M:%S)] Progress: $COMPLETED/$TOTAL_INITIAL completed, $REMAINING remaining"

    if $ALL_DONE; then
        echo "All workers finished."
        break
    fi

    sleep 120  # Check every 2 minutes
done

# Wait for all workers
for pid in "${PIDS[@]}"; do
    wait $pid 2>/dev/null || true
done

# ═══════════════════════════════════════════════════════════════
# Final Summary
# ═══════════════════════════════════════════════════════════════

echo ""
echo "═══════════════════════════════════════════════════════"
echo "  ALL EXP 29 EXPERIMENTS COMPLETE at $(date)"
echo "═══════════════════════════════════════════════════════"
echo ""
echo "Results: $(ls exp29_*.json 2>/dev/null | wc -l) files"
echo ""

# Per-model summary
for model in Qwen7B Llama1B Llama3B Llama8B; do
    echo "--- $model ---"
    printf "%-20s %6s %8s %8s %8s %8s\n" "Condition" "Budget" "B/N" "SC" "MV" "Bo4"
    echo "---------------------------------------------------------------"
    for f in exp29_${model}_gsm8k_*.json; do
        [ -f "$f" ] || continue
        python3 -c "
import json, os
d = json.load(open('$f'))
topo = d.get('topology_label', d['topology'])
k = d.get('k_degree', '-')
bper = d.get('budget_per_neighbor', False)
budget = d['budget']
if bper:
    cond = f'{topo}_perN'
else:
    cond = topo
pn = d.get('per_neighbor_budget', '-')
sc = d['eval_single_coder']['pass_rate']
mv = d['eval_majority_vote']['pass_rate']
bo4 = d['eval_best_of_4']['pass_rate']
print(f'{cond:<20} B={budget:<5} {pn:<8} {sc:>7.1f}% {mv:>7.1f}% {bo4:>7.1f}%')
" 2>/dev/null
    done
    echo ""
done

# k-regular monotonicity check
echo "=== k-REGULAR MONOTONICITY CHECK ==="
for model in Qwen7B Llama8B; do
    python3 -c "
import json, glob
rates = []
for k in [1, 2, 4, 8, 15]:
    pattern = f'exp29_${model}_gsm8k_KRegular-k{k}_B256_gpu*.json'
    files = glob.glob(pattern)
    if files:
        d = json.load(open(files[0]))
        rates.append((k, d['eval_single_coder']['pass_rate']))
if len(rates) >= 3:
    ks = [r[0] for r in rates]
    qs = [r[1] for r in rates]
    is_mono = all(qs[i] >= qs[i+1] for i in range(len(qs)-1))
    direction = 'MONOTONIC DECLINE' if is_mono else 'NON-MONOTONIC'
    print(f'${model}: k={ks} → SC={qs}  [{direction}]')
else:
    print(f'${model}: incomplete ({len(rates)} points)')
" 2>/dev/null
done

echo ""
echo "Logs: $LOG_DIR/"
echo "Status: $STATUS_FILE"
