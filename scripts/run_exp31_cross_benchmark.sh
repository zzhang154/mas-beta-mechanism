#!/bin/bash
# Exp 31: Cross-Benchmark Answer Contagion
# Validates strip-answer CTK on HumanEval and MATH (all 3 reviewers demand this)
#
# Conditions:
#   - Qwen7B Ring B=768 normal + strip on humaneval
#   - Qwen7B Ring B=768 normal + strip on math
#   - Llama8B Ring B=768 normal + strip on humaneval
#   - Llama8B Ring B=768 normal + strip on math
#   - Qwen7B Ring B=512 normal + strip on humaneval (baseline comparison)
#   - Llama8B Ring B=512 normal + strip on humaneval (baseline comparison)
#
# Total: 10 runs, 5 GPUs

set -euo pipefail

SCRIPT="exp29_mechanism_validation.py"
LOGDIR="exp31_logs"
QUEUE="$LOGDIR/queue.txt"
mkdir -p "$LOGDIR"

# Build queue: MODEL TOPOLOGY K_DEGREE BUDGET STRIP_ANSWER DATASET
cat > "$QUEUE" << 'EOF'
Qwen7B Ring 1 768 false humaneval
Qwen7B Ring 1 768 true humaneval
Qwen7B Ring 1 512 false humaneval
Qwen7B Ring 1 512 true humaneval
Llama8B Ring 1 768 false humaneval
Llama8B Ring 1 768 true humaneval
Llama8B Ring 1 512 false humaneval
Llama8B Ring 1 512 true humaneval
Qwen7B Ring 1 768 false math
Qwen7B Ring 1 768 true math
EOF

TOTAL=$(wc -l < "$QUEUE")
echo "Exp 31: Cross-Benchmark Answer Contagion"
echo "Total runs: $TOTAL"
echo "GPUs: 5"
echo ""

# Launch GPU workers
for GPU in 0 1 2 3 4; do
    (
        echo "[GPU $GPU] Worker started at $(date)" >> "$LOGDIR/status.txt"
        TASKS_DONE=0
        while true; do
            # Atomic claim via flock
            LINE=""
            exec 9>"$LOGDIR/lock"
            if flock -w 5 9; then
                LINE=$(head -1 "$QUEUE" 2>/dev/null || true)
                if [ -n "$LINE" ]; then
                    # Remove first line
                    sed -i '1d' "$QUEUE"
                fi
            fi
            exec 9>&-

            if [ -z "$LINE" ]; then
                echo "[GPU $GPU] Queue empty. Done at $(date) ($TASKS_DONE tasks)" >> "$LOGDIR/status.txt"
                break
            fi

            # Parse: MODEL TOPOLOGY K_DEGREE BUDGET STRIP_ANSWER DATASET
            MODEL=$(echo "$LINE" | awk '{print $1}')
            TOPO=$(echo "$LINE" | awk '{print $2}')
            K_DEG=$(echo "$LINE" | awk '{print $3}')
            BUDGET=$(echo "$LINE" | awk '{print $4}')
            STRIP=$(echo "$LINE" | awk '{print $5}')
            DATASET=$(echo "$LINE" | awk '{print $6}')

            STRIP_FLAG=""
            if [ "$STRIP" = "true" ]; then
                STRIP_FLAG="--strip-answer"
            fi

            REMAINING=$(wc -l < "$QUEUE" 2>/dev/null || echo 0)
            echo "[GPU $GPU] START: $MODEL B=$BUDGET strip=$STRIP dataset=$DATASET at $(date)" >> "$LOGDIR/status.txt"

            # Run experiment
            python3 $SCRIPT \
                --model $MODEL \
                --topology $TOPO \
                --k-degree $K_DEG \
                --budget $BUDGET \
                --dataset $DATASET \
                --gpu-id $GPU \
                --n-tasks 164 \
                $STRIP_FLAG \
                2>&1 | tee -a "$LOGDIR/gpu${GPU}.log" > /dev/null

            # Extract result from output JSON
            # Determine strip suffix for result file
            if [ "$STRIP" = "true" ]; then
                STRIP_SUFFIX="_strip"
            else
                STRIP_SUFFIX=""
            fi
            PREFIX="exp31"
            RESULT_FILE="${PREFIX}_${MODEL}_${DATASET}_${TOPO}_B${BUDGET}${STRIP_SUFFIX}_gpu${GPU}.json"

            if [ -f "$RESULT_FILE" ]; then
                SC=$(python3 -c "import json; d=json.load(open('$RESULT_FILE')); print(d['eval_single_coder']['pass_rate'])")
                MV=$(python3 -c "import json; d=json.load(open('$RESULT_FILE')); print(d['eval_majority_vote']['pass_rate'])")
                BO4=$(python3 -c "import json; d=json.load(open('$RESULT_FILE')); print(d['eval_best_of_4']['pass_rate'])")
                echo "[GPU $GPU] DONE ($((TASKS_DONE+1))): $MODEL B=$BUDGET strip=$STRIP $DATASET SC=${SC}% MV=${MV}% Bo4=${BO4}% | Queue: $REMAINING left" >> "$LOGDIR/status.txt"
            else
                echo "[GPU $GPU] DONE ($((TASKS_DONE+1))): $MODEL B=$BUDGET strip=$STRIP $DATASET (result file not found) | Queue: $REMAINING left" >> "$LOGDIR/status.txt"
            fi

            TASKS_DONE=$((TASKS_DONE + 1))
        done
    ) &
done

# Wait for all workers
wait

echo ""
echo "All workers complete."
echo ""

# Summary
echo "=== Exp 31 Summary ===" | tee "$LOGDIR/summary.txt"
echo "" | tee -a "$LOGDIR/summary.txt"

for DATASET in humaneval math; do
    echo "--- $DATASET ---" | tee -a "$LOGDIR/summary.txt"
    for MODEL in Qwen7B Llama8B; do
        for BUDGET in 512 768; do
            for STRIP in false true; do
                STRIP_SUFFIX=""
                if [ "$STRIP" = "true" ]; then STRIP_SUFFIX="_strip"; fi
                PATTERN="exp31_${MODEL}_${DATASET}_Ring_B${BUDGET}${STRIP_SUFFIX}_gpu*.json"
                FILES=$(ls $PATTERN 2>/dev/null || true)
                if [ -n "$FILES" ]; then
                    for F in $FILES; do
                        SC=$(python3 -c "import json; d=json.load(open('$F')); print(d['eval_single_coder']['pass_rate'])")
                        echo "  $MODEL B=$BUDGET strip=$STRIP $DATASET: SC=${SC}%" | tee -a "$LOGDIR/summary.txt"
                    done
                fi
            done
        done
    done
done

echo "" | tee -a "$LOGDIR/summary.txt"
echo "=== Answer Contagion Effect ===" | tee -a "$LOGDIR/summary.txt"
for DATASET in humaneval math; do
    for MODEL in Qwen7B Llama8B; do
        for BUDGET in 768; do
            NORMAL=$(ls exp31_${MODEL}_${DATASET}_Ring_B${BUDGET}_gpu*.json 2>/dev/null | head -1 || true)
            STRIPPED=$(ls exp31_${MODEL}_${DATASET}_Ring_B${BUDGET}_strip_gpu*.json 2>/dev/null | head -1 || true)
            if [ -n "$NORMAL" ] && [ -n "$STRIPPED" ]; then
                SC_N=$(python3 -c "import json; d=json.load(open('$NORMAL')); print(d['eval_single_coder']['pass_rate'])")
                SC_S=$(python3 -c "import json; d=json.load(open('$STRIPPED')); print(d['eval_single_coder']['pass_rate'])")
                DELTA=$(python3 -c "print(f'{${SC_S} - ${SC_N}:+.1f}')")
                echo "  $MODEL B=$BUDGET $DATASET: normal=${SC_N}% strip=${SC_S}% delta=${DELTA}pp" | tee -a "$LOGDIR/summary.txt"
            fi
        done
    done
done
