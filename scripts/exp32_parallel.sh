#!/bin/bash
# Exp 32: Parallel resume — 10gbe (n=2~5) + ib100g (n=1~5) + Budget×Network
# Already done: local n=1~5, 10gbe n=1

set -uo pipefail

SCRIPT="exp32_distributed.py"
LOGDIR="exp32_logs"
MODEL="Qwen7B"
DATASET="gsm8k"
N_TASKS=500

cd /path/to/project

cleanup_gpus() {
    echo "[$(date +%H:%M:%S)] Cleaning up GPU memory..." | tee -a "$LOGDIR/status.txt"
    sleep 3
    sudo pkill -9 -f "VLLM::EngineCore" 2>/dev/null || true
    pkill -9 -f "VLLM::EngineCore" 2>/dev/null || true
    sleep 5
    for gpu in $(seq 0 4); do
        mem=$(nvidia-smi -i $gpu --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || echo "0")
        if [ "$mem" -gt 1000 ] 2>/dev/null; then
            echo "[$(date +%H:%M:%S)] WARNING: GPU $gpu still has ${mem}MB" | tee -a "$LOGDIR/status.txt"
            pids=$(nvidia-smi -i $gpu --query-compute-apps=pid --format=csv,noheader 2>/dev/null)
            for pid in $pids; do
                [ -n "$pid" ] && sudo kill -9 $pid 2>/dev/null || true
            done
            sleep 3
        fi
    done
}

NS_ENV="export CUDA_DEVICE_ORDER=PCI_BUS_ID; \
        export PYTHONPATH=$HOME/.local/lib/python3.10/site-packages:\$PYTHONPATH; \
        export PATH=$HOME/.local/bin:\$PATH; \
        export HOME=$HOME; \
        export HF_HOME=$HOME/.cache/huggingface; \
        export NCCL_P2P_DISABLE=1; \
        export NCCL_SHM_DISABLE=1; \
        export NCCL_IB_DISABLE=1; \
        export NCCL_NET=Socket; \
        export NCCL_SOCKET_IFNAME==eth0; \
        export NCCL_DEBUG=WARN;"

run_one() {
    local PROFILE=$1 N_NODES=$2 BUDGET=$3 GPU_OFFSET=$4 PORT=$5
    local TAG="exp32_${MODEL}_${DATASET}_Ring_B${BUDGET}_${PROFILE}_n${N_NODES}"

    echo "[$(date +%H:%M:%S)] START: profile=$PROFILE n=$N_NODES B=$BUDGET gpu_offset=$GPU_OFFSET" | tee -a "$LOGDIR/status.txt"
    local START_TIME=$(date +%s.%N)

    if [ "$N_NODES" -eq 1 ]; then
        CUDA_VISIBLE_DEVICES=$GPU_OFFSET python3 $SCRIPT \
            --mode local --model $MODEL --topology Ring --k-degree 1 \
            --budget $BUDGET --dataset $DATASET \
            --n-tasks $N_TASKS --gpu-id $GPU_OFFSET \
            --n-nodes 1 --profile $PROFILE \
            > "${LOGDIR}/${TAG}_node0.out" 2>&1 || true
    elif [ "$PROFILE" = "local" ]; then
        CUDA_VISIBLE_DEVICES=$GPU_OFFSET python3 $SCRIPT \
            --mode coordinator --model $MODEL --topology Ring --k-degree 1 \
            --budget $BUDGET --dataset $DATASET \
            --n-tasks $N_TASKS --gpu-id $GPU_OFFSET --node-id 0 \
            --n-nodes $N_NODES --profile $PROFILE \
            --coordinator-ip 127.0.0.1 --port $PORT \
            > "${LOGDIR}/${TAG}_node0.out" 2>&1 &
        sleep 10
        for i in $(seq 1 $((N_NODES-1))); do
            local GPU=$((GPU_OFFSET + i))
            CUDA_VISIBLE_DEVICES=$GPU python3 $SCRIPT \
                --mode worker --model $MODEL --topology Ring --k-degree 1 \
                --budget $BUDGET --dataset $DATASET \
                --n-tasks $N_TASKS --gpu-id $GPU --node-id $i \
                --n-nodes $N_NODES --profile $PROFILE \
                --coordinator-ip 127.0.0.1 --port $PORT \
                > "${LOGDIR}/${TAG}_node${i}.out" 2>&1 &
        done
        wait || true
    else
        local COORD_NODE_IP="10.200.0.$((GPU_OFFSET + 1))"
        sudo ip netns exec gpu${GPU_OFFSET} bash -c \
            "${NS_ENV} \
             export CUDA_VISIBLE_DEVICES=$GPU_OFFSET; \
             python3 $SCRIPT \
                --mode coordinator --model $MODEL --topology Ring --k-degree 1 \
                --budget $BUDGET --dataset $DATASET \
                --n-tasks $N_TASKS --gpu-id $GPU_OFFSET --node-id 0 \
                --n-nodes $N_NODES --profile $PROFILE \
                --coordinator-ip ${COORD_NODE_IP} --port $PORT" \
            > "${LOGDIR}/${TAG}_node0.out" 2>&1 &
        sleep 10
        for i in $(seq 1 $((N_NODES-1))); do
            local GPU=$((GPU_OFFSET + i))
            sudo ip netns exec gpu${GPU} bash -c \
                "${NS_ENV} \
                 export CUDA_VISIBLE_DEVICES=$GPU; \
                 python3 $SCRIPT \
                    --mode worker --model $MODEL --topology Ring --k-degree 1 \
                    --budget $BUDGET --dataset $DATASET \
                    --n-tasks $N_TASKS --gpu-id $GPU --node-id $i \
                    --n-nodes $N_NODES --profile $PROFILE \
                    --coordinator-ip ${COORD_NODE_IP} --port $PORT" \
                > "${LOGDIR}/${TAG}_node${i}.out" 2>&1 &
        done
        wait || true
    fi

    sudo chown dd:dd exp32_*.json 2>/dev/null || true

    local RESULT_JSON=$(ls exp32_${MODEL}_${DATASET}_Ring_B${BUDGET}_${PROFILE}_n${N_NODES}.json 2>/dev/null || echo "")
    local SC_RATE="N/A" MV_RATE="N/A" BO4_RATE="N/A"
    local COMP_FRAC="N/A" SYNC_FRAC="N/A" COMM_FRAC="N/A"

    if [ -n "$RESULT_JSON" ] && [ -f "$RESULT_JSON" ]; then
        SC_RATE=$(python3 -c "import json; d=json.load(open('$RESULT_JSON')); print(d['eval_single_coder']['pass_rate'])" 2>/dev/null || echo "ERR")
        MV_RATE=$(python3 -c "import json; d=json.load(open('$RESULT_JSON')); print(d['eval_majority_vote']['pass_rate'])" 2>/dev/null || echo "ERR")
        BO4_RATE=$(python3 -c "import json; d=json.load(open('$RESULT_JSON')); print(d['eval_best_of_4']['pass_rate'])" 2>/dev/null || echo "ERR")
        COMP_FRAC=$(python3 -c "import json; d=json.load(open('$RESULT_JSON')); print(f\"{d['timing_decomposition']['compute_frac']:.1%}\")" 2>/dev/null || echo "N/A")
        SYNC_FRAC=$(python3 -c "import json; d=json.load(open('$RESULT_JSON')); print(f\"{d['timing_decomposition']['sync_frac']:.1%}\")" 2>/dev/null || echo "N/A")
        COMM_FRAC=$(python3 -c "import json; d=json.load(open('$RESULT_JSON')); print(f\"{d['timing_decomposition']['comm_frac']:.1%}\")" 2>/dev/null || echo "N/A")
    fi

    local END_TIME=$(date +%s.%N)
    local WALL_TIME=$(python3 -c "print(f'{${END_TIME} - ${START_TIME}:.1f}')")

    echo "[$(date +%H:%M:%S)] DONE: profile=$PROFILE n=$N_NODES B=$BUDGET SC=${SC_RATE}% MV=${MV_RATE}% Bo4=${BO4_RATE}% comp=${COMP_FRAC} sync=${SYNC_FRAC} comm=${COMM_FRAC} wall=${WALL_TIME}s" | tee -a "$LOGDIR/status.txt"
}

# ═══════════════════════════════════════════════════════════════
# Phase 1b: 10GbE n=2~5 (PARALLEL batches)
# ═══════════════════════════════════════════════════════════════
echo "" | tee -a "$LOGDIR/status.txt"
echo "=== Phase 1b: 10GbE Scaling (n=2~5, PARALLEL) ===" | tee -a "$LOGDIR/status.txt"
sudo bash setup_simnet.sh 10gbe 5

# Batch A: 2-node(GPU0,1) + 2-node(GPU2,3)
echo "[$(date +%H:%M:%S)] 10gbe Batch A: 2-node(GPU0-1) + 2-node(GPU2-3)" | tee -a "$LOGDIR/status.txt"
run_one "10gbe" 2 256 0 9000 &
PID1=$!
run_one "10gbe" 2 256 2 9001 &
PID2=$!
wait $PID1 $PID2 || true
cleanup_gpus

# Batch B: 3-node(GPU0,1,2) + 2-node(GPU3,4)
echo "[$(date +%H:%M:%S)] 10gbe Batch B: 3-node(GPU0-2) + 2-node(GPU3-4)" | tee -a "$LOGDIR/status.txt"
run_one "10gbe" 3 256 0 9000 &
PID1=$!
run_one "10gbe" 2 256 3 9001 &
PID2=$!
wait $PID1 $PID2 || true
cleanup_gpus

# Batch C: 4-node(GPU0,1,2,3) + 1-node(GPU4)
echo "[$(date +%H:%M:%S)] 10gbe Batch C: 4-node(GPU0-3) + 1-node(GPU4)" | tee -a "$LOGDIR/status.txt"
run_one "10gbe" 4 256 0 9000 &
PID1=$!
run_one "10gbe" 1 256 4 9001 &
PID2=$!
wait $PID1 $PID2 || true
cleanup_gpus

# Batch D: 5-node
echo "[$(date +%H:%M:%S)] 10gbe Batch D: 5-node" | tee -a "$LOGDIR/status.txt"
run_one "10gbe" 5 256 0 9000
cleanup_gpus

# ═══════════════════════════════════════════════════════════════
# Phase 1c: IB 100G n=1~5 (PARALLEL batches)
# ═══════════════════════════════════════════════════════════════
echo "" | tee -a "$LOGDIR/status.txt"
echo "=== Phase 1c: IB 100G Scaling (PARALLEL) ===" | tee -a "$LOGDIR/status.txt"
sudo bash setup_simnet.sh ib100g 5

# Batch A: 1-node + 2-node + 2-node
echo "[$(date +%H:%M:%S)] ib100g Batch A: 1-node + 2-node(GPU1-2) + 2-node(GPU3-4)" | tee -a "$LOGDIR/status.txt"
run_one "ib100g" 1 256 0 9000 &
PID1=$!
run_one "ib100g" 2 256 1 9001 &
PID2=$!
run_one "ib100g" 2 256 3 9002 &
PID3=$!
wait $PID1 $PID2 $PID3 || true
cleanup_gpus

# Batch B: 3-node + 2-node
echo "[$(date +%H:%M:%S)] ib100g Batch B: 3-node(GPU0-2) + 2-node(GPU3-4)" | tee -a "$LOGDIR/status.txt"
run_one "ib100g" 3 256 0 9000 &
PID1=$!
run_one "ib100g" 2 256 3 9001 &
PID2=$!
wait $PID1 $PID2 || true
cleanup_gpus

# Batch C: 4-node + 1-node
echo "[$(date +%H:%M:%S)] ib100g Batch C: 4-node(GPU0-3) + 1-node(GPU4)" | tee -a "$LOGDIR/status.txt"
run_one "ib100g" 4 256 0 9000 &
PID1=$!
run_one "ib100g" 1 256 4 9001 &
PID2=$!
wait $PID1 $PID2 || true
cleanup_gpus

# Batch D: 5-node
echo "[$(date +%H:%M:%S)] ib100g Batch D: 5-node" | tee -a "$LOGDIR/status.txt"
run_one "ib100g" 5 256 0 9000
cleanup_gpus

# ═══════════════════════════════════════════════════════════════
# Phase 2: Budget × Network (serial — different namespace profiles)
# ═══════════════════════════════════════════════════════════════
echo "" | tee -a "$LOGDIR/status.txt"
echo "=== Phase 2: Budget × Network ===" | tee -a "$LOGDIR/status.txt"

sudo bash setup_simnet.sh 10gbe 5
run_one "10gbe" 5 512 0 9000
cleanup_gpus

run_one "10gbe" 5 768 0 9000
cleanup_gpus

sudo bash setup_simnet.sh ib100g 5
run_one "ib100g" 5 512 0 9000
cleanup_gpus

run_one "ib100g" 5 768 0 9000
cleanup_gpus

# ═══════════════════════════════════════════════════════════════
# Phase 3: Analysis + Figures
# ═══════════════════════════════════════════════════════════════
echo "" | tee -a "$LOGDIR/status.txt"
echo "=== Phase 3: Analysis ===" | tee -a "$LOGDIR/status.txt"
python3 exp32_analyze.py

echo "" | tee -a "$LOGDIR/status.txt"
echo "Campaign complete!" | tee -a "$LOGDIR/status.txt"
