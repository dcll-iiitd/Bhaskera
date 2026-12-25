#!/bin/bash
# =============================================================================
# Bhaskera — Ray-on-SLURM submission script (ray symmetric-run, Ray >= 2.49)
#
# Usage (any #SBATCH value below can be overridden on the command line):
#   sbatch scripts/submit.sh --config configs/your_run.yaml
#   sbatch --nodes=4 --gres=gpu:8 --partition=<yours> scripts/submit.sh --config configs/your_run.yaml
#
# The number of training workers defaults to (nodes × GPUs per node); pass
# --num-workers to override. Environment: the venv created by setup.sh
# (bhaskera-activate.sh, else ./.venv, else $BHASKERA_VENV).
# =============================================================================

#SBATCH --job-name=bhaskera
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --time=24:00:00
#SBATCH --output=logs/bhaskera_%j.out
#SBATCH --error=logs/bhaskera_%j.err
# Graceful stop: USR1 to this script 10 min before the time limit makes
# training checkpoint and exit with code 75 (see "Graceful stop" below).
#SBATCH --signal=B:USR1@600
# Partition / account / QoS are site-specific: add e.g.
#   sbatch --partition=<name> --account=<name> scripts/submit.sh ...

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs

# =============================================================================
# Environment
# =============================================================================
if [[ -f bhaskera-activate.sh ]]; then
    source bhaskera-activate.sh
elif [[ -n "${BHASKERA_VENV:-}" ]]; then
    source "$BHASKERA_VENV/bin/activate"
elif [[ -f .venv/bin/activate ]]; then
    source .venv/bin/activate
else
    echo "No environment found: run setup.sh first (or set BHASKERA_VENV)" >&2; exit 1
fi

# =============================================================================
# NCCL transport — let NCCL auto-detect everything it can; only add what it
# cannot find on its own. Every value can be overridden from the environment.
# =============================================================================
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

if [[ -d /opt/amazon/efa ]] || fi_info -p efa &>/dev/null; then
    # AWS EFA: NCCL reaches EFA through the aws-ofi-nccl plugin.
    for d in /opt/amazon/ofi-nccl/lib /opt/aws-ofi-nccl/lib /opt/amazon/efa/lib; do
        [[ -d "$d" ]] && export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"
    done
    export FI_PROVIDER="${FI_PROVIDER:-efa}"
    export FI_EFA_USE_DEVICE_RDMA="${FI_EFA_USE_DEVICE_RDMA:-1}"
    echo "[NCCL] AWS EFA detected — using the OFI plugin"
elif grep -qs "ACTIVE" /sys/class/infiniband/*/ports/*/state; then
    # InfiniBand / RoCE: NCCL discovers all HCAs itself (multi-rail). Only
    # RoCE needs a GID index; set NCCL_IB_GID_INDEX yourself if required.
    echo "[NCCL] InfiniBand/RoCE port ACTIVE — NCCL will use all HCAs"
else
    echo "[NCCL] No EFA / InfiniBand found — NCCL uses TCP sockets"
    if [[ -z "${NCCL_SOCKET_IFNAME:-}" ]]; then
        ETH_IF=$(ip -o -4 route show to default 2>/dev/null | awk '{print $5}' | head -1)
        [[ -n "$ETH_IF" ]] && export NCCL_SOCKET_IFNAME="$ETH_IF"
    fi
fi
echo "[NCCL] NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-auto}  FI_PROVIDER=${FI_PROVIDER:-none}"

# =============================================================================
# Cluster shape
# =============================================================================
nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
nodes_array=($nodes)
head_node=${nodes_array[0]}

GPUS_PER_NODE="${SLURM_GPUS_ON_NODE:-${SLURM_GPUS_PER_NODE:-}}"
GPUS_PER_NODE="${GPUS_PER_NODE##*:}"            # "h100:8" → "8"
if [[ -z "$GPUS_PER_NODE" ]]; then
    GPUS_PER_NODE=$(srun --nodes=1 --ntasks=1 -w "$head_node" nvidia-smi -L | wc -l)
fi
WORKER_COUNT=$(( SLURM_NNODES * GPUS_PER_NODE ))

# Default config / worker count only if the caller did not pass them.
EXTRA_ARGS=("$@")
[[ " $* " == *" --num-workers "* || " $* " == *" --num-workers="* ]] || EXTRA_ARGS+=(--num-workers "$WORKER_COUNT")
[[ " $* " == *" --config "* || " $* " == *" --config="* ]] || { echo "pass --config <file>" >&2; exit 2; }

# Port derived from the job id so concurrent jobs on shared nodes don't clash.
port=$(( 6379 + (SLURM_JOB_ID % 1000) ))
head_ip=$(srun --nodes=1 --ntasks=1 -w "$head_node" hostname -I | awk '{print $1}')
export RAY_ADDRESS="${head_ip}:${port}"
export RAY_TMPDIR="/tmp/ray_${SLURM_JOB_ID}"
export RAY_raylet_start_wait_time_s=300

echo "========================================================"
echo "  Bhaskera Ray-on-SLURM"
echo "  Job        : $SLURM_JOB_ID"
echo "  Nodes      : $SLURM_NNODES  (head: $head_node / $head_ip)"
echo "  GPUs/node  : $GPUS_PER_NODE   total: $WORKER_COUNT"
echo "  Ray address: $RAY_ADDRESS"
echo "========================================================"

# =============================================================================
# Graceful stop — USR1 (--signal above, or `scancel --signal=B:USR1 <job>`) and
# TERM (preemption / scancel) create <checkpoint.save_dir>/STOP; training
# saves a checkpoint after its current step and exits with code 75. Rerun the
# same command (or add --requeue) to resume. TERM leaves only SLURM's
# KillWait (often 30 s) to save, so prefer the USR1 warning.
# =============================================================================
config_arg=""
for ((i = 1; i <= $#; i++)); do
    a="${!i}"
    if [[ "$a" == --config=* ]]; then config_arg="${a#--config=}"
    elif [[ "$a" == --config ]]; then j=$((i + 1)); config_arg="${!j}"; fi
done
SAVE_DIR=$(python -c "import sys; from bhaskera.config import load_config; print(load_config(sys.argv[1]).checkpoint.save_dir)" "$config_arg")
request_stop() {
    echo "[bhaskera] $1 received: training will checkpoint after its current step and stop"
    if [[ "$SAVE_DIR" == *"://"* ]]; then
        echo "[bhaskera] checkpoint.save_dir is a URI ($SAVE_DIR): no STOP file possible" >&2
    else
        mkdir -p "$SAVE_DIR" && touch "$SAVE_DIR/STOP"
    fi
}
trap 'request_stop USR1' USR1
trap 'request_stop TERM' TERM

# Background + wait: bash runs traps only between commands, and `wait`
# returns early (status > 128) when a trapped signal arrives.
set +e
srun --nodes="$SLURM_JOB_NUM_NODES" --ntasks="$SLURM_JOB_NUM_NODES" \
    ray symmetric-run \
        --address "$RAY_ADDRESS" \
        --min-nodes "$SLURM_JOB_NUM_NODES" \
        --num-cpus="$SLURM_CPUS_PER_TASK" \
        --num-gpus="$GPUS_PER_NODE" \
        --metrics-export-port=8080 \
        -- \
        python -m bhaskera.launcher.train "${EXTRA_ARGS[@]}" &
srun_pid=$!
while true; do
    wait "$srun_pid"; rc=$?
    kill -0 "$srun_pid" 2>/dev/null || break
done
exit "$rc"
