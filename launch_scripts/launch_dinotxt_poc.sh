#!/usr/bin/env bash
#SBATCH --job-name=dinotxt_poc
#SBATCH --output=dinotxt_poc_%j.out
#SBATCH --error=dinotxt_poc_%j.err
#SBATCH --nodelist=a768-l40s-05
#SBATCH --partition=prioritized
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONTAINER="${SCRIPT_DIR}/pytorch22.04.sif"

CUDA_BIND=""
if [ -d "/usr/local/cuda" ]; then
    CUDA_BIND="--bind /usr/local/cuda"
    export CUDA_HOME="/usr/local/cuda"
    export LD_LIBRARY_PATH="/usr/local/cuda/lib64:$LD_LIBRARY_PATH"
    export PATH="/usr/local/cuda/bin:$PATH"
fi

echo "Job ID  : $SLURM_JOB_ID"
echo "Node    : $SLURMD_NODENAME"
echo "GPU(s)  : $CUDA_VISIBLE_DEVICES"
echo "Started : $(date)"
echo "---"

singularity exec --nv \
    $CUDA_BIND \
    "${CONTAINER}" \
    python3 "${SCRIPT_DIR}/dinotxt_poc.py"

echo "---"
echo "Finished : $(date)"
