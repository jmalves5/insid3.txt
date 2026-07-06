#!/usr/bin/env bash
#SBATCH --job-name=insid3_text_seg
#SBATCH --output=insid3_text_seg_%j.out
#SBATCH --error=insid3_text_seg_%j.err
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

singularity exec --nv $CUDA_BIND "${CONTAINER}" \
    python3 -c "import ftfy, regex" 2>/dev/null \
    || singularity exec --nv $CUDA_BIND "${CONTAINER}" \
       pip install --user ftfy regex

singularity exec --nv \
    $CUDA_BIND \
    "${CONTAINER}" \
    python3 "${SCRIPT_DIR}/insid3_text_seg.py"

echo "---"
echo "Finished : $(date)"
