#!/bin/bash
#SBATCH --job-name=isc_native
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/gpfs/JORDANAT/mg9965/FalseMemoryISC-CI/logs/isc_native_%j.out
#SBATCH --error=/scratch/gpfs/JORDANAT/mg9965/FalseMemoryISC-CI/logs/isc_native_%j.err

set -eo pipefail
PROJECT_DIR=${PROJECT_DIR:-/scratch/gpfs/JORDANAT/mg9965/FalseMemoryISC-CI/LLM_judge_item_expansion}
CONDA_ENV=${CONDA_ENV:-PromptControlText}
PIPELINE_STAGE=${PIPELINE_STAGE:-plan}
CONDITIONS=${CONDITIONS:-human}
ALLOW_UNREVIEWED=${ALLOW_UNREVIEWED:-0}
SEED=${SEED:-}
OUTPUT_DIR=${OUTPUT_DIR:-}
cd "$PROJECT_DIR"
module load anaconda3/2025.6
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/isc-native-matplotlib"
python ISC-CI_LLM_validation/run_semantic_inputs.py --install
python ISC-CI_LLM_validation/run_semantic_inputs.py --install \
    --manifest ISC-CI_LLM_validation/configs/isc_native_metadata.json \
    --bundle ISC-CI_LLM_validation/inputs/isc_native_metadata.tar.gz
ARGS=(--stage "$PIPELINE_STAGE")
if [ -n "$SEED" ]; then ARGS+=(--seed "$SEED"); fi
if [ -n "$OUTPUT_DIR" ]; then ARGS+=(--output-dir "$OUTPUT_DIR"); fi
if [ "$PIPELINE_STAGE" = train ] || [ "$PIPELINE_STAGE" = all ]; then
    if [ "$CONDITIONS" != all ]; then
        read -ra SELECTED <<< "$CONDITIONS"
        ARGS+=(--conditions "${SELECTED[@]}")
    fi
    if [ "$ALLOW_UNREVIEWED" = 1 ]; then ARGS+=(--allow-unreviewed); fi
fi
# One explicit ISC-only stage. No Qwen server or downstream training is launched.
python ISC-CI_LLM_validation/run_semantic_retraining.py "${ARGS[@]}"
