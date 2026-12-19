set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source env.local train
export O=$PWD/outputs_4b_u64_reuse D=$PWD/experiments/u64
if [[ ${U64_REFRESH:-0} = 1 ]]; then export O="$PWD/outputs_4b_u64_refresh"; fi
export BASE_MODEL=$PWD/models/Qwen3.5-4B
export TEACHER_MATH=$PWD/models/DN-MOPD-Qwen3.5-4B-teacher-math
export TEACHER_CODE=$PWD/models/DN-MOPD-Qwen3.5-4B-teacher-code
export TEACHER_IF=$PWD/models/DN-MOPD-Qwen3.5-4B-teacher-if
source recipes/qwen3.5/common.sh
sanitize_env
unset ALL_PROXY all_proxy MOPD_HOOK_CONFIG RAY_ADDRESS
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$PWD/miles:$D RAY_USAGE_STATS_ENABLED=0 RAY_DEDUP_LOGS=0 RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES='' OPD_RM_MAX_INFLIGHT=96
ulimit -c 0
# CUDA 13 installs CCCL under include/cccl. TileLang's NVCC invocation lacks that search path.
if [[ -f /usr/local/cuda-13.3/include/cccl/cuda/atomic ]]; then
    export CUDA_HOME=/usr/local/cuda-13.3 CUDA_PATH=/usr/local/cuda-13.3
    export PATH="$CUDA_HOME/bin:$PATH"
    export NVCC_PREPEND_FLAGS="-I/usr/local/cuda-13.3/include/cccl"
fi
