set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source env.local eval
export O=$PWD/outputs_4b_u64_reuse D=$PWD/experiments/u64
if [[ ${U64_REFRESH:-0} = 1 ]]; then export O="$PWD/outputs_4b_u64_refresh"; fi
export PYTHONPATH="$PWD:$D" CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
ulimit -c 0
phase=${1:?pair, tail, R4, R8, R16, R32, through_r8 or merge}
case "$phase" in
    pair|tail)
        python "$D/evaluate.py" "$phase"
        python "$D/report.py" "$phase"
        ;;
    refresh_merge)
        [[ ${U64_REFRESH:-0} = 1 ]]
        python "$D/report.py" tail
        ;;
    R2|R4|R8|R16|R32)
        if [[ ${U64_REFRESH:-0} = 1 && ! -e "$O/states/$phase.done" ]]; then
            # The CPU probe reads the verified export independently of vLLM sampling.
            mkdir -p "$O/states"
            session="refresh_states_$phase"
            if ! tmux has-session -t "=$session" 2>/dev/null; then
                tmux new-session -d -s "$session" -c "$PWD" \
                    "bash '$D/states.sh' '$phase' >>'$O/states/$phase.log' 2>&1" \
                    || echo "State probe launch failed for $phase" >&2
            fi
        fi
        python "$D/evaluate.py" "$phase"
        ;;
    through_r8)
        [[ -f "$O/R4/evaluation.done" && -f "$O/R8/evaluation.done" ]]
        python "$D/report.py" through_r8
        ;;
    merge)
        [[ -f "$O/through_r8/complete" && -f "$O/R16/evaluation.done" && -f "$O/R32/evaluation.done" ]]
        python "$D/report.py" tail
        ;;
    *) exit 2 ;;
esac
