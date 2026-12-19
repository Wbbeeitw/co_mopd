set -eo pipefail
base=$(python -c 'import sys;print(sys.base_prefix)')
ulimit -v 8388608
ulimit -f 1048576
ulimit -u 30000
exec bwrap --unshare-all --share-net --die-with-parent --new-session --cap-drop ALL --clearenv \
 --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --symlink usr/bin /bin --ro-bind /etc/ld.so.cache /etc/ld.so.cache \
 --dev /dev --proc /proc --tmpfs /tmp --tmpfs /dev/shm --ro-bind "$base" "$base" --symlink "$base" "$(dirname "$(dirname "$(readlink "$PYTHON")")")" --ro-bind "$VIRTUAL_ENV" "$VIRTUAL_ENV" \
 --ro-bind "$PWD/miles" "$PWD/miles" --chdir /tmp --setenv PYTHONPATH "$PWD/miles" --setenv HOME /tmp --setenv PATH "$VIRTUAL_ENV/bin:/usr/bin:/bin" \
 --setenv CUDA_VISIBLE_DEVICES "" --setenv OPENBLAS_NUM_THREADS 1 --setenv OMP_NUM_THREADS 1 --setenv MKL_NUM_THREADS 1 --setenv PYTHONDONTWRITEBYTECODE 1 \
 "$PYTHON" -m uvicorn Uni_OPD_utils.outcome_reward.PRIME_code_server.judge_app:app --host 127.0.0.1 --port "$1" --workers 6 --log-level info --no-access-log
