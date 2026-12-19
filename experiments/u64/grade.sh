set -eo pipefail
gen=$1
if [[ "$gen" != */lcb_v*/* ]];then exec python -m eval.grade --gen "$gen" --workers 4;fi
base=$(python -c 'import sys;print(sys.base_prefix)')
ulimit -Ss 524288
exec bwrap --unshare-all --die-with-parent --new-session --cap-drop ALL --clearenv --ro-bind /usr /usr \
 --symlink usr/lib /lib --symlink usr/lib64 /lib64 --symlink usr/bin /bin --ro-bind /etc/ld.so.cache /etc/ld.so.cache \
 --dev /dev --proc /proc --tmpfs /tmp --tmpfs /dev/shm --ro-bind "$base" "$base" --ro-bind "$VIRTUAL_ENV" "$VIRTUAL_ENV" \
 --ro-bind "$PWD/eval" "$PWD/eval" --bind "$gen" "$gen" --ro-bind "$gen/raw" "$gen/raw" --ro-bind "$gen/MANIFEST.json" "$gen/MANIFEST.json" \
 --chdir "$PWD" --setenv HOME /tmp --setenv PATH "$VIRTUAL_ENV/bin:/usr/bin:/bin" --setenv PYTHONDONTWRITEBYTECODE 1 \
 --setenv CUDA_VISIBLE_DEVICES "" --setenv OPENBLAS_NUM_THREADS 1 --setenv OMP_NUM_THREADS 1 --setenv LANG C.UTF-8 \
 --setenv MALLOC_MMAP_THRESHOLD_ 8388608 --setenv MALLOC_TOP_PAD_ 2097152 "$PYTHON" -m eval.grade --gen "$gen" --workers 4
