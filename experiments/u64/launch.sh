#!/usr/bin/env bash
# Start a fresh scan from an idle node, or run an individual stage in tmux.
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
mkdir -p "$O"
case "$1" in
    prepare)
        python "$D/run.py" dry >"$O/dry.log"
        python "$D/scheduler_test.py" >"$O/scheduler.log" 2>&1
        ;;
    teachers)
        lane=${2:?lane 1 or 2}
        [[ $lane = 1 || $lane = 2 ]]
        dir="$O/lane$lane"
        mkdir -p "$dir"
        [[ ! -f "$dir/stop" ]] || { echo "Check the prior run before restarting."; exit 1; }
        recipe server-files --method label --math "$TEACHER_MATH" --code "$TEACHER_CODE" --ifeval "$TEACHER_IF" --out-dir "$dir"
        if [[ $lane = 2 ]];then sed -i 's/:1314/:1324/g' "$dir/teacher_server_list.json";fi
        exec python "$D/services.py" "$lane" >"$dir/services.log" 2>&1
        ;;
    smoke)
        [[ ! -d "$O/smokeR1" && ! -d "$O/smokeR2" ]]
        exec python "$D/run.py" smoke >"$O/smoke.log" 2>&1
        ;;
    scan)
        [[ -f "$O/selftest.pass" ]] || exit 1
        exec python "$D/pipeline.py" >>"$O/pipeline.log" 2>&1
        ;;
    *) echo 'Usage: launch.sh prepare | teachers 1 | teachers 2 | smoke | scan' >&2; exit 2 ;;
esac
