"""Refresh sweep: pair R2 and R4 first, then claim the next group after each evaluation."""
import threading
from collections import deque
import concurrent.futures as cf
import fcntl
import json
import os
import subprocess as sp
import sys
from pathlib import Path

from pipeline import release, train_lane, wait_free, check_runs
from run import argv, log, verify, O, D

ALL = (1, 2, 4, 8, 16, 32)
INITIAL = {1: 2, 2: 4}
PENDING = deque((8, 16, 32))
QUEUE_LOCK = threading.Lock()


def verified(l, r):
    folder = O / f"R{r}"
    check_runs((1, r))
    train_lane_id = l
    assert json.loads((folder / "argv.json").read_text()) == argv(train_lane_id, r, False)[1]


def evaluate(l, r):
    folder = O / f"R{r}"
    verified(l, r)
    if (folder / "evaluation.done").exists():
        return
    wait_free(range((l-1)*4, l*4))
    log("EVAL START", l, r)
    with (folder / "eval.log").open("ab") as f:
        sp.run(["bash", str(D/"evaluate.sh"), f"R{r}"], env=dict(os.environ, U64_EVAL_LANE=str(l)),
               stdout=f, stderr=sp.STDOUT, check=True)
    scores = {p.parents[1].name: json.loads(p.read_text()) for p in folder.glob("eval/*/cap16384/summary.json")}
    assert len(scores) == 6 and all(not x["subset"] for x in scores.values())
    (folder / "evaluation.done").touch()
    log("EVAL DONE", l, r, {k: v["mean_pass1"] for k, v in scores.items()})


def lane(l):
    r = INITIAL[l]
    log("ASSIGNED", l, r)
    train_lane(l, (r,))
    evaluate(l, r)
    while True:
        with QUEUE_LOCK:
            if not PENDING:
                return
            r = PENDING.popleft()
            assert not (O/f"R{r}").exists()
            log("ASSIGNED", l, r)
        train_lane(l, (r,))
        evaluate(l, r)


def main():
    assert os.environ.get("U64_REFRESH") == "1" and O.name == "outputs_4b_u64_refresh"
    assert (O/"selftest.pass").is_file() and "SCHEDULER PASS" in (O/"scheduler.log").read_text()
    assert verify(1, 1, True) == verify(2, 2, True)
    assert (O/"R1").resolve() == (O.parent/"outputs_4b_u64_reuse/R1").resolve()
    check_runs((1,))
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        return
    if len(sys.argv) > 1:
        raise SystemExit("Usage: refresh.py [check]")
    for l in (1, 2):
        release(l)
    with cf.ThreadPoolExecutor(2) as pool:
        tasks = [pool.submit(lane, l) for l in (1, 2)]
        for future in cf.as_completed(tasks):
            future.result()
    check_runs(ALL)
    assert all((O/f"R{r}/evaluation.done").is_file() for r in ALL[1:])
    sp.run(["bash", str(D/"evaluate.sh"), "refresh_merge"], check=True)
    summary = json.loads((O/"summary.json").read_text())
    assert all(len(summary[f"R{r}"]["health"]) == 6 for r in ALL)
    (O/"complete").touch()
    log("REFRESH COMPLETE")


if __name__ == "__main__":
    with (O/"queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
