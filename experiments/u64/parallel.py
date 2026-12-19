"""Evaluate each of R4/R8 immediately on its own four GPUs. Gate R16/R32 on both results."""
import concurrent.futures as cf
import fcntl
import json
import os
from pathlib import Path
import select
import subprocess as sp
import sys

from pipeline import check_runs, log, wait_free, train_lane, O, D, PAIR, TAIL
from run import argv

EARLY = (4, 8)
LATE = (16, 32)


def wait_lane(l, pid):
    fd = os.pidfd_open(pid)
    try:
        proc = Path(f"/proc/{pid}")
        cmd = (proc / "cmdline").read_bytes()
        expected = b"pipeline.py" if l == 1 else b"lane(2,(8,32))"
        assert expected in cmd and (proc / "cwd").resolve() == Path.cwd()
        log("Waiting for verified export and shutdown", l, pid)
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        poller.poll()
    finally:
        os.close(fd)
    assert (O / f"R{EARLY[l-1]}/handoff").is_file(), f"unexpected lane {l} exit"


def clean_bridge():
    hook = O / "dispatch/early.hook"
    if not hook.exists():
        return
    script = Path("recipes/qwen3.5/export_hf.sh")
    base = sp.check_output(["git", "show", "HEAD:" + str(script)])
    if script.read_bytes() == base + hook.read_bytes():
        tmp = script.with_suffix(".restore")
        tmp.write_bytes(base)
        tmp.chmod(script.stat().st_mode)
        tmp.replace(script)
        hook.unlink()
        log("Removed the temporary export handoff")
    else:
        log("Export script changed independently, leaving it untouched")


def single(l, r, pid):
    path = O / f"R{r}"
    if pid:
        wait_lane(l, pid)
    if not (path / "success").is_file():
        if r not in LATE or not (O / "through_r8/complete").is_file():
            raise RuntimeError(f"R{r} not ready for evaluation")
        if path.exists() and any(path.iterdir()):
            raise RuntimeError(f"R{r} contains a partial run, inspect first")
        train_lane(l, (r,))
    check_runs(PAIR + (r,))
    assert json.loads((path / "argv.json").read_text()) == argv(l, r, False)[1]
    if not (path / "evaluation.done").exists():
        if not (path / "generation.done").exists():
            wait_free(range((l-1)*4, l*4))
        log("EVAL START", l, r)
        with (path / "eval.log").open("ab") as f:
            sp.run(["bash", str(D/"evaluate.sh"), f"R{r}"], stdout=f, stderr=sp.STDOUT, check=True)
        summaries = list((path / "eval").glob("*/cap16384/summary.json"))
        assert len(summaries) == 6 and all(not json.loads(f.read_text())["subset"] for f in summaries)
        (path / "evaluation.done").touch()
    log("EVAL DONE", l, r)


def stage(groups, pids):
    with cf.ThreadPoolExecutor(2) as pool:
        tasks = [pool.submit(single, l, r, pid) for l, (r, pid) in enumerate(zip(groups, pids, strict=True), 1)]
        for task in cf.as_completed(tasks):
            task.result()


def summarize(early):
    groups = PAIR + (EARLY if early else TAIL)
    check_runs(groups)
    base = O / "through_r8" if early else O
    base.mkdir(exist_ok=True)
    sp.run(["bash", str(D/"evaluate.sh"), "through_r8" if early else "merge"], check=True)
    summary = json.loads((base/"summary.json").read_text())
    assert (base/"report.md").stat().st_size
    for r in groups:
        assert len(summary[f"R{r}"]["health"]) == 6
    (base/"complete").touch()
    log("REPORT VERIFIED", groups)


def dispatch(pids):
    assert (O/"pair/complete").exists()
    if not (O/"through_r8/complete").exists():
        stage(EARLY, pids)
        clean_bridge()
        summarize(True)
    if not (O/"complete").exists():
        stage(LATE, (0, 0))
        summarize(False)
    log("ALL COMPLETE")


if __name__ == "__main__":
    with (O/"parallel.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert len(sys.argv) == 3
        dispatch(list(map(int, sys.argv[1:])))
