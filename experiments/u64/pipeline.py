"""Shared lane helpers and the original sequential schedule."""
import concurrent.futures as cf
import fcntl
import json
import os
import select
import subprocess as sp
import sys
import time
from pathlib import Path

from run import verify, train, judge, log, O, D, check_free, stop, healthy, wait_ready

PAIR = (1, 2)
TAIL = (4, 8, 16, 32)


def release(l):
    lane = O / f"lane{l}"
    (lane / "stop").touch()
    if (lane / "judge.tag").exists():
        stop((lane / "judge.tag").read_text().strip())
    deadline = time.monotonic() + 90
    if (lane / "services.pid").exists():
        while time.monotonic() < deadline:
            try:
                os.kill(int((lane / "services.pid").read_text()), 0)
            except ProcessLookupError:
                break
            time.sleep(5)
        else:
            stop((lane / "services.tag").read_text().strip())


def wait_free(indices):
    def ready():
        try:
            check_free(indices)
        except AssertionError:
            return False
        return True
    wait_ready(ready, [], 180)


def lane(l, groups):
    try:
        wait_ready(lambda: healthy(l), [], 1200)
        judge(l)
        for r in groups:
            folder = O / f"R{r}"
            if folder.exists() and not (folder / "success").exists() and any(folder.iterdir()):
                raise RuntimeError(f"partial run in {folder}, inspect before resuming")
            train(l, r, False)
    finally:
        release(l)


def check_runs(groups):
    reference = None
    for r in groups:
        folder = O / f"R{r}"
        assert (folder / "success").is_file()
        assert all(json.loads(x)["rc"] == 0 for x in (folder / "wall.jsonl").read_text().splitlines())
        hf = folder / "U64"
        index = json.loads((hf / "model.safetensors.index.json").read_text())
        assert (hf / "config.json").stat().st_size and index["weight_map"]
        assert all((hf / name).stat().st_size > 0 for name in set(index["weight_map"].values()))
        hashes = verify(2 if r == 2 else 1, r, False)
        if r == 1:
            reference = hashes
        assert hashes == reference[:64 // r]
    log("VERIFIED U64", groups)


def wait_previous():
    # Use an event from the kernel rather than polling the training loop.
    path = O / "dispatch/supervisor.pid"
    pid = int(path.read_text())
    fd = os.pidfd_open(pid)
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        assert os.fsencode(D / "pipeline.py") in cmd and pid != os.getpid()
        log("WAITING for pair supervisor", pid)
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        poller.poll()
    finally:
        os.close(fd)
    assert (O / "dispatch/pair.handoff").exists(), "R2 handoff missing"
    assert not any((O / f"R{r}").exists() for r in TAIL)
    log("PLANNED HANDOFF RECEIVED")
    path.unlink()
    hook = Path("recipes/qwen3.5/export_hf.sh")
    marker = b"\n# U64 pair handoff:"
    orig = sp.check_output(["git", "show", "HEAD:" + str(hook)])
    content = hook.read_bytes()
    if content.startswith(orig + marker) and content[len(orig):] == (O / "dispatch/handoff.txt").read_bytes():
        hook.write_bytes(orig)
        (O / "dispatch/handoff.txt").unlink()


def eval_phase(phase):
    log("EVAL START", phase)
    sp.run(["bash", str(D / "evaluate.sh"), phase], check=True)
    root = O / "pair" if phase == "pair" else O
    summary = json.loads((root / "summary.json").read_text())
    assert (root / "report.md").is_file()
    for r in (PAIR if phase == "pair" else PAIR + TAIL):
        assert len(summary[f"R{r}"]["health"]) == 6
    (root / "complete").touch()
    log("EVAL DONE", phase, root)


def train_lane(l, groups):
    assert l in (1, 2)
    gpus = range(4*(l-1), 4*l)
    wait_free(gpus)
    directory = O / f"lane{l}"
    assert (directory / "stop").is_file()
    (directory / "stop").unlink()
    (directory / "services.pid").unlink(missing_ok=True)
    proc = sp.Popen(["bash", str(D / "launch.sh"), "teachers", str(l)], start_new_session=True)
    try:
        wait_ready(lambda: healthy(l), [proc], 1200)
        lane(l, groups)
    finally:
        (directory / "stop").touch()
        proc.wait(timeout=120)
    assert proc.returncode == 0
    wait_free(gpus)


def run(mode):
    assert (O / "selftest.pass").exists()
    assert "SCHEDULER PASS" in (O / "scheduler.log").read_text()
    assert verify(1, 1, True) == verify(2, 2, True)
    if mode == "handoff":
        wait_previous()
    elif mode == "fresh":
        with cf.ThreadPoolExecutor(2) as pool:
            list(pool.map(lane, PAIR, [(1,), (2,)]))
    check_runs(PAIR)
    if not (O / "pair/complete").exists():
        assert mode != "tail"
        if not (O / "pair/generation.done").exists():
            wait_free(range(8))
        eval_phase("pair")
    log("FRONT FOUR ONLY from now on")
    if not all((O / f"R{r}/success").is_file() for r in TAIL):
        train_lane(1, TAIL)
    check_runs(PAIR + TAIL)
    if not (O / "complete").exists():
        eval_phase("tail")
    log("ALL COMPLETE")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "fresh"
    assert mode in ("fresh", "handoff", "resume", "tail")
    with (O / "phases.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(mode)
