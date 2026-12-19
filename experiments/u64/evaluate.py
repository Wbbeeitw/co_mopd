import time, sys, os, queue, subprocess as sp, concurrent.futures as cf
from pathlib import Path
from eval.protocol import SUITES, SIX
from eval.generate import shard_starts
from services import check_free, O, D


def full(m, s, k):
    p = SUITES[s]
    starts = shard_starts(p.problems, p.chunk, p.shards, k)
    f = O / m / "eval" / s / "cap16384"
    return all(
        (f / "raw" / f"{i:04d}.json").is_file()
        and (f / "token_ids" / f"{i:04d}.npz").is_file()
        for i in starts
    )


def grade(m, s):
    folder = O / m / "eval" / s / "cap16384"
    with (folder / "grade.log").open("ab") as f:
        sp.run(
            ["bash", str(D / "grade.sh"), str(folder)],
            stdout=f,
            stderr=sp.STDOUT,
            check=True,
        )
    assert (folder / "summary.json").exists()
    print(time.ctime(), m, s, "graded")


def evaluate(m, gpus, cpu, cpu_only=False):
    jobs = queue.Queue()
    for s in SIX:
        for k in range(SUITES[s].shards):
            if not full(m, s, k):
                jobs.put((s, k))

    if cpu_only and not jobs.empty():
        raise RuntimeError("Generation previously completed, but files are now missing")
    if not jobs.empty():
        check_free(gpus)

    def worker(g):
        while True:
            try:
                s, k = jobs.get_nowait()
            except queue.Empty:
                return
            check_free([g])
            folder = O / m / "eval" / s / "cap16384"
            folder.mkdir(parents=True, exist_ok=True)
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=str(g),
                VLLM_WORKER_MULTIPROC_METHOD="spawn",
                VLLM_PORT=str(26001 + 100 * g),
                VLLM_CACHE_ROOT=str(O / f".cache/vllm{g}"),
                TRITON_CACHE_DIR=str(O / f".cache/triton{g}"),
            )
            print(time.ctime(), m, s, k, g, "generating")
            with (folder / f"gen{k}.log").open("ab") as f:
                sp.run(
                    [
                        sys.executable,
                        str(D / "eval_ids.py"),
                        "--model",
                        str(O / m / "U64"),
                        "--name",
                        m,
                        "--suite",
                        s,
                        "--shard",
                        str(k),
                        "--out",
                        str(folder),
                        "--max-tokens",
                        "16384",
                    ],
                    env=env,
                    stdout=f,
                    stderr=sp.STDOUT,
                    check=True,
                )
            assert full(m, s, k)

    if not jobs.empty():
        with cf.ThreadPoolExecutor(len(gpus)) as pool:
            list(pool.map(worker, gpus))
    return [cpu.submit(grade, m, s) for s in SIX]


def main(phase):
    if os.getenv("U64_REFRESH") == "1":
        assert O.name == "outputs_4b_u64_refresh" and phase in ("R2", "R4", "R8", "R16", "R32")
        lane = int(os.environ["U64_EVAL_LANE"])
        assert lane in (1, 2)
        models, gpus, output = (phase,), range(4*(lane-1), 4*lane), O / phase
    elif phase == "pair":
        models, gpus, output = ("R1", "R2"), range(8), O / "pair"
    elif phase in ("R4", "R8", "R16", "R32"):
        assert (O / "pair/complete").exists()
        if phase in ("R16", "R32"):
            assert (O / "through_r8/complete").exists()
        models = (phase,)
        gpus = range(4) if phase in ("R4", "R16") else range(4, 8)
        output = O / phase
    elif phase == "tail":
        assert (O / "pair/complete").exists()
        models, gpus, output = ("R4", "R8", "R16", "R32"), range(4), O
    else:
        raise ValueError(phase)
    output.mkdir(exist_ok=True)
    marker = output / "generation.done"
    for m in models:
        assert (O / m / "success").is_file() and (
            O / m / "U64/model.safetensors.index.json"
        ).is_file()
    tasks = []
    with cf.ThreadPoolExecutor(3) as cpu:
        for m in models:
            tasks.extend(evaluate(m, gpus, cpu, marker.exists()))
        if not marker.exists():
            check_free(gpus)
            marker.touch()
            print(time.ctime(), "generation finished, GPUs released", phase)
        for t in tasks:
            t.result()


if __name__ == "__main__":
    main(sys.argv[1])
