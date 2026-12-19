import concurrent.futures as cf
import os, sys, json, time, subprocess as sp, math
from pathlib import Path
from services import check_free, check_ports, healthy, launch, stop, O, D
import urllib.request as http

root = Path.cwd()
py = sys.executable
ip = sp.check_output(["hostname", "-I"], text=True).split()[0]


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def argv(l, r, smoke):
    run = O / (("smoke" if smoke else "") + f"R{r}")
    n = 1 if smoke else 64 // r
    cmd = [
        py,
        "recipes/qwen3.5/lib/recipe.py",
        "student-argv",
        "--method",
        "label",
        "--size",
        "4b",
        "--seed",
        "42",
        "--updates",
        str(n),
        "--student",
        os.environ["BASE_MODEL"],
        "--data",
        str(root / "data/student/train_3domain.jsonl"),
        "--save",
        str(run / "ckpt"),
    ]
    args = sp.check_output(cmd, text=True).splitlines()

    def setarg(k, v):
        if k in args:
            args[args.index(k) + 1] = str(v)
        else:
            args.extend([k, str(v)])

    for k in ("--actor-num-gpus-per-node", "--num-gpus-per-node", "--rollout-num-gpus"):
        setarg(k, 2)
    setarg("--save-interval", 32 if r == 1 and not smoke else n)
    # The recipe clamps warmup to rollout count - 1. Here it is in optimizer units.
    setarg("--lr-warmup-iters", 5)
    for k, v in [
        ("ppo-epochs", r),
        ("log-probs-chunk-size", 2048),
        ("seed", 1234),
        ("rollout-top-p", 1.0),
        ("eps-clip", 0.2),
        ("eps-clip-high", 0.2),
        ("sglang-router-port", 14200 + l),
    ]:
        setarg("--" + k, v)
    args.append("--gradient-checkpointing")
    if os.getenv("U64_REFRESH") == "1" and r > 1:
        args.append("--refresh-opd-advantage")
    if smoke:
        for k, v in [
            ("rollout-batch-size", 8),
            ("n-samples-per-prompt", 2),
            ("global-batch-size", 16),
            ("rollout-max-response-len", 256),
            ("lr-warmup-iters", 0),
            ("lr", 1e-5),
        ]:
            setarg("--" + k, v)
        i = args.index("--save-interval")
        del args[i : i + 2]
        # Avoid checkpoint IO in the one-batch optimizer test.
        for key in ("--load", "--save"):
            i = args.index(key)
            del args[i : i + 2]
    assert int(args[args.index("--num-rollout") + 1]) * r == (r if smoke else 64)
    assert "--balance-data" in args and "--apply-chat-template" in args
    return run, args


def events(run):
    return [json.loads(x) for x in (run / "events.jsonl").read_text().splitlines()]


def verify(l, r, smoke):
    run, args = argv(l, r, smoke)
    ev = events(run)
    u = [e["metrics"] for e in ev if e["kind"] == "update"]
    n = r if smoke else 64
    assert len(u) == n, (len(u), n)
    a = [e for e in ev if e["kind"] == "prompts"]
    assert len(a) == n // r and all(e["samples"] == (16 if smoke else 512) for e in a)
    assert len([e for e in ev if e["kind"] == "teacher"]) == sum(
        e["samples"] for e in a
    )
    for j, m in enumerate(u):
        assert all(math.isfinite(v) for v in m.values()), m
        assert (
            m["train/step"],
            m["train/ppo_epoch"],
            m["train/optimizer_step"],
            m["train/rollout_id"],
        ) == (j, j % r + 1, j + 1, j // r), m
        assert (
            abs(m["train/lr_used"] - (1e-5 if smoke else 1e-6 * min(j / 5, 1))) < 1e-12
        )
    if "--refresh-opd-advantage" in args:
        assert all("train/adv_refresh_mae" in row for row in u)
        if smoke:
            assert u[0]["train/adv_refresh_mae"] < 1e-5 and u[1]["train/adv_refresh_mae"] > 0, u
    if smoke:
        log("SMOKE", r, u)
        assert (
            abs(u[0]["train/ppo_kl"]) < 1e-5
            and u[0]["train/pg_clipfrac"] == 0
            and u[0]["train/grad_norm"] > 0
        )
        if r == 2:
            assert (
                u[1]["train/ppo_kl"] > 0
                and u[1]["train/ratio_mae"] > 0
                and u[1]["train/ppo_kl_k3"] > 0
            )
    else:
        ckpts = sorted(
            int(p.parent.name.split("_")[1])
            for p in (run / "ckpt").glob("iter_*/meta.json")
        )
        assert ckpts == ([32, 64] if r == 1 else [64 // r]), ckpts
        for n in ckpts:
            meta = json.loads((run / "ckpt" / f"iter_{n:07d}" / "meta.json").read_text())
            assert meta["global_step"] == n * r and meta["world_size"] == 2, meta
    return [x["hashes"] for x in a]


def wait_ready(fn, processes, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if any(x.poll() is not None for x in processes):
            raise RuntimeError("process failed before ready")
        try:
            if fn():
                return
        except (OSError, sp.TimeoutExpired):
            pass
        time.sleep(4)
    raise TimeoutError(str(fn))


def judge(l):
    lane = O / f"lane{l}"
    port = 17580 + l
    ep = f"127.0.0.1:{port}"
    (lane / "endpoints.json").write_text(json.dumps([ep]))
    check_ports([port])
    tag = f"u64-judge-{l}-{time.time_ns()}"
    (lane / "judge.tag").write_text(tag)
    p = launch(
        ["bash", str(D / "judge.sh"), str(port)], os.environ, lane / "judge.log", tag
    )
    wait_ready(
        lambda: http.urlopen("http://" + ep + "/health", timeout=5).status == 200,
        [p],
        180,
    )
    sp.run([py, "recipes/qwen3.5/lib/judge_check.py", "--ep", ep], check=True)
    log("judge ready", l)


def train(l, r, smoke):
    lane = O / f"lane{l}"
    run, args = argv(l, r, smoke)
    gp = (0, 1) if l == 1 else (4, 5)
    check_free(gp)
    wait_ready(lambda: healthy(l), [], 1200)
    port = 6379 + 10 * (l - 1)
    b = 22000 + (l - 1) * 2000
    def ports_available():
        # Ray's detached dashboard/runtime-env agents can outlive the head briefly.
        check_ports([port, 14200 + l, *range(b, b + 8)])
        return True

    wait_ready(ports_available, [], 180)
    tmp = f"/tmp/ray_u64_lane{l}"
    if os.getenv("U64_REFRESH") == "1":
        tmp = f"/tmp/ray_fresh64_l{l}"
    tag = f"u64-ray-{l}-{time.time_ns()}"
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=",".join(map(str, gp)),
        RAY_TMPDIR=tmp,
        MILES_REUSE_TRACE=str(run / "events.jsonl"),
        MILES_ENGINE_START_PORT=str(15000 + 1000 * (l - 1)),
        OPD_TEACHER_SERVER_LIST=str(lane / "teacher_server_list.json"),
        OPD_TEACHER_SERVER_MAP=str(lane / "teacher_server_map.json"),
        CODE_JUDGE_ENDPOINTS=str(lane / "endpoints.json"),
        RAY_memory_monitor_refresh_ms="1000",
        no_proxy="*",
        NO_PROXY="*",
    )
    run.mkdir(exist_ok=True)
    if (run / "success").exists():
        verify(l, r, smoke)
        return
    (run / "argv.json").write_text(json.dumps(args, indent=2))
    (run / "ray.tag").write_text(tag)
    cmd = [
        "ray",
        "start",
        "--head",
        "--block",
        "--include-dashboard=false",
        "--disable-usage-stats",
        "--node-ip-address",
        ip,
        "--port",
        str(port),
        "--num-gpus",
        "2",
        "--num-cpus",
        "60",
        "--object-store-memory",
        "17179869184",
        "--temp-dir",
        tmp,
        "--min-worker-port",
        str(b + 100),
        "--max-worker-port",
        str(b + 899),
    ]
    for i, k in enumerate(
        (
            "ray-client-server-port",
            "node-manager-port",
            "object-manager-port",
            "dashboard-port",
            "dashboard-agent-listen-port",
            "dashboard-agent-grpc-port",
            "runtime-env-agent-port",
            "metrics-export-port",
        )
    ):
        cmd.extend(["--" + k, str(b + i)])
    addr = f"{ip}:{port}"
    try:
        log("starting", run, addr)
        head = launch(cmd, env, run / "ray.log", tag)

        def ray_ready():
            if time.monotonic() - beg < 5:
                return False
            return (
                sp.run(
                    ["ray", "status", "--address", addr],
                    env=env,
                    stdout=sp.DEVNULL,
                    stderr=sp.DEVNULL,
                    timeout=35,
                ).returncode
                == 0
            )

        beg = time.monotonic()
        wait_ready(ray_ready, [head], 160)
        env.update(RAY_ADDRESS=addr, U64_SERVICE=tag)
        with (run / "train.log").open("ab") as out:
            started = time.monotonic()
            log("training", run)
            rc = sp.run(
                [py, "-u", "Uni_OPD_utils/ray_launcher.py", "train.py", *args],
                cwd=root / "miles",
                env=env,
                stdout=out,
                stderr=sp.STDOUT,
            ).returncode
            ended = time.monotonic()
        with (run / "wall.jsonl").open("a") as f:
            f.write(json.dumps(dict(start=started, end=ended, rc=rc)) + "\n")
        if rc:
            raise RuntimeError(f"{run}: trainer exit {rc}")
        verify(l, r, smoke)
    finally:
        stop(tag)
        wait_ready(ports_available, [], 180)
    if not smoke:
        sp.run(
            [
                "bash",
                "recipes/qwen3.5/export_hf.sh",
                str(run / "ckpt"),
                str(64 // r),
                "4b",
                str(run / "U64"),
            ],
            check=True,
        )
    (run / "success").touch()
    log("complete", run)


def test():
    assert "SCHEDULER PASS" in (O / "scheduler.log").read_text()
    with cf.ThreadPoolExecutor(2) as pool:
        list(pool.map(judge, [1, 2]))
        list(pool.map(lambda l: train(l, l, True), [1, 2]))
    assert verify(1, 1, True) == verify(2, 2, True)
    (O / "selftest.pass").touch()


if __name__ == "__main__":
    if sys.argv[1] == "smoke":
        test()
    if sys.argv[1] == "dry":
        for r in (1, 2, 4, 8, 16, 32):
            run, args = argv(1 if r == 1 else 2, r, False)
            print(run, " ".join(args))
