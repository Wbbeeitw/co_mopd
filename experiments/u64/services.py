import os, sys, time, psutil, json, signal, socket, subprocess as sp
from pathlib import Path
import urllib.request as http

O = Path(os.environ["O"])
D = Path(os.environ["D"])


def check_free(indices):
    rows = sp.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,uuid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    procs = sp.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
        text=True,
    )
    print(rows, procs, flush=True)
    assert len(rows.splitlines()) == 8
    for row in rows.splitlines():
        i, v, uuid = map(str.strip, row.split(","))
        if int(i) in indices:
            assert int(v) < 100 and uuid not in procs, (i, v)


def check_ports(ports):
    for p in ports:
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("", p))


def launch(cmd, env, path, tag):
    with open(path, "ab") as f:
        return sp.Popen(
            cmd,
            env=dict(env, U64_SERVICE=tag),
            stdout=f,
            stderr=sp.STDOUT,
            start_new_session=True,
        )


def stop(tag):
    # A unique inherited marker also identifies descendants that detached from the group.
    def targets():
        for p in psutil.process_iter(["pid", "username"]):
            if p.info["username"] != os.getenv("USER", "ubuntu"):
                continue
            try:
                if p.environ().get("U64_SERVICE") == tag:
                    yield p
            except (psutil.Error, PermissionError):
                pass

    for sig in [signal.SIGTERM, signal.SIGKILL]:
        owned = list(targets())
        for p in owned:
            try:
                p.send_signal(sig)
            except psutil.Error:
                pass
        psutil.wait_procs(owned, timeout=18)
    if list(targets()):
        raise RuntimeError(tag + " still alive")


def config(l):
    lane = O / f"lane{l}"
    lane.mkdir(exist_ok=True)
    cfg = {"math": (2, 1), "code": (2, 2), "if": (3, 0)}
    return [
        (
            name,
            gpu + 4 * (l - 1),
            13040 + 100 * l + offset,
            os.environ["TEACHER_" + name.upper()],
        )
        for name, (gpu, offset) in cfg.items()
    ]


def healthy(l):
    for name, gpu, port, model in config(l):
        try:
            url = f"http://127.0.0.1:{port}"
            with http.urlopen(url + "/get_model_info", timeout=5) as f:
                assert json.load(f)["model_path"] == model
            with http.urlopen(url + "/health_generate", timeout=30) as f:
                assert f.status == 200
        except (OSError, ValueError):
            return False
    return True


def teachers(l):
    lane = O / f"lane{l}"
    conf = config(l)
    check_free({x[1] for x in conf})
    check_ports([x[2] for x in conf])
    tag = f"dnmopd-u64-teachers-{l}-{time.time_ns()}"
    (lane / "services.tag").write_text(tag)
    jobs = []
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        for name, gpu, port, model in [conf[0], conf[2], conf[1]]:
            if name == "code":
                deadline = time.time() + 1200
                while True:
                    if jobs[0].poll() is not None or time.time() > deadline:
                        raise RuntimeError("math not ready")
                    try:
                        with http.urlopen(
                            f"http://127.0.0.1:{port - 1}/health_generate", timeout=20
                        ) as reply:
                            if reply.status == 200:
                                break
                    except OSError:
                        pass
                    time.sleep(5)
            cmd = [
                sys.executable,
                "-m",
                "sglang.launch_server",
                "--model-path",
                model,
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--tp",
                "1",
                "--chunked-prefill-size",
                "4096",
                "--mem-fraction-static",
                # Leave headroom for simultaneous full-vocabulary input logits on the co-located servers.
                "0.30" if os.getenv("U64_REFRESH") == "1" and name in ("math", "code") else "0.40",
            ]
            p = launch(
                cmd,
                dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
                lane / (name + ".log"),
                tag,
            )
            print("teacher", name, gpu, port, p.pid, flush=True)
            jobs.append(p)
        (lane / "services.pid").write_text(str(os.getpid()))
        while not (lane / "stop").exists():
            if any(p.poll() is not None for p in jobs):
                raise RuntimeError("teacher exited")
            time.sleep(10)
    finally:
        stop(tag)


if __name__ == "__main__":
    teachers(int(sys.argv[1]))
