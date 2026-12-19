"""Audit official samples, compute paper-style paired intervals and account for overlapped RPCs."""

from pathlib import Path
from collections import defaultdict
import json, hashlib, os, concurrent.futures as cf
import numpy as np
from eval.protocol import SIX, SUITES

O = Path(os.environ["O"])
B = Path("outputs/eval_4b_baseline")
runs = ["R1", "R2", "R4", "R8", "R16", "R32"]
groups = {
    **{s: [s] for s in SIX},
    "Math": SIX[:2],
    "Code": SIX[2:4],
    "IF": SIX[4:],
    "Avg": SIX,
}


def read(p):
    return json.loads(p.read_text())


def lines(p):
    return [json.loads(x) for x in p.open()]


def coverage(ids):
    seen = set()
    end = count = 0
    for i in range(len(ids) - 7):
        key = tuple(ids[i : i + 8])
        if key in seen:
            count += i + 8 - max(end, i)
            end = i + 8
        else:
            seen.add(key)
    return count / max(1, len(ids))


def cell(pair):
    m, s = pair
    p = SUITES[s]
    folder = (
        (
            B / "base"
            if m == "Base"
            else B / p.domain
            if m == "Teachers"
            else O / m / "eval"
        )
        / s
        / "cap16384"
    )
    u = read(folder / "summary.json")
    a = read(folder / "MANIFEST.json")
    assert (
        not u["subset"]
        and u["problems"] == p.problems
        and u["samples_per_problem"] == p.n
    )
    assert (
        u["graded_sha256"]
        == hashlib.sha256((folder / "graded.jsonl").read_bytes()).hexdigest()
    )
    ref = read(B / "base" / s / "cap16384" / "MANIFEST.json")
    for key in [
        "sampling",
        "engine",
        "enable_thinking",
        "chat_template_sha256",
        "catalog_sha256",
        "cap",
        "n",
        "packages",
    ]:
        assert a[key] == ref[key], (folder, key, a[key], ref[key])
    scores = {
        (r["id"], r["input_sha256"]): 100 * r["correct"].count("1") / p.n
        for r in lines(folder / "scores.jsonl")
    }
    used = set()
    samples = tags = cap = length = rep = 0
    avg = 0.0
    for f in sorted((folder / "raw").glob("*.json")):
        b = f.read_bytes()
        with np.load(folder / "token_ids" / (f.stem + ".npz")) as ids:
            assert ids["sha256"].item() == hashlib.sha256(b).hexdigest()
            arr = ids["ids"]
        off = 0
        for row in json.loads(b):
            key = (row["id"], row["input_sha256"])
            assert key not in used and key in scores
            used.add(key)
            assert row["n"] == p.n
            for n, t, fin in zip(
                row["token_counts"],
                row["responses"],
                row["finish_reasons"],
                strict=True,
            ):
                assert 0 <= n <= 16384 and fin in ("stop", "length")
                avg += coverage(arr[off : off + n].tolist())
                off += n
                length += n
                samples += 1
                tags += int("</think>" in t)
                if fin == "length":
                    assert n == 16384
                    cap += 1
                    rep += int(t[-500:] in t[:-500])
        assert off == len(arr)
    assert samples == p.n * p.problems and len(scores) == len(used) == p.problems
    assert (
        abs(100 * u["mean_pass1"] - np.mean(list(scores.values()))) < 1e-7
        and abs(u["mean_output_tokens"] - length / samples) < 1e-8
    )
    assert abs(u["cap_hit_rate"] - cap / samples) < 1e-10
    return (
        m,
        s,
        scores,
        dict(
            n=samples,
            score=100 * u["mean_pass1"],
            mean_tokens=length / samples,
            truncated=cap,
            trunc_pct=100 * cap / samples,
            rep500=rep,
            rep500_pct=100 * rep / cap if cap else None,
            rep8_pct=100 * avg / samples,
            think_answers=tags,
            think_pct=100 * tags / samples,
        ),
    )


def compare(x, y):
    rng = np.random.default_rng(20260923)
    delta = {}
    bs = {}
    for s in SIX:
        assert x[s].keys() == y[s].keys()
        v = np.array([x[s][k] - y[s][k] for k in y[s]])
        delta[s] = v.mean()
        bs[s] = v[rng.integers(0, len(v), size=(10000, len(v)))].mean(1)
    return {
        k: dict(
            diff=np.mean([delta[j] for j in g]),
            ci95=np.percentile(
                np.mean([bs[j] for j in g], axis=0), [2.5, 97.5]
            ).tolist(),
        )
        for k, g in groups.items()
    }


def duration(events):
    end = amt = 0
    for a, b in sorted((q["start"], q["end"]) for q in events):
        amt += max(0, b - max(end, a))
        end = max(end, b)
    return amt


def training(run):
    p = O / run
    r = int(run[1:])
    e = lines(p / "events.jsonl")
    u = [a for a in e if a["kind"] == "update"]
    assert len(u) == 64 and all(
        x["metrics"]["train/optimizer_step"] == i + 1 for i, x in enumerate(u)
    )
    asserts = [x for x in e if x["kind"] == "prompts"]
    assert len(asserts) == 64 // r and all(x["samples"] == 512 for x in asserts)
    wall = sum(x["end"] - x["start"] for x in lines(p / "wall.jsonl"))
    t = {
        k: duration([x for x in e if x["kind"] == k])
        for k in ["generate", "teacher", "update", "save", "rollout"]
    }
    combo = duration([x for x in e if x["kind"] in ("generate", "teacher")])
    t["overlap"] = t["generate"] + t["teacher"] - combo
    t["other"] = wall - combo - t["update"] - t["save"]
    assert t["other"] >= -0.01
    last = [x["metrics"] for x in u[r - 1 :: r]]
    return dict(
        wall_seconds=wall,
        gpu_hours=wall / 900,
        seconds=t,
        gpu_hours_by_phase={k: v / 900 for k, v in t.items()},
        per_rollout_last=last,
        updates=[x["metrics"] for x in u],
        prompt_hashes=[x["hashes"] for x in asserts],
    )


def main(phase):
    global runs
    if phase == "pair":
        runs = ["R1", "R2"]
        output = O / "pair"
    elif phase == "through_r8":
        runs = ["R1", "R2", "R4", "R8"]
        output = O / "through_r8"
    elif phase == "tail":
        runs = ["R1", "R2", "R4", "R8", "R16", "R32"]
        output = O
    else:
        raise ValueError(phase)
    labels = ["Base", "Teachers", *runs]
    scores = defaultdict(dict)
    health = defaultdict(dict)
    with cf.ProcessPoolExecutor(8) as pool:
        for m, s, v, h in pool.map(cell, [(m, s) for m in labels for s in SIX]):
            scores[m][s] = v
            health[m][s] = h
    results = {}
    for m in labels:
        results[m] = {
            "scores": {
                k: np.mean([health[m][s]["score"] for s in g])
                for k, g in groups.items()
            },
            "health": health[m],
            "contrasts": {
                j: compare(scores[m], scores[j]) for j in ("Base", "R1", "Teachers")
            },
        }
        if m in runs:
            results[m]["training"] = training(m)
    for m in runs:
        assert (
            results[m]["training"]["prompt_hashes"]
            == results["R1"]["training"]["prompt_hashes"][: 64 // int(m[1:])]
        )
    out = [
        "# Qwen3.5-4B 轨迹复用实验",
        "",
        "固定 64 次优化器更新，Label MOPD，每批 64 题 × 8 条轨迹。各组题序前缀已核对。教师按本域拼合。六榜按题平均后等权汇总。",
        "",
        "|模型|AIME25|AIME26|LCB5|LCB6|IFEval|IFBench|总均分|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in labels:
        out.append(
            "|"
            + m
            + "|"
            + "|".join(f"{results[m]['scores'][s]:.2f}" for s in [*SIX, "Avg"])
            + "|"
        )
    out += [
        "",
        "## 与参照的配对差值及 95% 区间",
        "",
        "单位为百分点。每次对比按榜内题目配对重采样 10,000 次，种子 20260923。区间只反映题目重采样的不确定性。",
    ]
    for ref in ["Base", "R1", "Teachers"]:
        out += [
            "",
            f"### 相对 {ref}",
            "",
            "|组别|Math|Code|IF|总均分|",
            "|---|---:|---:|---:|---:|",
        ]
        for m in runs:
            row = [m]
            for key in ["Math", "Code", "IF", "Avg"]:
                q = results[m]["contrasts"][ref][key]
                row.append(f"{q['diff']:+.2f} [{q['ci95'][0]:.2f}, {q['ci95'][1]:.2f}]")
            out.append("|" + "|".join(row) + "|")
    out += [
        "",
        "## 训练成本",
        "",
        "墙钟从训练进程启动到退出，含初始化、权重同步与保存，不含独立教师和 Ray 启停、HF 导出及评测。各阶段为该时间内 4 卡分配小时，按请求时间区间并集计，生成与教师打分的重叠只计一次。总计等于生成加教师减重叠，再加 Actor、保存和其他。其他含旧策略前向、规则判分未重叠时间和进程开销。",
        "",
        "|组别|批数|墙钟 h|GPU h|生成|教师|重叠|Actor|保存|其他|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in runs:
        t = results[m]["training"]
        out.append(
            f"|{m}|{len(t['per_rollout_last'])}|{t['wall_seconds'] / 3600:.3f}|{t['gpu_hours']:.3f}|"
            + "|".join(
                f"{t['gpu_hours_by_phase'][x]:.3f}"
                for x in ["generate", "teacher", "overlap", "update", "save", "other"]
            )
            + "|"
        )
    out += [
        "",
        "## 生成健康检查",
        "",
        "触顶按 length 统计。尾部重复为截断中末尾 500 字符已在之前完整出现。8-gram 为后续重复 token 片段覆盖的并集比例，逐答卷平均。额外标签为生成文本中含 </think> 的答卷比例。",
        "",
        "|模型|题集|份数|均长|触顶数|触顶 %|尾部重复数|重复 %|8-gram %|额外标签 %|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in labels:
        for s, h in health[m].items():
            rep = "—" if h["rep500_pct"] is None else f"{h['rep500_pct']:.2f}"
            out.append(
                f"|{m}|{s}|{h['n']}|{h['mean_tokens']:.1f}|{h['truncated']}|{h['trunc_pct']:.2f}|{h['rep500']}|{rep}|{h['rep8_pct']:.2f}|{h['think_pct']:.2f}|"
            )
    out += [
        "",
        "## 各批末轮更新",
        "",
        "|组别|批次|更新|KL|Clipfrac|熵|PG loss|梯度范数|实际 LR|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in runs:
        for i, d in enumerate(results[m]["training"]["per_rollout_last"], 1):
            out.append(
                f"|{m}|{i}|{d['train/optimizer_step']}|"
                + "|".join(
                    f"{d['train/' + k]:.6g}"
                    for k in [
                        "ppo_kl",
                        "pg_clipfrac",
                        "entropy_loss",
                        "pg_loss",
                        "grad_norm",
                        "lr_used",
                    ]
                )
                + "|"
            )
    for file, txt in [
        (
            "summary.json",
            json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False),
        ),
        ("report.md", "\n".join(out) + "\n"),
    ]:
        p = output / file
        tmp = p.with_suffix(".tmp")
        tmp.write_text(txt)
        tmp.replace(p)
    print("REPORT COMPLETE", flush=True)


if __name__ == "__main__":
    import sys
    main(sys.argv[1])
