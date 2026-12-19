"""CPU-only matched-prefix state probes, independent of evaluation sampling and scores."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
import csv
import fcntl
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs_4b_u64_refresh"
OLD = ROOT / "outputs_4b_u64_reuse"
DEST = OUT / "states"
BASE = ROOT / "models/Qwen3.5-4B"
DOMAINS = dict(aime25="math", aime26="math", lcb_v5="code", lcb_v6="code", ifeval="if", ifbench="if")
STEPS = (0, 32, 128, 512)
BLOCKS = [f"block_{i}" for i in range(1, 33)] + ["final_norm"]
SEED = 42
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "16")))


def digest(b):
    return hashlib.sha256(b).hexdigest()


def manifest():
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    rows = []
    for suite, domain in DOMAINS.items():
        folder = ROOT / "outputs/eval_4b_baseline/base" / suite / "cap16384"
        info = json.loads((folder / "MANIFEST.json").read_text())
        raw_catalog = (ROOT / f"eval/data/prepared/catalog/{suite}.jsonl").read_bytes()
        assert digest(raw_catalog) == info["catalog_sha256"] and not info["enable_thinking"]
        assert info["chat_template_sha256"] == digest(tok.chat_template.encode())
        catalog = {q["id"]: q for q in map(json.loads, raw_catalog.splitlines())}
        wanted = set(sorted(catalog, key=lambda q: digest(f"{SEED}/{suite}/{q}".encode()))[:30])
        found = set()
        for path in sorted((folder / "raw").glob("*.json")):
            raw = path.read_bytes()
            with np.load(folder / "token_ids" / (path.stem + ".npz")) as z:
                assert z["sha256"].item() == digest(raw)
                ids = z["ids"]
            offset = 0
            for item in json.loads(raw):
                key = item["id"]
                if key in wanted:
                    assert key not in found and item["input_sha256"] == catalog[key]["input_sha256"]
                    found.add(key)
                    rendered = tok.apply_chat_template(catalog[key]["messages"], tokenize=False,
                                                        add_generation_prompt=True, enable_thinking=False)
                    prompt = tok.encode(rendered, add_special_tokens=False)
                    length = int(item["token_counts"][0])
                    response = ids[offset:offset+min(length, max(STEPS))].tolist()
                    assert prompt and len(response) == min(length, max(STEPS))
                    rows.append(dict(suite=suite, domain=domain, id=key, input_sha256=item["input_sha256"],
                                     prompt_len=len(prompt), answer_index=0, answer_len=length, ids=prompt+response))
                offset += sum(item["token_counts"])
            assert offset == len(ids)
        assert len(found) == 30 and found == wanted
    return dict(seed=SEED, source="eval_4b_baseline/base/cap16384", offsets=STEPS, layers=BLOCKS,
                axes=["question", "offset", "layer", "hidden"], rows=rows)


def paths(tag, domain):
    if tag == "base":
        return BASE
    if tag == "teacher":
        return ROOT / f"models/DN-MOPD-Qwen3.5-4B-teacher-{domain}"
    root = OLD if tag.startswith("fixed_") or tag == "R1" else OUT
    folder = root / tag.split("_")[-1]
    assert (folder / "success").is_file()
    return folder / "U64"


@torch.inference_mode()
def extract(model_path, rows, verify=False):
    assert digest((model_path / "tokenizer.json").read_bytes()) == digest((BASE / "tokenizer.json").read_bytes())
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).eval().model.language_model
    assert len(model.layers) == 32 and next(model.parameters()).device.type == "cpu"
    positions, saved = [], []
    def hook(_, inputs, output):
        saved.append(output[0, positions].float())
    handles = [layer.register_forward_hook(hook) for layer in model.layers]
    try:
        for i, q in enumerate(rows):
            offsets = [k for k in STEPS if k <= q["answer_len"]]
            positions = [q["prompt_len"] - 1 + k for k in offsets]
            tokens = torch.tensor([q["ids"][:positions[-1]+1]], dtype=torch.long)
            saved.clear()
            y = model(input_ids=tokens, use_cache=False).last_hidden_state
            assert len(saved) == 32
            saved.append(y[0,positions].float())
            states = torch.stack(saved, 1)
            assert states.shape == (len(positions), 33, 2560) and torch.isfinite(states).all()
            if verify:
                assert torch.equal(model.norm(states[:,31].bfloat16()).float(), states[:,32])
                saved.clear()
                positions = [q["prompt_len"]-1]
                short = model(input_ids=tokens[:,:q["prompt_len"]], use_cache=False).last_hidden_state
                similarity = torch.nn.functional.cosine_similarity(states[0,-1], short[0,-1].float(),dim=0)
                assert similarity > .995, similarity
                print("causal prefix cosine", similarity.item(), flush=True)
            if i % 15 == 0:
                print(time.ctime(), model_path, i+1, "/",len(rows), q["suite"], tokens.shape[1], flush=True)
            yield states.numpy()
    finally:
        for handle in handles:
            handle.remove()


def cache(tag, rows, sha):
    path = DEST / (tag + ".npz")
    if not path.exists():
        h = np.zeros((len(rows), len(STEPS), 33, 2560), np.float32)
        valid = np.zeros(h.shape[:2], bool)
        src = {}
        for domain in (("math","code","if") if tag == "teacher" else ("all",)):
            idx = [i for i,r in enumerate(rows) if domain in ("all",r["domain"])]
            folder = paths(tag, domain)
            src[domain] = str(folder)
            for i, v in zip(idx, extract(folder, [rows[j] for j in idx]), strict=True):
                h[i,:len(v)] = v
                valid[i,:len(v)] = True
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.savez(f, h=h, valid=valid, manifest_sha256=sha, source=json.dumps(src), offsets=STEPS, layers=BLOCKS)
        tmp.replace(path)
        print(time.ctime(), "saved", path, flush=True)
    with np.load(path) as z:
        assert z["manifest_sha256"].item() == sha
        return z["h"],z["valid"]


def cosine(x,y):
    dot = np.einsum("...i,...i->...",x,y)
    denom = np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1)
    return np.clip(np.divide(dot,denom,out=np.full_like(dot,np.nan),where=denom>0),-1.,1.)


def cka(x,y):
    # Linear CKA across questions, independently at each layer.
    def grams(a):
        a = np.moveaxis(a.astype(np.float64),1,0)
        a -= a.mean(1,keepdims=True)
        return (a @ a.transpose(0,2,1)).reshape(len(a),-1)
    return cosine(grams(x),grams(y))


def compare(tag, states, rows, valid):
    refs = ["base","teacher","R1"]
    fixed = "fixed_" + tag
    if fixed in states:
        refs.append(fixed)
    groups = {s:[i for i,r in enumerate(rows) if r["suite"]==s] for s in DOMAINS}
    groups.update({d:[i for i,r in enumerate(rows) if r["domain"]==d] for d in ("math","code","if")})
    path = DEST / (tag + ".csv")
    tmp = path.with_suffix(".csv.partial")
    with tmp.open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["model","reference","suite_or_domain","after_tokens","layer","n","cos","centered_linear_cka",
                    "relative_l2","state_norm","delta_to_teacher_cos","teacher_projection","n_nonzero_delta"])
        for group, idx in groups.items():
            for j,k in enumerate(STEPS):
                ix = [i for i in idx if valid[i,j]]
                if not ix:
                    continue
                x = states[tag][ix,j].astype(np.float64)
                b = states["base"][ix,j].astype(np.float64)
                t = states["teacher"][ix,j].astype(np.float64)
                dx,dt = x-b,t-b
                align = cosine(dx,dt)
                norm = np.linalg.norm(x,axis=-1).mean(0)
                proj = np.einsum("ijk,ijk->j",dx,dt)/np.maximum(1e-30,np.einsum("ijk,ijk->j",dt,dt))
                n = np.isfinite(align).sum(0)
                for ref in refs:
                    if ref == tag:
                        continue
                    y = states[ref][ix,j].astype(np.float64)
                    cos = cosine(x,y).mean(0)
                    rel = (np.linalg.norm(x-y,axis=-1)/np.linalg.norm(y,axis=-1)).mean(0)
                    sim = cka(x,y) if len(ix)>=3 else [None]*len(BLOCKS)
                    for m,layer in enumerate(BLOCKS):
                        w.writerow([tag,ref,group,k,layer,len(ix),cos[m],sim[m],rel[m],norm[m],
                                    np.nanmean(align[:,m]) if n[m] else None,proj[m],n[m]])
    tmp.replace(path)
    print(time.ctime(),"summary",path,flush=True)


def main(job):
    DEST.mkdir(exist_ok=True)
    with (DEST/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path = DEST/"prefixes.json"
        if not path.exists():
            tmp = path.with_suffix(".partial")
            tmp.write_text(json.dumps(manifest(), ensure_ascii=False))
            tmp.replace(path)
        rows = json.loads(path.read_text())["rows"]
        sha = digest(path.read_bytes())
        if job == "test":
            print("questions",len(rows),"tokens",sum(len(q["ids"]) for q in rows),
                  "max",max(len(q["ids"]) for q in rows),"valid",[sum(q["answer_len"]>=k for q in rows) for k in STEPS])
            sample = min((q for q in rows if q['answer_len']>=128), key=lambda q:len(q['ids']))
            for tag in ("base","R1"):
                st = list(extract(paths(tag,"all"),[sample],True))[0]
                assert np.allclose(cosine(st,st),1,atol=1e-5)
            return
        assert job in ("prepare","R2","R4","R8","R16","R32")
        names = ["base","teacher","R1"]
        if job == "prepare":
            names += ["fixed_R"+str(i) for i in (2,4,8,16,32) if (OLD/f"R{i}/success").exists()]
        else:
            if (OLD/job/"success").exists():
                names.append("fixed_"+job)
            names.append(job)
        states = {}
        for tag in names:
            states[tag], mask = cache(tag, rows, sha)
            if tag=="base":
                valid=mask
            assert np.array_equal(mask,valid)
            if tag not in ("base","teacher") and not (DEST/(tag+".csv")).exists():
                compare(tag,states,rows,valid)
        (DEST/(job+".done")).touch()


if __name__=="__main__":
    main(sys.argv[1])
