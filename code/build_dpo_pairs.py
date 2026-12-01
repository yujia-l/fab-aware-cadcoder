"""M2 data: label k samples per training prompt, then build same-prompt DPO pairs.

Step 1 (label, CPU, slow, cached): for every executed sample, record execution status,
Chamfer distance to the GT shape (Text2CAD protocol, same as evaluate.py) and the
printability checks from fab.py. Swap in checker v2 by replacing fab.py; labels are
cached in <work>/labels_<fabtag>.jsonl, so use a new --fab_tag after changing the checker.

Step 2 (pairs, instant): per prompt,
  chosen   = executes, printable WITHOUT supports, and CD <= rejected CD + delta
  rejected = executes but fails at least one printability check
Both answer the same prompt. Writes the DPO file, the M1' file (chosen samples only, SFT
format) and a yield summary for a grid of delta values.

  python execute.py --data data/cad_data_train_high.json --preds runs/m2_train_k8.jsonl \
      --work work/m2 --gt_work work/m2_gt
  python build_dpo_pairs.py label --data data/cad_data_train_high.json --preds runs/m2_train_k8.jsonl \
      --work work/m2 --gt_work work/m2_gt
  python build_dpo_pairs.py pairs --data data/cad_data_train_high.json --preds runs/m2_train_k8.jsonl \
      --work work/m2 --out data_files --delta 1.0

Output formats (what the QLoRA notebook reads):
  m2_dpo_pairs.jsonl    {"prompt", "chosen", "rejected", "meta"}
  m1prime_sft.jsonl     {"prompt", "completion", "meta"}
`prompt` is the raw user message; the notebook wraps it in the same ChatML template as
run_inference.py, and `chosen` / `rejected` / `completion` are full model responses
(<think> ... </think> plus the boxed code).
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from tqdm import tqdm

from common import load_data, load_jsonl
from evaluate import N_POINTS, chamfer_dist, normalize_pc, sample  # noqa: F401
from execute import gt_name, pred_name
from fab import FabConfig, check_mesh, config_dict, find_slicer, load_mesh

DELTA_GRID = [0.0, 0.25, 0.5, 1.0, 2.0, 5.0, float("inf")]


def _jsonable(o):
    """fab.py returns numpy bools/floats; make them JSON-serialisable."""
    return o.item() if isinstance(o, np.generic) else str(o)


def label_one(job):
    r, gt_work, work, cfg, seed = job
    gp = os.path.join(gt_work, "out", gt_name(r["uid"]))
    pp = os.path.join(work, "out", pred_name(r["uid"], r["draw"]))
    g = json.load(open(gp + ".json")) if os.path.exists(gp + ".json") else {"status": "missing"}
    q = json.load(open(pp + ".json")) if os.path.exists(pp + ".json") else {"status": "missing"}
    out = {"idx": r["idx"], "uid": r["uid"], "draw": r["draw"], "gt_status": g["status"],
           "status": q["status"], "finish_reason": r.get("finish_reason"),
           "n_solids": q.get("n_solids"), "n_faces": q.get("n_faces"), "cd": None}
    if q["status"] != "ok":
        return out
    try:
        if g["status"] == "ok":
            G = sample(load_mesh(gp + ".stl"), seed)
            P = sample(load_mesh(pp + ".stl"), seed + 1)
            out["cd"] = float(chamfer_dist(normalize_pc(G), normalize_pc(P)) * 1000)
        out.update(check_mesh(pp + ".stl", cfg, q.get("n_solids")))
    except Exception as e:  # noqa: BLE001
        out["status"] = "mesh_error"
        out["error"] = f"{type(e).__name__}: {e}"[:200]
    return out


def cmd_label(a):
    preds = load_jsonl(a.preds)
    cfg = FabConfig(slicer=find_slicer(), seed=a.seed)
    cache_p = os.path.join(a.work, f"labels_{a.fab_tag}.jsonl")
    done = set()
    if os.path.exists(cache_p):
        for line in open(cache_p):
            try:
                x = json.loads(line)
                done.add((x["uid"], x["draw"]))
            except Exception:
                pass
    todo = [r for r in preds if (r["uid"], r["draw"]) not in done]
    print(f"{len(preds)} samples, {len(done)} cached, {len(todo)} to label; checker={config_dict(cfg)}")
    with open(cache_p, "a") as f, ProcessPoolExecutor(a.jobs) as ex:
        futs = [ex.submit(label_one, (r, a.gt_work, a.work, cfg, a.seed)) for r in todo]
        for fu in tqdm(as_completed(futs), total=len(futs)):
            try:
                f.write(json.dumps(fu.result(), default=_jsonable) + "\n")
                f.flush()
            except Exception as e:  # noqa: BLE001  (worker crash: skip, it is retried next run)
                print("label worker failed:", e)
    json.dump(config_dict(cfg), open(os.path.join(a.work, f"labels_{a.fab_tag}.config.json"), "w"), indent=2)


def make_pairs(by_prompt, delta, max_pairs):
    """by_prompt: idx -> list of labelled samples (with 'response'). Returns pairs and M1' rows."""
    pairs, chosen_rows = [], []
    for idx, rows in by_prompt.items():
        ok = [x for x in rows if x["status"] == "ok" and x.get("cd") is not None]
        good = sorted([x for x in ok if x.get("fab_ok_nosupport")], key=lambda x: x["cd"])
        bad = sorted([x for x in ok if not x.get("fab_ok_nosupport")], key=lambda x: x["cd"])
        if not good or not bad:
            continue
        used_c, used_code, n = set(), set(), 0
        for rej in bad:
            if n >= max_pairs:
                break
            # prefer a chosen sample not used yet; must be no worse than rejected CD + delta
            cands = [c for c in good if c["cd"] <= rej["cd"] + delta and c["code"].strip() != rej["code"].strip()]
            if not cands:
                continue
            c = next((c for c in cands if c["draw"] not in used_c), cands[0])
            key = (c["draw"], rej["code"].strip())
            if key in used_code:
                continue
            used_c.add(c["draw"])
            used_code.add(key)
            n += 1
            pairs.append({"idx": idx, "chosen": c, "rejected": rej})
        if n:
            chosen_rows.append({"idx": idx, "chosen": good[0]})
    return pairs, chosen_rows


def cmd_pairs(a):
    data = load_data(a.data)
    preds = {(r["uid"], r["draw"]): r for r in load_jsonl(a.preds)}
    labels = [json.loads(l) for l in open(os.path.join(a.work, f"labels_{a.fab_tag}.jsonl"))]
    by_prompt = {}
    for x in labels:
        r = preds.get((x["uid"], x["draw"]))
        if r is None or x.get("gt_status") != "ok":
            continue
        x = dict(x, response=r["response"], code=r["code"],
                 prompt=r.get("prompt") or data[x["idx"]]["messages"][0]["content"])
        if x.get("finish_reason") != "stop":   # truncated responses are never training targets
            x["status"] = "truncated"
        by_prompt.setdefault(x["idx"], []).append(x)

    n_prompts = len(by_prompt)
    n_samples = sum(len(v) for v in by_prompt.values())
    stat = lambda f: sum(1 for v in by_prompt.values() if any(f(x) for x in v))  # noqa: E731
    ok = lambda x: x["status"] == "ok"  # noqa: E731
    summary = {
        "n_prompts": n_prompts, "n_samples": n_samples,
        "sample_valid_rate": sum(ok(x) for v in by_prompt.values() for x in v) / max(n_samples, 1),
        "sample_printable_nosupport_rate": sum(ok(x) and bool(x.get("fab_ok_nosupport"))
                                               for v in by_prompt.values() for x in v) / max(n_samples, 1),
        "prompts_with_printable": stat(lambda x: ok(x) and x.get("fab_ok_nosupport")),
        "prompts_with_unprintable": stat(lambda x: ok(x) and not x.get("fab_ok_nosupport")),
        "delta": a.delta, "max_pairs_per_prompt": a.max_pairs, "fab_tag": a.fab_tag,
        "yield_by_delta": {},
    }
    for d in DELTA_GRID:
        p, _ = make_pairs(by_prompt, d, a.max_pairs)
        summary["yield_by_delta"][str(d)] = {"pairs": len(p), "prompts": len({q["idx"] for q in p})}

    pairs, chosen_rows = make_pairs(by_prompt, a.delta, a.max_pairs)
    os.makedirs(a.out, exist_ok=True)
    meta = lambda x: {k: x.get(k) for k in ("uid", "draw", "cd", "fab_reasons", "n_faces")}  # noqa: E731
    with open(os.path.join(a.out, "m2_dpo_pairs.jsonl"), "w") as f:
        for p in pairs:
            f.write(json.dumps({"prompt": p["chosen"]["prompt"],
                                "chosen": p["chosen"]["response"], "rejected": p["rejected"]["response"],
                                "meta": {"idx": p["idx"], "chosen": meta(p["chosen"]),
                                         "rejected": meta(p["rejected"])}}, ensure_ascii=False) + "\n")
    with open(os.path.join(a.out, "m1prime_sft.jsonl"), "w") as f:
        for c in chosen_rows:
            f.write(json.dumps({"prompt": c["chosen"]["prompt"],
                                "completion": c["chosen"]["response"],
                                "meta": {"idx": c["idx"], **meta(c["chosen"])}}, ensure_ascii=False) + "\n")
    summary.update(n_pairs=len(pairs), n_pair_prompts=len({p["idx"] for p in pairs}),
                   n_m1prime=len(chosen_rows))
    json.dump(summary, open(os.path.join(a.out, "m2_pair_yield.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["label", "pairs"])
    p.add_argument("--data", required=True)
    p.add_argument("--preds", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--gt_work", default=None)
    p.add_argument("--out", default="data_files")
    p.add_argument("--fab_tag", default="v2", help="cache tag; change it whenever fab.py changes")
    p.add_argument("--delta", type=float, default=1.0, help="CD margin (x1e3): chosen CD <= rejected CD + delta")
    p.add_argument("--max_pairs", type=int, default=2, help="pairs per prompt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--jobs", type=int, default=os.cpu_count())
    a = p.parse_args()
    a.gt_work = a.gt_work or os.path.join(os.path.dirname(os.path.abspath(a.work)), "gt")
    cmd_label(a) if a.cmd == "label" else cmd_pairs(a)


if __name__ == "__main__":
    main()
