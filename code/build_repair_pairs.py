"""M2-repair data: DPO pairs whose chosen side is a RULE-REPAIRED version of a failing B0 sample.

Why: printability is decided by the prompt (M2 sampling: ~2% of prompts have mixed printable /
unprintable samples), so sampled pairs carry almost no signal. Here
  rejected = a B0 sample that executes but fails checker v2 ONLY because of thin walls
  chosen   = the same response with the code minimally edited (one literal, or one hole loop) so the thinnest
             feature reaches --target_mm at the 50 mm print scale, verified by re-executing the code,
             re-running checker v2 (printable without supports, same number of solids) and
             CD(repaired, original) <= --cd_max (Text2CAD protocol, x1000).
The two responses differ only in the edited numbers, so the preference signal is exactly "thicken
the feature that is too thin, change nothing else".

Optional anchors (--anchors N): for prompts whose samples all pass, chosen = the faithful printable
sample, rejected = the same sample with its thinnest extrude needlessly thickened. They teach the
model NOT to thicken parts that are already printable.

Repair search (first passing candidate wins, candidates ordered by how close the literal is to the
measured wall thickness; literals written as `v * scale` are handled in final units):
  .extrude(v) / .rect(.., v) / .box(..) / name = v (depth|thick|height|width|extru)   v -> v + d
  .circle(v) / name = v (radius)   v -> v + d/2 (rod), v - d (inner wall of a ring), v + d (outer wall)
  hole loops (lists named inner*/hole*, or the 2nd+ loop of a sketch chain): move every point
      toward the loop centroid by d per axis (= shrink the hole, thicken the wall around it)
  d = (target_mm - measured wall_p05_mm) * L / 50, L = longest side of the original shape (model units)

  python build_repair_pairs.py --samples m2_train_k8.jsonl --labels labels_v2.jsonl \
      --work work/m2_repair --out m2_repair_dpo_pairs.jsonl --per_prompt 2 --anchors 100
Resumable: every attempt is cached in <work>/attempts.jsonl.
"""
import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import trimesh
from tqdm import tqdm

from evaluate import chamfer_dist, normalize_pc, sample
from fab import FabConfig, check_mesh

HERE = os.path.dirname(os.path.abspath(__file__))
NUM = r"-?\d+\.\d+|-?\d+"
THICK_NAMES = r"(?:depth|thick|height|width|extru|length|wall)"
RAD_NAMES = r"(?:radius|rad|_r\b|^r\d)"


EXPR = r"(-?\d+(?:\.\d+)?)(\s*\*\s*([A-Za-z_]\w*))?"
PAIR = re.compile(r"\(\s*" + EXPR + r"\s*,\s*" + EXPR + r"\s*\)")


def scalar_vars(code):
    """name -> value for simple numeric assignments (scale factors etc.)."""
    return {m.group(1): float(m.group(2)) for m in
            re.finditer(r"^\s*([A-Za-z_]\w*)\s*=\s*(-?\d+(?:\.\d+)?)\s*(?:#.*)?$", code, re.M)}


def mult_after(code, end, sv):
    """If the literal ending at `end` is followed by `* name` with a known value, return that value."""
    m = re.match(r"\s*\*\s*([A-Za-z_]\w*)", code[end:])
    return sv.get(m.group(1), 1.0) if m else 1.0


def literal_sites(code):
    """(start, end, value, kind, multiplier) for numeric literals that can set a feature's thickness."""
    sv = scalar_vars(code)
    sites = []
    for call, kind in (("extrude", "lin"), ("rect", "lin"), ("box", "lin"), ("circle", "rad"),
                       ("cboreHole", "rad"), ("hole", "rad")):
        for m in re.finditer(r"\." + call + r"\(([^()]*)\)", code):
            for n in re.finditer(r"-?\d+(?:\.\d+)?", m.group(1)):
                s = m.start(1) + n.start()
                e = s + len(n.group())
                sites.append((s, e, float(n.group()), kind, mult_after(code, e, sv)))
    for m in re.finditer(r"^\s*([A-Za-z_]\w*)\s*=\s*(-?\d+(?:\.\d+)?)\s*(?:#.*)?$", code, re.M):
        name = m.group(1).lower()
        if "scale" in name:
            continue
        kind = "rad" if re.search(RAD_NAMES, name) else "lin" if re.search(THICK_NAMES, name) else None
        if kind:
            sites.append((m.start(2), m.end(2), float(m.group(2)), kind, 1.0))
    seen, out = set(), []
    for x in sorted(sites):
        if x[0] not in seen and abs(x[2]) > 1e-9:
            seen.add(x[0])
            out.append(x)
    return out


def fmt(x):
    return f"{x:.4f}".rstrip("0").rstrip(".") if abs(x) >= 1e-4 else f"{x:.6f}".rstrip("0").rstrip(".")


def loop_spans(code):
    """Text spans of point loops that are holes: lists named inner*/hole*/cut*, and every loop after
    the first within a sketch chain (segments separated by .close())."""
    spans = []
    for m in re.finditer(r"^\s*([A-Za-z_]\w*)\s*=\s*\[", code, re.M):
        if re.search(r"inner|hole|cut|inside", m.group(1).lower()):
            depth, i = 1, m.end()
            while i < len(code) and depth:
                depth += {"[": 1, "]": -1}.get(code[i], 0)
                i += 1
            spans.append((m.end(), i))
    closes = [m.end() for m in re.finditer(r"\.close\(\)", code)]
    for a, b in zip(closes, closes[1:]):
        seg = code[a:b]
        if ".moveTo(" in seg and not re.search(r"\.(extrude|revolve|cut|union)\(", seg):
            spans.append((a, b))
    return spans


def shrink_loop(code, span, d, sv):
    """Move every point of the loop toward the loop centroid by d (final units) per axis."""
    a, b = span
    pts = []
    for m in PAIR.finditer(code, a, b):
        mx = sv.get(m.group(3), 1.0) if m.group(3) else 1.0
        my = sv.get(m.group(6), 1.0) if m.group(6) else 1.0
        pts.append((m, float(m.group(1)) * mx, float(m.group(4)) * my, mx, my))
    if len(pts) < 3:
        return None
    cx = np.mean([p[1] for p in pts])
    cy = np.mean([p[2] for p in pts])
    out, last = [], a
    for m, x, y, mx, my in pts:
        nx = x - np.sign(x - cx) * min(d, abs(x - cx) * 0.9)
        ny = y - np.sign(y - cy) * min(d, abs(y - cy) * 0.9)
        out.append(code[last:m.start(1)] + fmt(nx / mx) + code[m.end(1):m.start(4)] + fmt(ny / my))
        last = m.end(4)
    return code[:a] + "".join(out) + code[last:]


def candidates(code, wall_units, d):
    """List of (score, new_code, description); lower score = tried first."""
    sv = scalar_vars(code)
    cands = []
    for s, e, v, kind, mult in literal_sites(code):
        av = abs(v) * mult
        sign = 1 if v > 0 else -1
        if kind == "lin":
            edits = [(av + d, abs(math.log(av / wall_units)))]
        else:  # radius: rod (diameter ~ wall), or the inner / outer wall of a ring
            edits = [(av + d / 2, abs(math.log(2 * av / wall_units))),
                     (av - d, abs(math.log(av / wall_units)) + 0.5),
                     (av + d, abs(math.log(av / wall_units)) + 0.6)]
        for nv, score in edits:
            if nv > 0:
                cands.append((score, code[:s] + fmt(sign * nv / mult) + code[e:], f"{code[s:e]}->{fmt(sign * nv / mult)}"))
    spans = loop_spans(code)
    for k, sp in enumerate(spans):  # shrink each hole loop on its own
        new = shrink_loop(code, sp, d, sv)
        if new:
            cands.append((0.3 + 0.01 * k, new, f"shrink_loop{k}"))
    if len(spans) > 1:  # and all hole loops together
        new = code
        for sp in sorted(spans, reverse=True):
            new = shrink_loop(new, sp, d, sv) or new
        cands.append((0.35, new, "shrink_all_loops"))
    cands.sort(key=lambda c: c[0])
    return cands


def run_code(code, prefix, timeout=30):
    with open(prefix + ".py", "w", encoding="utf-8") as f:
        f.write(code)
    try:
        subprocess.run([sys.executable, os.path.join(HERE, "cad_worker.py"), prefix + ".py", prefix, "3"],
                       timeout=timeout, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return json.load(open(prefix + ".json"))
    except Exception as e:  # noqa: BLE001
        return {"status": "error", "error": str(e)}


def cd(stl_a, stl_b):
    a = normalize_pc(sample(trimesh.load(stl_a, force="mesh"), 0))
    b = normalize_pc(sample(trimesh.load(stl_b, force="mesh"), 0))
    return float(chamfer_dist(a, b) * 1000)


def repair_one(job):
    key, code, wall_mm, work, a = job
    cfg = FabConfig()
    d0 = os.path.join(work, "runs", key)
    os.makedirs(d0, exist_ok=True)
    orig = run_code(code, os.path.join(d0, "orig"))
    if orig.get("status") != "ok":
        return {"key": key, "ok": False, "why": "orig_exec_" + orig.get("status", "?")}
    L = max(orig["bbox"])
    wall_units = max(wall_mm, 1e-3) * L / 50.0
    d = (a.target_mm - wall_mm) * L / 50.0
    tried = 0
    for score, new, desc in candidates(code, wall_units, d)[: a.max_cands]:
        if new == code:
            continue
        tried += 1
        p = os.path.join(d0, f"c{tried}")
        res = run_code(new, p)
        if res.get("status") != "ok" or res.get("n_solids") != orig.get("n_solids"):
            continue
        chk = check_mesh(p + ".stl", cfg, res.get("n_solids"))
        if not chk["fab_ok_nosupport"]:
            continue
        c = cd(os.path.join(d0, "orig.stl"), p + ".stl")
        if c > a.cd_max:
            continue
        return {"key": key, "ok": True, "code": new, "edit": desc, "cd_to_orig": c,
                "wall_p05_mm_new": chk["wall_p05_mm"], "n_tried": tried}
    return {"key": key, "ok": False, "why": "no_candidate_passed", "n_tried": tried}


def thicken_needlessly(job):
    """Anchor: thicken the thinnest extrude of an already-printable sample by ~0.5 mm at 50 mm."""
    key, code, work = job
    d0 = os.path.join(work, "runs", key)
    os.makedirs(d0, exist_ok=True)
    orig = run_code(code, os.path.join(d0, "orig"))
    if orig.get("status") != "ok":
        return {"key": key, "ok": False}
    L = max(orig["bbox"])
    sites = [x for x in literal_sites(code) if x[3] == "lin"]
    if not sites:
        return {"key": key, "ok": False}
    s, e, v, _, mult = min(sites, key=lambda x: abs(x[2] * x[4]))
    nv = (abs(v) * mult + 0.5 * L / 50.0) / mult * (1 if v > 0 else -1)
    return {"key": key, "ok": True, "code": code[:s] + fmt(nv) + code[e:], "edit": f"{code[s:e]}->{fmt(nv)}"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--samples", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--per_prompt", type=int, default=2, help="max repaired pairs per prompt")
    p.add_argument("--target_mm", type=float, default=0.6)
    p.add_argument("--cd_max", type=float, default=1.0)
    p.add_argument("--max_cands", type=int, default=8)
    p.add_argument("--anchors", type=int, default=0)
    p.add_argument("--limit_prompts", type=int, default=None)
    p.add_argument("--jobs", type=int, default=os.cpu_count())
    a = p.parse_args()
    os.makedirs(a.work, exist_ok=True)

    S = {(int(s["idx"]), int(s["draw"])): s for s in map(json.loads, open(a.samples))}
    labels = [json.loads(l) for l in open(a.labels)]
    by_prompt = defaultdict(list)
    for r in labels:
        by_prompt[int(r["idx"])].append(r)

    # failing samples: executed, fail without supports ONLY because of thin walls; distinct code per prompt
    fail_jobs, pass_pool = [], []
    for idx in sorted(by_prompt):
        rows = sorted(by_prompt[idx], key=lambda r: int(r["draw"]))
        seen = set()
        n = 0
        for r in rows:
            s = S[(idx, int(r["draw"]))]
            h = hashlib.md5(s["code"].encode()).hexdigest()
            if r["status"] == "ok" and r.get("fab_reasons") == "thin_wall" and h not in seen and n < a.per_prompt * 2:
                seen.add(h)
                n += 1
                fail_jobs.append((f"{idx}_d{r['draw']}", s["code"], float(r["wall_p05_mm"]), a.work, a))
        if all(r["status"] == "ok" and r.get("fab_ok_nosupport") for r in rows):
            pass_pool.append((idx, rows[0]))
    if a.limit_prompts:
        keep = sorted({int(j[0].split("_")[0]) for j in fail_jobs})[: a.limit_prompts]
        fail_jobs = [j for j in fail_jobs if int(j[0].split("_")[0]) in keep]

    cache_p = os.path.join(a.work, "attempts.jsonl")
    cache = {}
    if os.path.exists(cache_p):
        for l in open(cache_p):
            r = json.loads(l)
            cache[r["key"]] = r
    todo = [j for j in fail_jobs if j[0] not in cache]
    print(f"{len(fail_jobs)} failing samples from {len({j[0].split('_')[0] for j in fail_jobs})} prompts; "
          f"{len(todo)} to process")
    with open(cache_p, "a") as fc, ProcessPoolExecutor(a.jobs) as ex:
        futs = [ex.submit(repair_one, j) for j in todo]
        for f in tqdm(as_completed(futs), total=len(futs)):
            r = f.result()
            cache[r["key"]] = r
            fc.write(json.dumps(r) + "\n")
            fc.flush()

    pairs, per = [], defaultdict(int)
    for key, code, wall, _, _ in fail_jobs:
        r = cache.get(key)
        idx, draw = int(key.split("_")[0]), int(key.split("_d")[1])
        if not r or not r["ok"] or per[idx] >= a.per_prompt:
            continue
        s = S[(idx, draw)]
        if code not in s["response"]:
            continue
        per[idx] += 1
        pairs.append({"prompt": s["prompt"], "chosen": s["response"].replace(code, r["code"]),
                      "rejected": s["response"],
                      "meta": {"type": "repair", "idx": idx, "uid": s.get("uid"), "draw": draw,
                               "edit": r["edit"], "cd_to_orig": r["cd_to_orig"],
                               "wall_mm_before": wall, "wall_mm_after": r["wall_p05_mm_new"]}})

    n_anchor = 0
    if a.anchors:
        rng = np.random.default_rng(0)
        pick = rng.permutation(len(pass_pool))[: a.anchors * 2]
        jobs = []
        for i in pick:
            idx, r = pass_pool[i]
            jobs.append((f"anchor_{idx}_d{r['draw']}", S[(idx, int(r["draw"]))]["code"], a.work))
        with ProcessPoolExecutor(a.jobs) as ex:
            res = list(ex.map(thicken_needlessly, jobs))
        for (key, code, _), r in zip(jobs, res):
            if not r["ok"] or n_anchor >= a.anchors:
                continue
            idx, draw = int(key.split("_")[1]), int(key.split("_d")[1])
            s = S[(idx, draw)]
            if code not in s["response"]:
                continue
            n_anchor += 1
            pairs.append({"prompt": s["prompt"], "chosen": s["response"],
                          "rejected": s["response"].replace(code, r["code"]),
                          "meta": {"type": "anchor", "idx": idx, "uid": s.get("uid"), "draw": draw,
                                   "edit": r["edit"]}})

    with open(a.out, "w") as f:
        for x in pairs:
            f.write(json.dumps(x) + "\n")
    ok = [r for r in cache.values() if r["key"] in {j[0] for j in fail_jobs}]
    why = defaultdict(int)
    for r in ok:
        why["repaired" if r["ok"] else r["why"]] += 1
    fail_prompts = {int(j[0].split("_")[0]) for j in fail_jobs}
    summ = {"failing_samples": len(fail_jobs), "failing_prompts": len(fail_prompts),
            "attempt_outcomes": dict(why), "repair_pairs": len(pairs) - n_anchor,
            "prompts_with_pair": len(per), "anchor_pairs": n_anchor,
            "cd_to_orig_median": float(np.median([x["meta"]["cd_to_orig"] for x in pairs
                                                  if x["meta"]["type"] == "repair"] or [np.nan])),
            "settings": {k: v for k, v in vars(a).items()}}
    json.dump(summ, open(os.path.splitext(a.out)[0] + "_summary.json", "w"), indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
