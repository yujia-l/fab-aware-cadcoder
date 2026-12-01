"""Score executed predictions against GT.

Geometry metrics follow the Text2CAD protocol used by CAD-Coder:
  * 8192 points sampled uniformly on each mesh surface
  * each point cloud divided by its own scalar range (max - min over all coords), no centering
  * CD = mean sq. NN dist (gt->pred) + mean sq. NN dist (pred->gt), reported x1000
  * Mean / Median CD over valid predictions only; IR = % of predictions that are invalid
Extra (ours): volumetric IoU, failure breakdown, bootstrap CIs, complexity features,
and optional fabrication checks (--fab).

  python evaluate.py --data data/cad_data_test_cot.json --preds runs/b0_test1000.jsonl \
      --work work/b0 --name B0 --fab
"""
import argparse
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree
from tqdm import tqdm

from common import extract_code, load_data, load_jsonl
from execute import gt_name, pred_name
from fab import FabConfig, check_mesh, config_dict, find_slicer, load_mesh

PAPER = {  # CAD-Coder (NeurIPS 2025) Table 1 / Table 2, CD x1e3
    "CAD-Coder (full, paper)": {"mean_cd": 6.54, "median_cd": 0.17, "ir": 1.45},
    "SFT only (paper)": {"mean_cd": 74.55, "median_cd": 0.33, "ir": 5.33},
    "Text2CAD (paper)": {"mean_cd": 29.29, "median_cd": 0.37, "ir": 3.75},
}

N_POINTS = 8192


def normalize_pc(points):  # identical to Text2CAD CadSeqProc/utility/utils.py
    return points / np.abs(np.max(points) - np.min(points))


def chamfer_dist(gt, gen):  # identical to Text2CAD chamfer_dist (offset=0, scale=1)
    d1, _ = cKDTree(gen).query(gt)
    d2, _ = cKDTree(gt).query(gen)
    return np.mean(np.square(d1)) + np.mean(np.square(d2))


def sample(mesh, seed):
    pts, _ = trimesh.sample.sample_surface(mesh, N_POINTS, seed=seed)
    return np.asarray(pts)


def centered(points):
    """Translation-invariant variant: subtract the centroid, then Text2CAD scaling."""
    p = points - points.mean(0)
    return p / np.abs(np.max(p) - np.min(p))


NUM = r"(\d+(?:\.\d+)?)"
DIM_RES = [
    re.compile(rf"length\s+(?:of\s+)?{NUM}[^;]*?width\s+(?:of\s+)?{NUM}[^;]*?height\s+(?:of\s+)?{NUM}", re.I),
    re.compile(rf"{NUM}\s+units?\s+in\s+length,\s*{NUM}\s+units?\s+in\s+width,?\s*and\s+{NUM}\s+units?\s+in\s+height", re.I),
]


def stated_dims(description):
    """Final sorted (length, width, height) stated in a Text2CAD description. Only used when the
    description states exactly one such triple (single-part shapes); multi-part prompts give
    per-part dims that don't describe the final bounding box, so they return None."""
    text = description.split("description:")[-1]
    found = [m for rx in DIM_RES for m in rx.findall(text)]
    if len(found) != 1:
        return None
    return sorted(float(x) for x in found[0])


def dim_error(bbox, dims):
    """Mean relative error between sorted bbox extents and the description's stated sorted dims."""
    if not bbox or not dims or min(dims) <= 0:
        return np.nan
    b = sorted(bbox)
    return float(np.mean([abs(x - y) / y for x, y in zip(b, dims)]))


def iou(gt_mesh, pr_mesh, n=20000, seed=0):
    """Monte-Carlo volumetric IoU in the same normalized frame as CD."""
    if not (gt_mesh.is_volume and pr_mesh.is_volume):
        return np.nan
    a, b = gt_mesh.copy(), pr_mesh.copy()
    for m in (a, b):
        m.apply_scale(1.0 / np.abs(m.vertices.max() - m.vertices.min()))
    lo = np.minimum(a.bounds[0], b.bounds[0])
    hi = np.maximum(a.bounds[1], b.bounds[1])
    q = np.random.default_rng(seed).uniform(lo, hi, size=(n, 3))
    ia = np.concatenate([a.contains(q[s:s + 1000]) for s in range(0, n, 1000)])
    ib = np.concatenate([b.contains(q[s:s + 1000]) for s in range(0, n, 1000)])
    union = (ia | ib).sum()
    return float((ia & ib).sum() / union) if union else np.nan


OPS = ["extrude", "cut", "union", "intersect", "revolve", "loft", "sweep", "fillet", "chamfer",
       "hole", "circle", "lineTo", "threePointArc", "polyline", "rect", "Workplane", "transformed"]


def code_complexity(code):
    f = {f"n_{op}": len(re.findall(rf"\.{op}\(|\b{op}\(", code)) for op in OPS}
    f["n_ops_total"] = sum(f.values())
    f["code_chars"] = len(code)
    return f


def boot_ci(x, stat, n=1000, seed=0):
    x = np.asarray(x)
    if len(x) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    s = [stat(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return (float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5)))


def score_one(job):
    r, gt_code, desc, gt_work, work, cfg, a = job
    uid = r["uid"]
    gp = os.path.join(gt_work, "out", gt_name(uid))
    pp = os.path.join(work, "out", pred_name(uid, r["draw"]))
    g = json.load(open(gp + ".json")) if os.path.exists(gp + ".json") else {"status": "missing"}
    q = json.load(open(pp + ".json")) if os.path.exists(pp + ".json") else {"status": "missing"}
    row = {"idx": r["idx"], "uid": uid, "gt_status": g["status"], "pred_status": q["status"],
           "pred_error": (q.get("error") or "")[:200], "finish_reason": r.get("finish_reason"),
           "n_gen_tokens": r.get("n_gen_tokens"),
           "gt_n_faces": g.get("n_faces"), "pred_n_faces": q.get("n_faces"),
           "pred_n_solids": q.get("n_solids"), "pred_brep_valid": q.get("brep_valid")}
    row.update({f"gt_{k}": v for k, v in code_complexity(gt_code).items()})
    row["cd"] = -1.0
    row["cd_centered"] = -1.0
    row["iou"] = np.nan
    dims = stated_dims(desc)
    row["pred_dim_err"] = dim_error(q.get("bbox"), dims)
    row["gt_dim_err"] = dim_error(g.get("bbox"), dims)
    if g["status"] == "ok" and q["status"] == "ok":
        try:
            gm = load_mesh(gp + ".stl")
            pm = load_mesh(pp + ".stl")
            G, P = sample(gm, a.seed), sample(pm, a.seed + 1)
            row["cd"] = float(chamfer_dist(normalize_pc(G), normalize_pc(P)) * 1000)
            row["cd_centered"] = float(chamfer_dist(centered(G), centered(P)) * 1000)
            if not a.no_iou:
                row["iou"] = iou(gm, pm, seed=a.seed)
        except Exception as e:  # noqa: BLE001
            row["pred_status"] = "mesh_error"
            row["pred_error"] = str(e)[:200]
    if a.fab and row["pred_status"] == "ok":
        row.update({f"pred_{k}": v for k, v in check_mesh(pp + ".stl", cfg, q.get("n_solids")).items()})
    if a.fab_gt and g["status"] == "ok":
        row.update({f"gt_{k}": v for k, v in check_mesh(gp + ".stl", cfg, g.get("n_solids")).items()})
    return row


def _init_worker(mem_gb):
    try:
        import resource
        b = int(mem_gb * 1024 ** 3)
        resource.setrlimit(resource.RLIMIT_AS, (b, b))
    except Exception:
        pass


def _safe_score(job):
    try:
        return score_one(job)
    except MemoryError:
        r = job[0]
        return {"idx": r["idx"], "uid": r["uid"], "eval_error": "MemoryError"}


def run_cached(jobs, cache, cache_p, a):
    """Score jobs in a process pool, appending each row to a cache file so a crash or a rerun
    resumes where it stopped. A job that kills its worker twice is recorded as eval_error."""
    from concurrent.futures.process import BrokenProcessPool
    todo = [j for j in jobs if j[0]["idx"] not in cache]
    tries = {}
    pbar = tqdm(total=len(jobs), initial=len(jobs) - len(todo))
    with open(cache_p, "a") as fc:
        while todo:
            in_flight = {}
            try:
                with ProcessPoolExecutor(a.jobs, initializer=_init_worker, initargs=(a.worker_mem_gb,)) as ex:
                    for j in todo:
                        in_flight[ex.submit(_safe_score, j)] = j
                    for fut in as_completed(in_flight):
                        row = fut.result()
                        cache[row["idx"]] = row
                        fc.write(json.dumps(row, default=float) + "\n")
                        fc.flush()
                        pbar.update(1)
                todo = []
            except BrokenProcessPool:
                todo = [j for j in todo if j[0]["idx"] not in cache]
                for j in todo[:a.jobs * 2]:  # the culprit is among the earliest unfinished jobs
                    tries[j[0]["idx"]] = tries.get(j[0]["idx"], 0) + 1
                dead = [j for j in todo if tries.get(j[0]["idx"], 0) >= 3]
                for j in dead:
                    row = {"idx": j[0]["idx"], "uid": j[0]["uid"], "eval_error": "worker_crash"}
                    cache[row["idx"]] = row
                    fc.write(json.dumps(row) + "\n")
                    pbar.update(1)
                todo = [j for j in todo if j[0]["idx"] not in cache]
                print(f"\nworker crashed; resuming {len(todo)} jobs", flush=True)
    pbar.close()
    return [cache[j[0]["idx"]] for j in jobs]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--preds", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--gt_work", default=None)
    p.add_argument("--name", default="B0")
    p.add_argument("--draw", type=int, default=0, help="which sample per prompt to score")
    p.add_argument("--out", default=None, help="output dir (default <work>/eval)")
    p.add_argument("--fab", action="store_true", help="also run printability checks on valid preds")
    p.add_argument("--fab_gt", action="store_true", help="also run printability checks on GT")
    p.add_argument("--target_mm", type=float, default=50.0)
    p.add_argument("--no_iou", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--jobs", type=int, default=os.cpu_count())
    p.add_argument("--worker_mem_gb", type=float, default=3.0, help="address-space cap per worker")
    a = p.parse_args()

    data = load_data(a.data)
    gt_work = a.gt_work or os.path.join(os.path.dirname(os.path.abspath(a.work)), "gt")
    out_dir = a.out or os.path.join(a.work, "eval")
    os.makedirs(out_dir, exist_ok=True)
    cfg = FabConfig(target_mm=a.target_mm, slicer=find_slicer(), seed=a.seed)

    preds = [r for r in load_jsonl(a.preds) if r["draw"] == a.draw]
    cache_p = os.path.join(out_dir, f"cache_{a.name}.jsonl")
    cache = {}
    if os.path.exists(cache_p):
        for line in open(cache_p):
            row = json.loads(line)
            cache[row["idx"]] = row
    jobs = [(r, extract_code(data[r["idx"]]["messages"][1]["content"]), data[r["idx"]]["messages"][0]["content"], gt_work, a.work, cfg, a) for r in preds]
    rows = run_cached(jobs, cache, cache_p, a)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, f"per_sample_{a.name}.csv"), index=False)

    # GT that failed to execute can't be scored; exclude and report the count.
    if "eval_error" not in df:
        df["eval_error"] = np.nan
    n_eval_err = int(df.eval_error.notna().sum())
    scored = df[(df.gt_status == "ok") & df.eval_error.isna()]
    valid = scored[scored.cd >= 0]
    invalid = scored.cd < 0
    s = {
        "name": a.name, "n_prompts": int(len(df)), "n_gt_failed_excluded": int((df.gt_status != "ok").sum()),
        "n_scored": int(len(scored)), "n_eval_errors_excluded": n_eval_err,
        "mean_cd": float(valid.cd.mean()), "median_cd": float(valid.cd.median()),
        "ir": float(invalid.mean() * 100),
        "mean_cd_ci95": boot_ci(valid.cd, np.mean), "median_cd_ci95": boot_ci(valid.cd, np.median),
        "ir_ci95": boot_ci(invalid.astype(float) * 100, np.mean),
        "mean_iou": float(valid.iou.mean()) if "iou" in valid else None,
        "mean_cd_centered": float(valid.cd_centered.mean()), "median_cd_centered": float(valid.cd_centered.median()),
        "median_cd_centered_ci95": boot_ci(valid.cd_centered, np.median),
        "dim_err_pred_median": float(scored.pred_dim_err.median()), "dim_err_gt_median": float(scored.gt_dim_err.median()),
        "dim_within5pct_pred": float((scored.pred_dim_err < 0.05).mean() * 100),
        "dim_within5pct_gt": float((scored.gt_dim_err < 0.05).mean() * 100),
        "n_with_stated_dims": int(scored.pred_dim_err.notna().sum() + scored.pred_dim_err.isna().sum() - scored.gt_dim_err.isna().sum()),
        "failure_breakdown": scored.loc[invalid, "pred_status"].value_counts().to_dict(),
        "truncated_generations": int((scored.finish_reason == "length").sum()),
        "fab_config": config_dict(cfg),
    }
    if a.fab and "pred_fab_ok_support" in df:
        v = valid.fillna({"pred_fab_ok_support": False, "pred_fab_ok_nosupport": False})
        s["fab_rate_support_all"] = float(scored.get("pred_fab_ok_support", pd.Series(dtype=bool)).fillna(False).astype(bool).mean() * 100)
        s["fab_rate_nosupport_all"] = float(scored.get("pred_fab_ok_nosupport", pd.Series(dtype=bool)).fillna(False).astype(bool).mean() * 100)
        s["fab_rate_support_given_valid"] = float(v.pred_fab_ok_support.astype(bool).mean() * 100)
        s["fab_rate_nosupport_given_valid"] = float(v.pred_fab_ok_nosupport.astype(bool).mean() * 100)
        reasons = v.pred_fab_reasons.fillna("").str.split(";").explode()
        s["fab_fail_reasons_given_valid_pct"] = (reasons[reasons != ""].value_counts() / len(v) * 100).round(2).to_dict()
    # complexity strata (tertiles of GT op count) so results can be reported per difficulty level
    if len(scored) >= 3:
        try:
            bins = pd.qcut(scored.gt_n_ops_total, 3, labels=["low", "mid", "high"], duplicates="drop")
            strata = {}
            for lvl, grp in scored.groupby(bins, observed=True):
                vv = grp[grp.cd >= 0]
                d = {"n": int(len(grp)), "ir": float((grp.cd < 0).mean() * 100),
                     "median_cd": float(vv.cd.median()) if len(vv) else None}
                if a.fab and "pred_fab_ok_nosupport" in grp:
                    d["fab_nosupport_all"] = float(grp.pred_fab_ok_nosupport.fillna(False).astype(bool).mean() * 100)
                strata[str(lvl)] = d
            s["by_complexity_tertile"] = strata
        except ValueError:
            pass

    with open(os.path.join(out_dir, f"summary_{a.name}.json"), "w") as f:
        json.dump(s, f, indent=2, default=str)

    lines = ["| Method | Mean CD (x1e3) | Median CD (x1e3) | IR % |", "|---|---|---|---|"]
    for k, v in PAPER.items():
        lines.append(f"| {k} | {v['mean_cd']:.2f} | {v['median_cd']:.2f} | {v['ir']:.2f} |")
    lines.append(f"| {a.name} (ours, n={s['n_scored']}) | {s['mean_cd']:.2f} "
                 f"[{s['mean_cd_ci95'][0]:.2f}, {s['mean_cd_ci95'][1]:.2f}] | {s['median_cd']:.3f} "
                 f"[{s['median_cd_ci95'][0]:.3f}, {s['median_cd_ci95'][1]:.3f}] | {s['ir']:.2f} "
                 f"[{s['ir_ci95'][0]:.2f}, {s['ir_ci95'][1]:.2f}] |")
    table = "\n".join(lines)
    with open(os.path.join(out_dir, f"replication_{a.name}.md"), "w") as f:
        f.write(table + "\n")
    print(table)
    print(json.dumps({k: v for k, v in s.items() if k != "fab_config"}, indent=2, default=str))


if __name__ == "__main__":
    main()
