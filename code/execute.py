"""Execute GT and/or predicted CadQuery code in parallel, each in its own process.

  python execute.py --data data/cad_data_test_cot.json --preds runs/b0_test1000.jsonl --work work/b0
  python execute.py --data data/cad_data_test_cot.json --gt_only --n 1000 --work work/gt

Layout under --work:  code/<name>.py  out/<name>.json  out/<name>.stl
GT results are cached, so later models only execute their own predictions.
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

from common import extract_code, load_data, load_jsonl, select_indices

HERE = os.path.dirname(os.path.abspath(__file__))


def run_one(code, name, work, timeout, mem_gb, force=False):
    code_p = os.path.join(work, "code", name + ".py")
    out_p = os.path.join(work, "out", name)
    if not force and os.path.exists(out_p + ".json"):
        return
    with open(code_p, "w", encoding="utf-8") as f:
        f.write(code)
    try:
        subprocess.run([sys.executable, os.path.join(HERE, "cad_worker.py"), code_p, out_p, str(mem_gb)],
                       timeout=timeout, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not os.path.exists(out_p + ".json"):
            raise RuntimeError("worker crashed (segfault/OOM kill)")
    except subprocess.TimeoutExpired:
        json.dump({"status": "timeout", "error": f">{timeout}s"}, open(out_p + ".json", "w"))
    except Exception as e:  # noqa: BLE001
        json.dump({"status": "error", "error": str(e)}, open(out_p + ".json", "w"))


def gt_name(uid):
    return f"gt_{uid}"


def pred_name(uid, draw):
    return f"pred_{uid}_d{draw}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=None, help="CAD-Coder json (not needed with --preds_only)")
    p.add_argument("--preds", help="jsonl from run_inference.py")
    p.add_argument("--gt_only", action="store_true")
    p.add_argument("--preds_only", action="store_true", help="skip GT (IR / printability need no GT)")
    p.add_argument("--n", type=int, default=None, help="with --gt_only: subset size")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--work", required=True)
    p.add_argument("--gt_work", default=None, help="where GT outputs live (default: <work>/../gt)")
    p.add_argument("--timeout", type=float, default=30)
    p.add_argument("--mem_gb", type=float, default=4)
    p.add_argument("--jobs", type=int, default=os.cpu_count())
    p.add_argument("--force", action="store_true")
    a = p.parse_args()

    data = load_data(a.data) if a.data else None
    gt_work = a.gt_work or os.path.join(os.path.dirname(os.path.abspath(a.work)), "gt")
    jobs = []  # (code, name, workdir)
    if a.gt_only:
        idxs = select_indices(len(data), a.n, a.seed)
        gt_work = a.work
    else:
        preds = load_jsonl(a.preds)
        idxs = sorted({r["idx"] for r in preds})
        for r in preds:
            jobs.append((r["code"], pred_name(r["uid"], r["draw"]), a.work))
    for i in ([] if a.preds_only else idxs):
        uid = os.path.basename(data[i].get("model_path", f"sample_{i}")).replace(".pth", "")
        # GT may or may not be wrapped in ```python fences; extract_code handles both
        jobs.append((extract_code(data[i]["messages"][1]["content"]), gt_name(uid), gt_work))

    for w in {j[2] for j in jobs}:
        os.makedirs(os.path.join(w, "code"), exist_ok=True)
        os.makedirs(os.path.join(w, "out"), exist_ok=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        list(tqdm(ex.map(lambda j: run_one(*j, a.timeout, a.mem_gb, a.force), jobs), total=len(jobs)))
    print(f"executed {len(jobs)} scripts; GT dir={gt_work}")


if __name__ == "__main__":
    main()
