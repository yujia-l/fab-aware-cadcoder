"""Print-constraint text appended to the prompt (M3 = prompt constraint, M4 = SFTc).

Two variants:
  generic  relative rules: wall >= 0.9% of the longest side, overhang <= 10% of the longest side
  numeric  the same rules as numbers in the description's units, from the GT part's longest side
           (or, if the GT code does not run, the longest dimension stated in the description; desc_dims.py)
           (0.9% of 50 mm = 0.45 mm = checker v2's wall limit; 10% of 50 mm = 5 mm = its overhang limit)

Writes the files run_inference.py reads with --idx_file / --suffix_file:
  <out_dir>/idx.json             {"idx": [...]}
  <out_dir>/suffix_generic.json  {idx: text}
  <out_dir>/suffix_numeric.json  {idx: text}
  <out_dir>/gt_longest.json      {idx: longest GT bbox side}

  # the 1,000 test prompts used for B0..M5 (seed 0), GT longest side from execute.py --gt_only outputs
  python constraint_prompts.py --data data/cad_data_test_cot.json --n 1000 --gt_work work/gt --out_dir pc_code
  # or reuse the stored longest sides (results/M3_prompt_constraint/gt_longest.json)
  python constraint_prompts.py --gt_longest results/M3_prompt_constraint/gt_longest.json --out_dir pc_code
"""
import argparse
import json
import os

GENERIC = ("\n\nFabrication requirement: this part will be 3D-printed on an FDM printer (0.4 mm nozzle) without "
           "support material, after scaling it so that its longest side is 50 mm. Therefore:\n"
           "1. Every wall, plate, rib or rod must be at least 0.9% of the part's longest overall dimension thick.\n"
           "2. All solids must touch or overlap, so the part is one connected piece that can rest on the print bed.\n"
           "3. No unsupported overhang may stick out more than 10% of the part's longest overall dimension.\n"
           "If the description asks for something thinner or disconnected, change only that feature, as little as "
           "needed (e.g. thicken it to the minimum), and keep every other dimension as described.")


def numeric(l):
    """GENERIC with the thresholds written as numbers for a part whose longest side is l units."""
    return (GENERIC
            .replace("at least 0.9% of the part's longest overall dimension thick",
                     f"at least {0.009 * l:.4f} units thick (the longest overall dimension is about {l:.3f} units)")
            .replace("more than 10% of the part's longest overall dimension", f"more than {0.1 * l:.3f} units"))


def gt_longest_from_work(data_path, n, seed, gt_work):
    from common import load_data, select_indices
    from desc_dims import longest_stated
    from execute import gt_name
    data = load_data(data_path)
    out = {}
    for i in select_indices(len(data), n, seed):
        uid = os.path.basename(data[i].get("model_path", f"sample_{i}")).replace(".pth", "")
        p = os.path.join(gt_work, "out", gt_name(uid) + ".json")
        r = json.load(open(p)) if os.path.exists(p) else {}
        if r.get("status") == "ok" and r.get("bbox"):
            out[str(i)] = round(max(r["bbox"]), 5)
        else:  # GT code does not run (15 of the 1,000): longest dimension stated in the description
            l = longest_stated(data[i]["messages"][0]["content"])
            if l:
                out[str(i)] = round(l, 5)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gt_longest", help="json {idx: longest side}; skips --data/--gt_work")
    p.add_argument("--data")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gt_work", help="execute.py --gt_only work dir")
    p.add_argument("--out_dir", required=True)
    a = p.parse_args()
    gl = json.load(open(a.gt_longest)) if a.gt_longest else gt_longest_from_work(a.data, a.n, a.seed, a.gt_work)
    idx = sorted(int(k) for k in gl)
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump({"idx": idx}, open(os.path.join(a.out_dir, "idx.json"), "w"))
    json.dump({str(i): GENERIC for i in idx}, open(os.path.join(a.out_dir, "suffix_generic.json"), "w"))
    json.dump({str(i): numeric(gl[str(i)]) for i in idx}, open(os.path.join(a.out_dir, "suffix_numeric.json"), "w"))
    json.dump({str(i): gl[str(i)] for i in idx}, open(os.path.join(a.out_dir, "gt_longest.json"), "w"))
    print(len(idx), "prompts ->", a.out_dir)


if __name__ == "__main__":
    main()
