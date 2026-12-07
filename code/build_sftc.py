"""Build the constraint-conditioned SFT set (SFTc).

Teaches B0 to follow a print constraint written in the prompt, and to stay faithful when there is none.
All responses are B0's own k=8 samples (CoT format), so the output format is unchanged (unlike M1).

  A  prompt + constraint, sample fails (thin wall)  -> repaired response (278, from m3_dpo_pairs repair pairs)
  B  prompt + constraint, sample already printable  -> original response (278, from all-8-pass prompts)
  C  prompt only (no constraint)                    -> original response
       141 failing originals (one per repair prompt) + 139 passing (other all-pass prompts)
Constraint text: the same two variants as the prompt-constraint test (generic / numeric), 50/50 at random.
Constrained examples get one extra reasoning step before </think> ("7. Print constraint check": what was
thickened, or that nothing needed changing), so the model learns to reason about the constraint explicitly.
Numeric thresholds use the longest final dimension stated in the description (desc_dims.py; within 10% of the
GT bbox for 81% of test prompts); prompts where none is found get the generic text.

python build_sftc.py --k8 runs/m2_train_k8.jsonl --pairs results/M2_repair/m2_repair_dpo_pairs.jsonl \
    --plan results/M4_sftc/plan.json --out sftc_train.jsonl
"""
import argparse
import json
import random

from constraint_prompts import GENERIC, numeric
from desc_dims import longest_stated


def add_check(response, edit=None):
    """Insert an explicit constraint-check step at the end of the <think> block."""
    if edit is None:
        step = ("7. **Print constraint check**:\n   - Every feature already meets the minimum thickness\n"
                "   - No changes needed; keep the dimensions as described\n")
    elif "->" in edit:
        old, new = edit.split("->")
        step = (f"7. **Print constraint check**:\n   - The thinnest feature is below the minimum thickness\n"
                f"   - Change {old} to {new} to thicken it; keep every other dimension as described\n")
    else:
        step = ("7. **Print constraint check**:\n   - The wall around an inner loop is below the minimum thickness\n"
                "   - Shrink that inner loop so the wall is thick enough; keep every other dimension\n")
    if "</think>" not in response:
        return response
    head, tail = response.split("</think>", 1)
    return head.rstrip("\n") + "\n\n" + step + "</think>" + tail


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--k8", required=True)
    p.add_argument("--pairs", required=True)
    p.add_argument("--plan", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rng = random.Random(a.seed)
    K = {(r["idx"], r["draw"]): r for r in map(json.loads, open(a.k8))}
    rep = {(q["meta"]["idx"], q["meta"]["draw"]): q for q in map(json.loads, open(a.pairs))
           if q["meta"]["type"] == "repair"}
    plan = {k: [tuple(x) for x in v] for k, v in json.load(open(a.plan)).items()}

    def longest(key):
        return longest_stated(K[key]["prompt"])

    def constraint(key):
        if rng.random() < 0.5:
            return GENERIC, "generic"
        l = longest(key)
        return (numeric(l), "numeric") if l else (GENERIC, "generic")

    rows, skipped = [], 0
    for part, keys in plan.items():
        for key in keys:
            k = K[key]
            if part == "A":
                suf, kind = constraint(key)
                rows.append({"prompt": k["prompt"] + suf, "completion": add_check(rep[key]["chosen"], rep[key]["meta"]["edit"]),
                             "meta": {"part": "A_repair", "constraint": kind, "idx": key[0], "draw": key[1]}})
            elif part == "B":
                suf, kind = constraint(key)
                rows.append({"prompt": k["prompt"] + suf, "completion": add_check(k["response"]),
                             "meta": {"part": "B_keep", "constraint": kind, "idx": key[0], "draw": key[1]}})
            else:
                rows.append({"prompt": k["prompt"], "completion": k["response"],
                             "meta": {"part": "C_" + part[1:], "constraint": "none", "idx": key[0], "draw": key[1]}})
    rng.shuffle(rows)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print(len(rows), "examples", dict(Counter((r["meta"]["part"], r["meta"]["constraint"]) for r in rows)))


if __name__ == "__main__":
    main()
