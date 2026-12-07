# M5: rule repair after generation (no training)

B0's test outputs, post-processed with the same rule repair that built the M2_repair DPO pairs.
Poster name: **M5 · repair after generation**.

```bash
python code/repair_after_gen.py --per_sample results/B0/per_sample_B0_v2.csv \
    --preds results/B0/b0_test1000.jsonl --work work/m5 --out_dir results/M5_repair_after_gen
```

1. Take B0 outputs that execute and fail checker v2 **only** because of thin walls (GT executes): 53.
2. For each, try at most 8 candidate edits from `build_repair_pairs.repair_one`: one length/radius
   literal, or shrink a hole loop, sized to bring the thinnest wall to 0.6 mm at the 50 mm print scale.
3. Keep the first candidate that re-executes with the same number of solids, passes checker v2 without
   supports, and has CD <= 1.0 (×10³) to B0's original shape. Everything else stays as B0 produced it.

## Files
- `attempts.jsonl`: one line per attempt (`ok`, the repaired `code`, `edit` such as `0.0033->0.0045` or
  `shrink_loop0`, `cd_to_orig`, new `wall_p05_mm`; or `why` it failed).
- `fixed_idx.json`: the 30 test indices that were repaired.
- `summary_M5.json`.

## Result
30 of 53 repaired (26 single-number edits, 4 hole-loop shrinks); median CD to B0's shape 0.07 (×10³).
Printable without supports, valid outputs: **90.0% -> 93.0%** (878 -> 908 of 976); all 985 prompts:
89.1% -> 92.2%. IR is B0's (0.91%). No pass -> fail by construction. The other 23 thin walls are in sketch
geometry the rules don't cover, and floating-body / overhang failures are not touched.
