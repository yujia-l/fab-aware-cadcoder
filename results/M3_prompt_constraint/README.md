# M3: print constraint in the prompt (no training)

B0 (released CAD-Coder, no adapter) with a fabrication requirement appended to every test prompt.
Poster name: **M3 · prompt constraint**.

## Constraint text
`code/constraint_prompts.py` (`GENERIC`, `numeric(l)`), appended after the description:

> Fabrication requirement: this part will be 3D-printed on an FDM printer (0.4 mm nozzle) without support
> material, after scaling it so that its longest side is 50 mm. Therefore:
> 1. Every wall, plate, rib or rod must be at least X units thick (the longest overall dimension is about L units).
> 2. All solids must touch or overlap, so the part is one connected piece that can rest on the print bed.
> 3. No unsupported overhang may stick out more than Y units.
> If the description asks for something thinner or disconnected, change only that feature, as little as
> needed (e.g. thicken it to the minimum), and keep every other dimension as described.

`numeric`: X = 0.009 L, Y = 0.1 L, with L the GT part's longest bbox side (`gt_longest.json`; for the 15
prompts whose GT code does not run, the longest dimension stated in the description, `code/desc_dims.py`).
At the 50 mm print scale this is exactly checker v2's limits (0.45 mm walls, 5 mm overhang width).
`generic` states the same rules as percentages of the longest side (no numbers from the GT).

Reproduce the prompt files (byte-identical to what was run):
```bash
python code/constraint_prompts.py --data data/cad_data_test_cot.json --n 1000 --gt_work work/gt --out_dir pc_code
python code/run_inference.py --data data/cad_data_test_cot.json --out runs/full_B0_numeric.jsonl \
    --idx_file pc_code/idx.json --suffix_file pc_code/suffix_numeric.json --seed 0 --tp 2
```
Kaggle notebook: `code/full_constraint_kaggle.ipynb` (`NAME = "B0"`, `LORA_DIR = None`).

## Files
- `m3_test1000.jsonl` (+ `.meta.json`): the same 1,000 test prompts and sampling as B0 (seed 0, T = 0.7,
  top_p = 0.7, 4,096 tokens, vLLM fp16, Kaggle 2×T4). Each row also stores the full `prompt`.
- `per_sample_M3.csv`, `summary_M3.json`, `replication_M3.md`: `execute.py` + `evaluate.py --fab` (checker v2).
- `gt_longest.json`: L per test prompt.
- `pilot/`: the 198-prompt pilot (below).

## Result (985 prompts whose GT executes)

| | B0 | M3 |
|---|---|---|
| IR % | 0.91 | 1.83 |
| Printable w/o supports %, valid outputs | 90.0 | 90.7 |
| Printable w/o supports %, all prompts | 89.1 | 89.0 |
| Thin wall / floating / overhang, % of valid | 5.84 / 3.18 / 2.05 | 5.79 / 2.69 / 1.96 |
| Median CD ×10³ | 6.95 | 7.86 |

Paired (prompts valid for both, n = 963): 11 fail -> pass, 5 pass -> fail (exact McNemar p = 0.21).
Stating the rule barely moves printability: most failures are features the description asks for.

## Pilot (`pilot/`, done first)
198 test prompts from B0's 1,000: all 98 where B0's output ran but failed checker v2, plus 100 random ones
where it passed (`pilot_prompts.json`). Three variants on the same prompts: `none` (fresh control),
`generic`, `numeric`. Notebook: `code/prompt_constraint_kaggle.ipynb`.

| Variant | Printable w/o supports, all 198 | B0-fail prompts now printable | B0-pass prompts still printable |
|---|---|---|---|
| none | 52.0% | 3 / 98 | 100 / 100 |
| generic | 54.0% | 9 / 98 | 98 / 100 |
| numeric | 56.1% | 12 / 98 | 99 / 100 |

`numeric` helped most, so the full run used it.
