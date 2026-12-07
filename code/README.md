# CAD-Coder baseline (B0) replication + printability evaluation

Pipeline for the midway report: run the released CAD-Coder checkpoint on the official
test set, reproduce CD / IR from the paper, and add fabrication (FDM) checks.

```
run_inference.py   GPU   vLLM generation, official prompt + sampling settings, k samples/prompt
execute.py         CPU   run every GT / predicted script in its own process (timeout, memory cap) -> STL + B-rep stats
evaluate.py        CPU   CD, IR, IoU (Text2CAD protocol), bootstrap CIs, complexity strata, printability
fab.py                   printability checker v2 (min wall, floating bodies, overhang width, build volume, optional slicer)
fab_dataset.py     CPU   filter-yield pilot on GT training shapes (pass rates + complexity of pass vs fail)
cad_worker.py            single-script executor used by execute.py
select_print_prompts.py  pre-registers the 8 prompts for the 32-print study (seed 0)
export_print_stls.py     exports one model's STLs for those prompts (50 mm, checker-chosen orientation)
tests/test_checker_v2.py checker v2 tests: 8 pilot prints + synthetic known answers
run_baseline.sh          end-to-end B0 run
```

## Setup (two envs: vLLM and CadQuery 2.3.1 pin different numpy versions)

```bash
conda create -n cadcoder-gen python=3.10 -y
conda run -n cadcoder-gen pip install vllm "huggingface_hub[cli]"

conda create -n cadcoder-eval python=3.10 -y
conda run -n cadcoder-eval pip install "numpy<2.0" cadquery==2.3.1 "trimesh>=4.0" scipy pandas tqdm rtree
```

CadQuery 2.3.1 is the version used in the paper. Generation needs one GPU with ≥24 GB
(7B fp16). Execution/evaluation are CPU-only and parallel (`--jobs`, default = all cores).

## Run

**Kaggle (free T4 x2):** use `cadcoder_b0_kaggle.ipynb`, which has all of this inlined. Inference there
uses `--tp 2` (two T4s, fp16, no quantization). If vLLM won't run on T4, add `--backend hf`.

**Own GPU:**

```bash
bash run_baseline.sh 1000      # fixed random subset (seed 0) of the 8,046 test prompts
bash run_baseline.sh 8046      # full test set
```

`run_inference.py` resumes if interrupted, and writes `<out>.meta.json` with
wall-clock time, generated tokens, and GPU name (use these for the compute section).

Training-data filter pilot (no GPU):

```bash
huggingface-cli download gudo7208/CAD-Coder cad_data_train_high.json --repo-type dataset --local-dir data
python execute.py     --data data/cad_data_train_high.json --gt_only --n 2000 --work work/train_high_gt
python fab_dataset.py --data data/cad_data_train_high.json --n 2000 --work work/train_high_gt
```

k samples per prompt (for rejection-sampling SFT / DPO pairs later):
`python run_inference.py --data data/cad_data_train_high.json --out runs/b0_train_k8.jsonl --n 500 --k 8`
then `execute.py` as above and `evaluate.py --draw d` for each draw.

## Evaluating trained models (B1 / M1 / M1′ / M2_repair)

`run_inference.py --lora <adapter dir>` applies a LoRA adapter from `training/qlora_train.py` on top of
B0, with the same prompts and sampling as B0. On a GPU notebook, use `lora_eval_kaggle.ipynb` (2×T4,
the same hardware as B0; attach the adapter folder as a Dataset) or `lora_eval_colab.ipynb` (one L4 or
A100; adapter in Drive). Both are built by `make_eval_notebook.py`; set `NAME` and the adapter path.
Then execute + evaluate exactly as for B0:

```bash
python run_inference.py --data data/cad_data_test_cot.json --out runs/m1_test1000.jsonl --n 1000 --tp 2 \
    --lora adapters/M1
python execute.py  --data data/cad_data_test_cot.json --preds runs/m1_test1000.jsonl --work work/m1 --gt_work work/gt
python evaluate.py --data data/cad_data_test_cot.json --preds runs/m1_test1000.jsonl --work work/m1 \
    --gt_work work/gt --name M1 --fab
```

## B1 / M1 training sets (complexity-matched)

`build_training_sets.py` builds both SFT sets from the checker-v2 labels of 2,000 `train_high` shapes
(`results/train_high_v2/fab_dataset.csv`, from `fab_dataset.py`); no CAD execution:

```bash
python code/build_training_sets.py --labels results/train_high_v2/fab_dataset.csv   # -> data/matched_v2/
```

M1 = 1,000 shapes that pass checker v2 without supports. B1 = 1,000 shapes drawn regardless of
printability with the same count in each of 15 strata (operation-count quintile x face-count tercile).
Writes `m1_train_1000.jsonl` / `b1_train_1000.jsonl` (CAD-Coder `{"messages": [...]}` rows, one per
line; use them directly as `DATA_FILE` in `training/`), the manifests, `complexity_matching_stats.csv`
and `matching_summary.json` (KS statistics, pass rates). Note: B1 and M1 share 517 examples and B1 is
79% printable, so the two differ on roughly 200 non-printable examples.

## M2: DPO data from B0's own samples

M2 went through two versions. Both start from the same k=8 samples. **Sampled pairs** (the original
plan) turned out to be almost empty, and that is a result in itself. **Repaired pairs (M2_repair)** are
what we trained.

### Step 1: k=8 B0 samples per training prompt, labelled with checker v2

`m2_sampling_kaggle.ipynb` (Kaggle, GPU T4 x2) draws k=8 samples from B0 for 1,000 `train_high` prompts
(seed 0). `--cot_prompt` rewrites the train file's short code-only prompt into the test-time CoT prompt
(`common.to_cot_prompt`), so pairs come from the prompt format we evaluate on; each output row stores
the exact `prompt` used. The notebook is generated by `make_sampling_notebook.py`; rebuild it after
editing any inlined file. Then, on CPU:

```bash
python execute.py --data data/cad_data_train_high.json --preds runs/m2_train_k8.jsonl --work work/m2 --gt_work work/m2_gt
python build_dpo_pairs.py label --data data/cad_data_train_high.json --preds runs/m2_train_k8.jsonl --work work/m2 --gt_work work/m2_gt
```

`label` writes `work/m2/labels_v2.jsonl`: for each of the 8,000 samples, the CD to the GT shape and the
full checker v2 result (`fab_ok_nosupport`, `fab_reasons`, `wall_p05_mm`, ...). Results are cached.

### Step 2a: sampled pairs (original M2): too few to train on

```bash
python build_dpo_pairs.py pairs --data data/cad_data_train_high.json --preds runs/m2_train_k8.jsonl --work work/m2 --out data_files
```

`pairs` builds pairs from the same prompt: chosen = printable without supports with CD <= rejected CD +
delta (default 1.0, x1e3), rejected = executes but fails a printability check, at most 2 pairs per
prompt. It writes `m2_dpo_pairs.jsonl`, `m1prime_sft.jsonl` (chosen samples only, for M1′) and
`m2_pair_yield.json` (pair yield over a grid of delta values).

**Result: printability is set by the prompt, not by sampling.** Of the 986 prompts where all 8 samples
executed, 741 are printable 8/8, 223 are printable 0/8, and only 22 are mixed. That gives **32 pairs from
20 prompts**, too few for DPO. The failures are mostly faithful to the spec: the GT shape itself is
printable for only 11 of the 223 "never printable" prompts, so B0 draws the thin walls the description
asks for. On the test set B0 is 89.1% printable without supports vs 87.1% for the GT shapes.

### Step 2b: repaired pairs (M2_repair): the M2 we trained

Rather than wait for a printable sample to appear, `build_repair_pairs.py` (Yujia) creates the chosen
side by **minimally editing a failing sample's code until it prints**:

```bash
python build_repair_pairs.py --samples runs/m2_train_k8.jsonl --labels work/m2/labels_v2.jsonl \
    --work work/m2_repair --out data_files/m2_repair_dpo_pairs.jsonl --per_prompt 2 --anchors 100
```

1. **Pick the failures to repair:** samples that execute and fail checker v2 **only** because of thin
   walls (`fab_reasons == "thin_wall"`), with distinct code per prompt. That gives 878 samples from
   239 prompts.
2. **Generate candidate edits.** The size of the edit comes from the measured thinnest wall:
   `d = (0.6 mm - wall_p05_mm) * L / 50`, where L is the part's longest side. That is how much
   thicker the wall must be at the 50 mm print scale. The candidate edits are:
   - add d to one length literal: in `.extrude()`, `.rect()`, `.box()`, or a variable named like
     depth/thick/height/width;
   - change one radius: in `.circle()` or a radius variable (+d/2 for a rod, -d or +d for the inner or
     outer wall of a ring);
   - shrink one hole loop toward its centroid by d (or all hole loops together), which thickens the
     wall around the hole.

   Candidates are tried in order of how closely the edited number matches the measured wall, at most
   8 per sample.
3. **Verify each candidate, and keep the first that passes all of:**
   - re-execute the edited code;
   - same number of solids as before;
   - checker v2: printable without supports;
   - CD(edited, original) <= 1.0 (x1e3), so the shape barely changes.
4. **Build the pair.** rejected = the original response. chosen = the same response with only the edited
   numbers in the code block changed. The `<think>` reasoning is left as it was, so it may still quote the
   old value. The preference signal is therefore exactly "thicken
   the feature that is too thin, change nothing else". At most 2 pairs per prompt.
5. **Add anchors (`--anchors 100`)** for prompts whose 8 samples all pass. chosen = the faithful sample;
   rejected = the same sample with its thinnest extrude needlessly thickened by 0.5 mm at print scale.
   This teaches the model not to thicken parts that are already printable.

Every attempt is cached in `<work>/attempts.jsonl`, so the script resumes. It writes
`m2_repair_dpo_pairs.jsonl` (same `{"prompt","chosen","rejected","meta"}` format as M2; `meta.type` is
`repair` or `anchor`, and `meta.edit` shows the change, e.g. `0.0033->0.0045` or `shrink_loop0`) and
`m2_repair_dpo_pairs_summary.json`.

**Yield:** 485 of the 878 failing samples were repaired, and 393 had no candidate that passed. With at
most 2 per prompt, that gives **278 repair pairs from 141 prompts, plus 100 anchors = 378 pairs**.

- Edit types: 202 single-number edits and 76 hole-loop shrinks.
- Thinnest wall (median) goes from 0.25 mm to 0.60 mm.
- CD to the original shape is 0.039 (median).
- The other 98 prompts have their thin features in sketch geometry that the rules don't cover. These
  are left out, not forced.

**Independent re-check** (all 756 responses re-run through `execute.py` + `build_dpo_pairs.py label`):
- 278/278 chosen execute and are printable without supports.
- 278/278 rejected execute and fail only `thin_wall`.
- 100/100 anchor chosen are printable.
- CD to GT changes by +0.022 (median) and +0.147 (max), x1e3.

**Training:** `MODE="dpo"`, `NAME="M2_repair"`, 48 steps (2 epochs), with the same trainer settings as
every other model. The trainer kept 373 pairs and dropped 5 that are longer than 3,072 tokens (data hash
`c768c5b465561fb3`). Ran on one Colab L4 in 101 min. Loss went from 0.693 to about 0.35–0.40, and the
reward margin from 0 to about 1.0.

## M3: print constraint in the prompt (no training)

`constraint_prompts.py` writes the prompt files; `run_inference.py --idx_file --suffix_file` appends the
text to each user prompt (and stores the full `prompt` in every output row).

```bash
python constraint_prompts.py --data data/cad_data_test_cot.json --n 1000 --gt_work work/gt --out_dir pc_code
python run_inference.py --data data/cad_data_test_cot.json --out runs/full_B0_numeric.jsonl \
    --idx_file pc_code/idx.json --suffix_file pc_code/suffix_numeric.json --seed 0 --tp 2
```

`numeric` states the limits in the description's units (wall >= 0.009 L, overhang <= 0.1 L, L = GT
longest side; 15 prompts whose GT does not run use the longest stated dimension, `desc_dims.py`), which is
checker v2's 0.45 mm / 5 mm at the 50 mm print scale. Kaggle: `full_constraint_kaggle.ipynb` (1,000 prompts)
and `prompt_constraint_kaggle.ipynb` (198-prompt pilot, three variants). Results: `results/M3_prompt_constraint/`.

## M4: SFT with printing rules (SFTc)

```bash
python build_sftc.py --k8 runs/m2_train_k8.jsonl --pairs results/M2_repair/m2_repair_dpo_pairs.jsonl \
    --plan results/M4_sftc/plan.json --out sftc_train.jsonl
```

836 examples: (A) prompt + constraint -> rule-repaired response (278), (B) prompt + constraint -> already
printable response (278), (C) prompt only -> original response (280). Constrained responses get an extra
"Print constraint check" step at the end of `<think>`. Trained with `training/sftc_train_kaggle.ipynb`
(shared trainer, same settings as B1/M1, 100 steps), evaluated with `full_constraint_kaggle.ipynb`
(`NAME = "SFTc"`). Results: `results/M4_sftc/`.

## M5: rule repair after generation (no training)

```bash
python repair_after_gen.py --per_sample results/B0/per_sample_B0_v2.csv \
    --preds results/B0/b0_test1000.jsonl --work work/m5 --out_dir results/M5_repair_after_gen
```

Applies `build_repair_pairs.repair_one` (same rules and acceptance checks as M2_repair) to the 53 B0 test
outputs that fail only on thin walls; 30 are repaired. Results: `results/M5_repair_after_gen/`.

## Analyses (`analysis/`)

| Script | Question |
|---|---|
| `prompt_determinism.py` | Do B0's 8 samples of a prompt differ in printability? (almost never) |
| `scale_sweep.py` | Which failures would pass if printed larger than 50 mm? |
| `plate_check.py` | Are thin walls plates whose thickness the description asks for? |

Numbers: `results/analysis/README.md`.

## Metric definitions (what goes into Section 2)

| Metric | Definition |
|---|---|
| IR (%) | % of prompts whose generated script does not yield a non-empty solid: syntax/runtime error, no variable `r`, >30 s timeout, worker crash, or zero volume. |
| Chamfer Distance | Text2CAD protocol, same as CAD-Coder: 8192 points sampled uniformly on each mesh surface; each cloud divided by its own scalar coordinate range (max − min), no centering; CD = mean squared NN distance GT→pred + pred→GT; ×10³. Mean and median over valid predictions only. |
| IoU | Ours: both meshes scaled like CD; 20k uniform points in the joint bounding box; \|A∩B\| / \|A∪B\|. Only for closed meshes. |
| Printable (w/ supports) | After scaling the longest side to 50 mm: mesh is closed, and ≤ 5% of sampled surface area has local wall thickness < 0.8 mm (2× 0.4 mm nozzle). If PrusaSlicer is on PATH, slicing must also succeed. |
| Printable (no supports) | Additionally exactly one solid body, and in the best of 6 axis-aligned orientations ≤ 2% of surface area overhangs > 45° (faces on the bed excluded). |
| CD (centered) | Ours: same as CD but each cloud has its centroid subtracted first (translation-invariant). Reported as a diagnostic. |
| Dimension error | Ours: mean relative error between the sorted bbox extents and the final dimensions stated in the prompt (only for prompts stating exactly one length/width/height triple, i.e. single-part). |
| Complexity | From GT code: counts of CadQuery ops (extrude, cut, union, hole, fillet, circle, lineTo, arc, …); from B-rep: #faces. Results are reported per tertile of op count. |

All thresholds are in `FabConfig` (fab.py) and saved into every summary JSON.
These are **proxy** labels. The physical prints exist to check them.

## Things to report honestly

* Against the released GT CadQuery code, CD does not match the paper (median 6.95 vs 0.17 on 1000 prompts). The model applies the sketch scale twice; this is harmless for single-part shapes (median 0.25) but breaks multi-part assemblies. See b0_midway_results/FINDINGS.md.
* `evaluate.py` caches per-sample rows (`cache_<name>.jsonl`), so reruns and crashes resume. Workers are memory-capped (`--worker_mem_gb`).

* Sampling: the official script samples (T = 0.7, top_p = 0.7), so IR/CD vary slightly between
  seeds. The paper doesn't state its decoding settings. Report the seed, or run 2–3 seeds.
* CD noise floor: two identical shapes give CD ≈ 0.04–0.13 (×10³) purely from random point
  sampling. The paper's median (0.17) is close to that floor.
* Prompts whose GT fails to execute are excluded and counted (`n_gt_failed_excluded`).
* Using a subset (e.g. 1000 of 8046) is fine (course §1.5), but state it in the table.

## Tested

Execution/evaluation/printability were tested on CPU with CadQuery 2.8 / trimesh 4 using
hand-written fixtures covering exact match, dimension error, syntax error, infinite loop,
missing `r`, non-existent `.scale()`, a thin plate, a disconnected two-body part, a torus
(overhang), and a sphere (OCC pole triangles). `run_inference.py` has not been run here
(no GPU in the dev box). Its loop / resume / meta logic was tested with a mock backend. Do a
20-prompt smoke test first (`--n 20`). Subsets are nested per seed, so the smoke-test outputs
are reused when you rerun with `--n 1000` on the same output file.
