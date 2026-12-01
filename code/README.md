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
