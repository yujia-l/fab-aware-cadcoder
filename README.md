# Learning to Generate Printable 3D Models through Fabrication-Aware Fine-Tuning

10-423 Generative AI course project (Yujia Liu, Zhuoyang Wu, Samatva Kasat).
Starting point: the released [CAD-Coder](https://huggingface.co/gudo7208/CAD-Coder) checkpoint
(Qwen2.5-7B-Instruct after SFT + GRPO), which writes CadQuery code from a text description.

## Conditions

| | What it is | Owner |
|---|---|---|
| **B0** | released CAD-Coder, no extra training (done, `results/B0/`) | Yujia |
| **B1** | SFT on random train samples, complexity-matched to M1 (control) | Zhuoyang |
| **M1** | SFT on train samples that pass the printability checker | Yujia |
| **M2** | DPO on sampled pairs: k=8 B0 samples per prompt; chosen = printable & close to GT, rejected = not printable. **Only 32 pairs** (printability is set by the prompt), so it is reported as a finding, not trained | Samatva |
| **M2_repair** | DPO on repaired pairs: rejected = a B0 sample that fails only on thin walls; chosen = the same sample with one number (or hole loop) minimally edited until checker v2 passes; plus 100 "don't over-thicken" anchors. 378 pairs, 48 steps (see `code/README.md`) | Yujia (data), Samatva (training) |
| **M3** | B0 + print constraint appended to every test prompt (min wall, one piece, max overhang, as numbers from the part's size), no training (`results/M3_prompt_constraint/`) | Yujia |
| **M4** (SFTc) | SFT on 836 examples teaching B0 to follow that constraint (repaired responses when the sample is too thin, unchanged ones otherwise, plus unconstrained prompts); evaluated with the constraint in the prompt (`results/M4_sftc/`) | Yujia |
| **M5** | B0 + the M2_repair rules applied after generation to outputs that fail only on thin walls, no training (`results/M5_repair_after_gen/`) | Yujia |

Poster names: B0, B1, M1 as above; poster **M2** = `M2_repair`; **M3** = prompt constraint; **M4** = SFTc;
**M5** = repair after generation. All results side by side: `results/SUMMARY.md`.

All models start from B0 with the same QLoRA config. B1 and M1 differ **only** in the data file.

## Shared evaluation protocol (do not change)
- Same 1000 test prompts: `select_indices(8046, 1000, seed=0)` in `code/common.py`
- Official sampling: system prompt "You are a helpful assistant.", T=0.7, top-p=0.7, max_tokens=4096
- `execute.py` → `evaluate.py --fab` (checker **v2**, `code/fab.py`) → `export_print_stls.py` for the 8 print prompts
- CD follows the Text2CAD protocol (8192 points, scale-normalized, ×1000); mean/median over valid outputs; IR = % invalid

## Layout
```
code/           pipeline: generation, execution, evaluation, checker v2, print-study scripts (see code/README.md)
training/       shared QLoRA SFT + DPO notebook/script
data/           not tracked: put the CAD-Coder json files here (see data/README.md)
docs/           CHECKER_V2.md (checker changes + validation), FINDINGS.md (B0 analysis)
results/B0/     B0 generations (1000 prompts), per-sample metrics + summary under checker v2
results/train_high_v2/  checker-v2 labels for 2,000 train_high shapes + B1/M1 matching (manifests, stats, KS)
results/<MODEL>/        B1, M1, M2_repair, M3_prompt_constraint, M4_sftc, M5_repair_after_gen: generations + metrics
results/analysis/       prompt determinism, print-size sweep, plate check (poster takeaways)
print_study/    print study: pre-registered prompts, STLs, checker validation prints (validation/v_results.json)
```

## Timeline (poster PDF due Wed Dec 2, presentation Fri Dec 4, final report Dec 10)
- **Mon:** checker v2 (done) · shared QLoRA notebook + start M2 sampling · relabel train set with v2, build B1/M1 data files · poster template
- **Tue:** train B1 / M1 / M2, one model each on our own Kaggle (run 20 steps first to time it; save checkpoints to output)
- **Wed before 1pm:** eval on the 1000 test prompts + `export_print_stls.py`, push results here
- **Wed after 1pm:** 32 prints + results table/plots, poster assembly

## Conventions
- Don't commit large files: model checkpoints, raw data, the `work/` execution folders (see `.gitignore`).
  Share checkpoints via Kaggle datasets / Drive and put the link in the results folder README.
- Put each model's outputs in `results/<MODEL>/` with the same file names as `results/B0/`.
- Work on a branch, open a PR, or at least pull before you push.
