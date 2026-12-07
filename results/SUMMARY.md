# All models on the shared test set

Poster names = repo names, except: poster **M2** = `M2_repair` (DPO on repaired pairs), poster **M3** =
prompt constraint, poster **M4** = SFTc (SFT with printing rules), poster **M5** = repair after generation.

Same 1,000 test prompts (seed 0), same sampling (T = 0.7, top_p = 0.7, 4,096 tokens, vLLM fp16, Kaggle 2×T4),
scored with `execute.py` + `evaluate.py --fab` (checker v2) on the 985 prompts whose GT executes.
B1/M1 code re-extracted with `code/reextract_lenient.py` (identical to the standard extractor on B0).

| Metric | B0 | B1 | M1 | M2_repair | M3 | M4 | M5 |
|---|---|---|---|---|---|---|---|
| Training | released CAD-Coder | SFT, 1k matched random | SFT, 1k printable-only | DPO, 373 repair pairs | none: B0 + constraint in prompt | SFT, 825 constraint examples (SFTc) + constraint in prompt | none: B0 + rule repair after generation |
| IR % | 0.91 | 1.73 | 8.22 | 0.71 | 1.83 | 1.02 | 0.91 |
| Printable w/o supports %, all prompts | 89.1 | 88.9 | 82.1 | 89.4 | 89.0 | 90.2 | 92.2 |
| Printable w/o supports %, valid outputs | 90.0 | 90.5 | 89.5 | 90.1 | 90.7 | 91.1 | 93.0 |
| Printable with supports %, all prompts | 93.3 | 92.4 | 86.1 | 93.4 | 92.5 | 94.8 | 96.3 |
| Thin wall / floating / overhang, % of valid | 5.84 / 3.18 / 2.05 | 5.99 / 2.69 / 2.07 | 6.19 / 3.54 / 1.88 | 5.93 / 2.97 / 2.04 | 5.79 / 2.69 / 1.96 | 4.21 / 3.28 / 2.67 | 2.77 / 3.18 / 2.05 |
| Printable w/o supports %, low / mid / high complexity | 92.8 / 93.3 / 79.9 | 92.8 / 93.0 / 79.5 | 87.5 / 86.3 / 71.0 | 93.4 / 93.8 / 79.5 | 92.2 / 92.7 / 80.9 | 95.8 / 93.3 / 79.9 | 97.3 / 95.5 / 82.3 |
| Median CD ×10³ | 6.95 | 8.70 | 4.68 | 8.31 | 7.86 | 8.78 | ≈ B0 |
| Median centered CD ×10³ | 4.06 | 3.38 | 1.81 | 4.41 | 4.37 | 4.95 | ≈ B0 |
| Stated dims within 5%, % of all scored | 1.6 | 31.7 | 26.3 | 1.7 | 1.4 | 1.9 | ≈ B0 |

Paired tests (printable without supports, prompts valid for both models; exact McNemar):
- B0 -> B1: 17 fail -> pass, 13 pass -> fail (n = 961, p = 0.58)
- B1 -> M1: 12 fail -> pass, 19 pass -> fail (n = 893, p = 0.28)  <- the filtering effect
- B0 -> M1: 15 fail -> pass, 19 pass -> fail (n = 897, p = 0.61)
- B0 -> M2_repair: 11 fail -> pass, 10 pass -> fail (n = 973, p = 1.0). Counting invalid outputs as failures
  (all 985 prompts): 16 vs 13, p = 0.71, as in `M2_repair/README.md`

- B0 -> M3: 11 fail -> pass, 5 pass -> fail (n = 963, p = 0.21)
- B0 -> M4: 27 fail -> pass, 17 pass -> fail (n = 970, p = 0.17)
- B0 -> M5: 30 fail -> pass, 0 pass -> fail (n = 976; repairs only touch failing outputs)

Stated dimensions within 5% (single-part prompts valid for both): B0 16/457 -> B1 308/457; B1 290/428 vs M1 258/428.

Takeaways: no training condition changes printability, consistent with the M2 sampling finding that
printability is fixed by the prompt (only 2.4% of training prompts have mixed outcomes across 8 samples).
SFT on GT code (B1 and M1 alike) fixes most of B0's double-applied sketch scale. M1 loses CoT-format
robustness (66 responses without code), B1 does not.

## Size vs the GT shape (exploratory, added Dec 2)
Size within 5% of GT and printable without supports ("usable part"), 985 prompts: B0 4.7%, B0 + scale fix
(no training) 71.8%, B1 56.9%, M1 49.2%, M2_repair 4.3%. Details and caveats: `results/size_vs_gt/README.md`.

## M3 / M4 / M5 (added Dec 7)
M3 and M4 append the numeric print constraint (`code/constraint_prompts.py`) to every test prompt; M5
post-processes B0's outputs with the M2_repair rules (`code/repair_after_gen.py`), so its CD and size are
B0's up to the CD <= 1.0 change allowed per repair. Details: `M3_prompt_constraint/README.md`,
`M4_sftc/README.md`, `M5_repair_after_gen/README.md`. Supporting analyses (prompt determinism, print size,
plates): `analysis/README.md`.

Printable without supports among valid outputs: B0 90.0, B1 90.5, M1 89.5, M2 90.1, M3 90.7, M4 91.1,
M5 93.0. Only M5 (which edits the code directly) moves clearly; telling the model the rule (M3) or
training it to follow the rule (M4) changes little, because most failures are features the description
asks for.
