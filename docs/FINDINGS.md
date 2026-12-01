# B0 replication: findings for the midway report (Section 5)

Setup: released `gudo7208/CAD-Coder` checkpoint (Qwen2.5-7B), official sampling (T=0.7, top-p=0.7,
4096 max tokens, fp16), 1000 random prompts (seed 0) from the official 8,046-prompt test file.
Generation ran on Kaggle (2× Tesla T4, tensor parallel 2): 27.6 min of generation plus 3.2 min model
loading. All 1000 generations stopped naturally (none truncated); mean length was 577 tokens.
Execution used CadQuery 2.8 (the paper used 2.3.1) with a 30 s timeout per script. 15 of the 1000 GT
scripts fail to execute, so those prompts are excluded (n = 985).

## 1. Invalidity ratio replicates
IR = 0.91% [95% CI 0.41, 1.52] vs. 1.45% reported. Failures: 3 calls to a non-existent
`Workplane.centerWire`, 3 OCC construction failures, 1 timeout, 1 empty solid, 1 ValueError.

## 2. Chamfer distance does not replicate against the released GT code (and why)
Median CD is 6.95 (×10³) against the released GT CadQuery code, vs. 0.17 reported. Mean CD is 106.4
vs. 6.54. Two findings explain most of the gap.

**(a) The model applies the sketch scale twice, but CD can't see it.** The descriptions give sketch
coordinates that are already at final size: the stated final dimensions equal the raw coordinates.
Yet the CoT prompt tells the model to "apply the scaling factor directly to all coordinates and
dimensions". So the model multiplies every coordinate, extrusion depth and translation by the
scale factor. On single-part prompts, its bounding box is a median 0.750× the stated size (the
dominant scale factor is 0.75), while GT code is 1.000×. The *shape* is right: the aspect ratio
matches the description in 94.8% of cases (GT code: 92.2%). The Text2CAD protocol divides each point
cloud by its own range, so a uniform rescale about the origin leaves CD unchanged. This also explains
why GRPO with a CD reward never corrected the error. On single-part prompts, median CD is 0.25
[0.22, 0.38], close to the reported 0.17. On the lowest-complexity tertile it is 0.30.

**(b) For multi-part prompts the double scaling is a real error.** Each part has its own scale factor.
The model scales each part, and its translation, by a different factor (sometimes the wrong part's).
Relative sizes and positions therefore break. On the other ~half of prompts, median CD is 25.7.

**(c) The reference geometry differs from the paper's.** The paper computes CD against Text2CAD
meshes (M_gt). The released GT CadQuery scripts were synthesized by DeepSeek-V3 and kept by lowest CD
to M_gt, and some are themselves inexact (e.g. a circle placed at the origin instead of at
(0.375, 0.375)). Exact replication needs the Text2CAD test meshes. Their CAD vectors (`cad_seq.zip`)
are in a gated Hugging Face dataset; we plan to use them for the final report.

A centered (translation-invariant) CD lowers the overall median only to 4.06. Translation alone
therefore doesn't explain the gap; (b) and (c) are the main causes.

## 3. Printability: the gap the project targets
Meshes are rescaled to a 50 mm longest side and checked against a 0.4 mm nozzle.
- Printable with supports: 83.2% of all prompts (GT code: 83.7%)
- Printable without supports: 75.8% (GT: 73.5%)
- Reasons among valid B0 outputs: thin wall 11.8%, multiple bodies 8.9%, not watertight 6.2%,
  overhang 4.1%
- Printability falls with complexity: 86.9% / 81.0% / 57.0% (no supports) across the low / mid / high
  tertiles of GT operation count.

About one in six executable B0 outputs can't be printed even with supports. The GT training data has
the same issues at similar rates, which motivates fabrication-aware data selection (M1) and preference
pairs (M2). It also shows why matching complexity matters: failures concentrate in complex shapes,
so a filter that removes them will also shift the complexity distribution.

## 4. A fabrication-relevant error the CD metric hides
Because of (a), the median B0 output is 25% smaller than specified. For a part that will actually
be printed, that is a dimensional-accuracy failure. We propose reporting dimension accuracy (extent
vs. stated size) alongside CD, and using it as an extra signal when building DPO pairs.

## Compute (Section 7)
- Generation: 2× T4 for 0.51 h wall-clock (3.2 min model load + 27.6 min generation), i.e. about 1.0 T4 GPU-hour.
  The smoke test added about 5 min of model time. Session time spent on installs and downloads is not included;
  take it from Kaggle's quota page.
- Execution and evaluation: CPU only, about 1 h on 2 cores for 2,000 scripts and scoring.
- Use the course price sheet to convert T4-hours to dollars.
