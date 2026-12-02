985 prompts whose GT executes; invalid outputs count as failures.

| Model | Size within 5% of GT | same, sides not sorted | Proportions match GT | Printable w/o supports | **Usable part** |
|---|---|---|---|---|---|
| B0 | 5.6% | 3.6% | 79.2% | 89.1% | 4.7% |
| B0_scalefix | 77.5% | 50.2% | 79.2% | 89.1% | 71.8% |
| B1 | 61.0% | 37.9% | 78.2% | 88.9% | 56.9% |
| M1 | 52.7% | 34.7% | 73.9% | 82.1% | 49.2% |
| M2_repair | 4.6% | 2.7% | 79.1% | 89.4% | 4.3% |

GT itself is printable without supports on 87.1%.

Paired exact McNemar tests (fail -> pass / pass -> fail):

| Comparison | Size | Usable part |
|---|---|---|
| B0 -> B0_scalefix | 708 / 0, p = 1.5e-213 | 661 / 0, p = 2.1e-199 |
| B0 -> B1 | 551 / 5, p = 3.7e-156 | 516 / 2, p = 3.1e-151 |
| B0 -> M1 | 473 / 9, p = 5.9e-127 | 446 / 7, p = 6.5e-122 |
| B0 -> M2_repair | 11 / 21, p = 0.11 | 10 / 14, p = 0.54 |
| B0_scalefix -> B1 | 20 / 182, p = 6.9e-34 | 20 / 167, p = 4.5e-30 |
| B0_scalefix -> M1 | 16 / 260, p = 6.1e-58 | 16 / 238, p = 6.6e-52 |
| B0_scalefix -> M2_repair | 1 / 719, p = 2.6e-214 | 1 / 666, p = 2.2e-198 |
| B1 -> M1 | 71 / 153, p = 4.5e-08 | 66 / 141, p = 2e-07 |
| B1 -> M2_repair | 1 / 557, p = 1.2e-165 | 1 / 519, p = 3e-154 |
| M1 -> M2_repair | 6 / 480, p = 1.8e-133 | 5 / 448, p = 1.4e-125 |
