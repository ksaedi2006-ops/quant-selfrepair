## Results

| Metric | qwen2.5-coder:7b-instruct-q8_0 (q8) | qwen2.5-coder:7b-instruct-q4_K_M (q4) | qwen2.5-coder:7b-instruct-q3_K_M (q3) | qwen2.5-coder:7b-instruct-q2_K (q2) |
|---|---|---|---|---|
| Model file size | 8.1 GB | 4.7 GB | 3.8 GB | 3.0 GB |
| Effective bits per weight | 8.51 | 4.92 | 4.0 | 3.17 |
| Memory when loaded | 8.3 GB | 5.1 GB | 4.3 GB | 3.6 GB |
| Problems run | 164 | 164 | 164 | 164 |
| First attempt, hidden tests (pass@1) | 134/164 (81.7%) | 133/164 (81.1%) | 137/164 (83.5%) | 130/164 (79.3%) |
| Final answer, hidden tests | 136/164 (82.9%) | 135/164 (82.3%) | 139/164 (84.8%) | 134/164 (81.7%) |
| One-shot solves (no repair needed) | 133 | 132 | 136 | 129 |
| Loop solves (needed 1+ repair rounds) | 3 | 3 | 3 | 5 |
| Share of solves that needed the loop | 2.2% | 2.2% | 2.2% | 3.7% |
| Problems that entered the repair loop | 22 | 25 | 20 | 28 |
| Repairs passing visible tests | 3/22 (13.6%) | 4/25 (16.0%) | 2/20 (10.0%) | 7/28 (25.0%) |
| ...of which also pass hidden tests | 2/3 (66.7%) | 2/4 (50.0%) | 2/2 (100.0%) | 5/7 (71.4%) |
| First attempts passing visible but failing hidden | 9 | 7 | 8 | 7 |
| Median seconds per first attempt | 29.2 | 25.2 | 26.5 | 19.4 |
| Mean tokens per second | 6.5 | 7.8 | 7.2 | 9.9 |
| Total generation time (min) | 124.2 | 109.8 | 109.4 | 84.9 |
| Seconds of generation per solved problem | 54.8 | 48.8 | 47.2 | 38.0 |

## Why first attempts failed (visible tests)

| Category | qwen2.5-coder:7b-instruct-q8_0 (q8) | qwen2.5-coder:7b-instruct-q4_K_M (q4) | qwen2.5-coder:7b-instruct-q3_K_M (q3) | qwen2.5-coder:7b-instruct-q2_K (q2) |
|---|---|---|---|---|
| Runtime error | 1 | 2 | 1 | 3 |
| Wrong answer | 21 | 23 | 19 | 25 |

## Why problems were still failing after the repair loop

| Category | qwen2.5-coder:7b-instruct-q8_0 (q8) | qwen2.5-coder:7b-instruct-q4_K_M (q4) | qwen2.5-coder:7b-instruct-q3_K_M (q3) | qwen2.5-coder:7b-instruct-q2_K (q2) |
|---|---|---|---|---|
| Runtime error | 0 | 2 | 1 | 2 |
| Wrong answer | 19 | 19 | 17 | 19 |

## Paired comparisons against the reference run

**q4 vs. reference q8** (164 paired problems)
- First attempt: reference-only passes 2, this-run-only passes 1, odds ratio 2.00, exact McNemar p = 1.000
- Final answer: reference-only passes 2, this-run-only passes 1, odds ratio 2.00, exact McNemar p = 1.000
- Solve path (one-shot vs. loop): reference 133/3, this run 132/3, Fisher exact p = 1.000

**q3 vs. reference q8** (164 paired problems)
- First attempt: reference-only passes 2, this-run-only passes 5, odds ratio 0.40, exact McNemar p = 0.453
- Final answer: reference-only passes 3, this-run-only passes 6, odds ratio 0.50, exact McNemar p = 0.508
- Solve path (one-shot vs. loop): reference 133/3, this run 136/3, Fisher exact p = 1.000

**q2 vs. reference q8** (164 paired problems)
- First attempt: reference-only passes 10, this-run-only passes 6, odds ratio 1.67, exact McNemar p = 0.454
- Final answer: reference-only passes 8, this-run-only passes 6, odds ratio 1.33, exact McNemar p = 0.791
- Solve path (one-shot vs. loop): reference 133/3, this run 129/5, Fisher exact p = 0.499

p-values are not corrected for multiple comparisons; with several runs, apply Holm.
