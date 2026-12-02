# Can a repair loop make up for quantization in code models?

A small laptop experiment on Qwen2.5-Coder-7B-Instruct. Kian Saedi, William & Mary, December 2026.

## Question

Giagnorio, Mastropaolo, et al. ([arXiv 2503.07103](https://arxiv.org/abs/2503.07103)) found that
4-bit quantization keeps code-generation quality while 3- and 2-bit start to hurt, and list program
repair and inference latency as next steps. A recent paper from another group, "Beyond Accuracy: How
Quantization Affects Coding Agents" ([arXiv 2611.02368](https://arxiv.org/abs/2611.02368)), found that
quantized agents keep their accuracy partly by fixing more mistakes in an execute-and-retry loop.

So: **if a compressed model can see its test failures and try again, does it win back what quantization costs?**

## Setup

- **Model:** Qwen2.5-Coder-7B-Instruct at four GGUF levels via Ollama on a 16 GB M4 MacBook Air.
- **Benchmark:** HumanEval+ (164 problems), scored with [EvalPlus](https://github.com/evalplus/evalplus) 0.3.1.
- **Repair loop:** the model's code runs against the original HumanEval tests ("visible"). On failure, the
  error output (up to 2,000 characters) goes back to the model, up to 3 rounds. The final answer is graded
  on the full HumanEval+ suite ("hidden"): the original tests plus EvalPlus's much larger set of extra
  tests, which the model never sees.
- **Decoding:** greedy (temperature 0, seed 42), one run per problem.
- **Statistics:** exact McNemar test on paired pass/fail against 8-bit, and Fisher's exact test on
  one-shot vs. loop solves.

## Results

| | 8-bit (Q8_0) | 4-bit (Q4_K_M) | 3-bit (Q3_K_M) | 2-bit (Q2_K) |
|---|---|---|---|---|
| Actual bits per weight | 8.51 | 4.92 | 4.00 | 3.17 |
| Memory when loaded | 8.3 GB | 5.1 GB | 4.3 GB | 3.6 GB |
| First attempt, hidden tests | 81.7% | 81.1% | 83.5% | 79.3% |
| After repair loop, hidden tests | 82.9% | 82.3% | 84.8% | 81.7% |
| Problems rescued by the loop | 3 | 3 | 3 | 5 |
| Seconds of generation per solved problem | 54.8 | 48.8 | 47.2 | 38.0 |
| McNemar p vs. 8-bit (first / final) | | 1.00 / 1.00 | 0.45 / 0.51 | 0.45 / 0.79 |

Full table, failure categories and all comparisons: [`results/summary.md`](results/summary.md).

## What I take from it

- **Mostly a null result.** No quantization level differed significantly from 8-bit. The lowest level
  lost about 2 points on the first try (10 problems only 8-bit solved vs. 6 only the 2-bit model solved),
  which is well within chance at this sample size.
- **The repair loop rarely helped at any precision.** 95 first attempts failed across the four models. The loop
  got 16 of them past the visible tests, but only 11 also passed the hidden tests. The other 5 "fixes"
  only satisfied the weaker visible tests.
- **Speed was the clearest effect.** The smallest model spent about 30% less generation time per solved problem.
- **The benchmark is too easy for the question.** With ~80% solved on the first try, only about 30
  failures per model are left to repair, too few to detect small effects.

## Limitations

- GGUF k-quants via Ollama, not the AQLM/GPTQ/AWQ methods in the papers above; results may not transfer.
- Labels are not true bit-widths (see the table); Q2_K is ~3.2 bits per weight.
- No full-precision (fp16) baseline: it does not fit in 16 GB of RAM. 8-bit is the reference.
- The repair loop always runs the tests; it is not an agent deciding when to test.
- HumanEval+ is easy and may overlap with the model's training data.
- One greedy run per problem, so no estimate of run-to-run variance. Energy was not measured.

## Next steps

The same question on a harder benchmark (e.g. LiveCodeBench or competition problems), with a
full-precision baseline, AQLM or GPTQ quantization, and several sampled runs per problem.

## Reproduce

```
python3 -m venv .venv && source .venv/bin/activate
pip install evalplus certifi
ollama pull qwen2.5-coder:7b-instruct-q4_K_M
python run_experiment.py --model qwen2.5-coder:7b-instruct-q4_K_M --out results/q4
python summarize.py results/q8 results/q4 results/q3 results/q2
```

`run_all.sh` installs Ollama if needed and runs all four models end to end (macOS). Each run takes 1.5–2
hours on an M4 MacBook Air. **This executes model-written Python on your machine**, as every code benchmark does.

## Data

`results/<level>/attempts.jsonl` has every attempt for every problem: the code, visible-test result,
error output, and timing. `samples_*_eval_results.json` are the EvalPlus scores for the first attempt and
the final answer.

## Credits

Built with Claude as a coding assistant; experiment design, runs, and analysis by me.
