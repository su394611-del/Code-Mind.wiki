# Results

## SFT (1 December 2026)

| Metric | Value |
|---|---|
| Training | 2,000,000 FIM examples, 31,250 steps × 64, 512 tokens, about 4.6 hours on a v6e-8 |
| Throughput | about 122 examples/s |
| Held-out FIM loss (missing-span tokens) | 2.571 → 2.370 |
| Held-out perplexity | 13.1 at step 2,000 → **10.7** at the end (−18%) |
| Local code-generation sample (18 tasks) | HumanEval 4/10 · HumanEval+ 4/10 · MBPP 2/8 · MBPP+ 1/8 |

## RLHF with DPO (2 December 2026)

| Language | Problems | Preference pairs | Pairs per problem |
|---|---|---|---|
| Python (HumanEval+) | 164 | 34 | 21% |
| JavaScript (MultiPL-E) | 500 | 154 | 31% |
| TypeScript (MultiPL-E) | 500 | 146 | 29% |
| Java (MultiPL-E) | 500 | 68 | 14% |
| **Total** | 1,664 | **402** | |

| Metric (21 held-out pairs) | Value |
|---|---|
| Preference accuracy | **81%** (17 of 21; chance 50%) |
| DPO loss | 0.693 → 0.456 |
| Reward margin | 0.82 |
| Training loss (1 epoch) | 0.528 |
| Time | 51 minutes end to end: pairs on 8 chips, then 27 minutes of DPO on 1 chip |

A problem yields a pair only when some of its 8 samples pass and others fail; problems that are
always solved, or never, teach nothing and are skipped.

## Published artifacts

| Artifact | Where |
|---|---|
| CodeMind + DPO, fp32 (6.6 GB) | [huggingface.co/sudhanshu42844/codemind-1.5b-fp32](https://huggingface.co/sudhanshu42844/codemind-1.5b-fp32) |
| Overview Space | [huggingface.co/spaces/sudhanshu42844/codemind](https://huggingface.co/spaces/sudhanshu42844/codemind) |
| Project page with RLHF flow | [su394611-del.github.io/codemind](https://su394611-del.github.io/codemind/) |

## Not yet measured

- pass@1 of the DPO model against the SFT model on the full benchmarks ([[Evaluation]]).
- The effect of carrying the MoE adapters into DPO.
