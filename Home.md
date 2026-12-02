# CodeMind wiki

CodeMind is an **offline fill-in-the-middle (FIM) code-completion model** for Python, Java,
JavaScript and TypeScript. It fills in the code between what comes before and after the cursor,
and at 1.54B parameters it runs on a laptop, so code never leaves the developer's machine.

It extends [Qwen2.5-Coder-1.5B Base](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B) with hybrid
sliding-window attention and a sparse mixture of low-rank adapter experts, and is trained in two stages:

| Stage | What happens | Hardware | Result |
|---|---|---|---|
| **1. SFT** | Full fine-tuning on 2,000,000 FIM examples from The Stack Dedup | Cloud TPU v6e-8, FSDP across 8 chips | FIM validation perplexity **10.7** |
| **2. RLHF with DPO** | Sample completions, run real unit tests, train DPO on pass-vs-fail pairs | Same TPU: sampling on 8 chips, DPO on 1 | **81%** held-out preference accuracy on 402 test-verified pairs |

```mermaid
flowchart LR
    D[(2M FIM examples)] --> S[SFT<br/>8 TPU chips]
    S --> M1[SFT model]
    M1 --> G[Sample 8 completions<br/>per problem]
    G --> T{Run unit tests}
    T -->|pass vs fail| P[(402 preference pairs)]
    P --> O[DPO<br/>1 TPU chip]
    M1 -. frozen reference .-> O
    O --> M2[CodeMind + DPO]
    M2 --> L[Laptop: offline<br/>inline completion]
```

## Pages

| Page | What it covers |
|---|---|
| [[High-Level Design]] | Goals, system context, components, deployment, design decisions |
| [[Low-Level Design]] | Model internals, classes and modules, algorithms, schemas, configuration |
| [[Flow Diagrams]] | Every flow as a Mermaid diagram: data, SFT step, pair generation, DPO, inference, release |
| [[Data Pipeline]] | FIM corpus from The Stack Dedup; unit-test problems from HumanEval+ and MultiPL-E |
| [[SFT Training]] | `offline/sft_tpu.py`: FSDP, sparse MoE, hybrid attention, hyperparameters, checkpoints |
| [[RLHF with DPO]] | `codemind_rlhf`: sampling, execution reward, pairs, DPO trainer |
| [[Evaluation]] | `offline/eval_codegen.py` benchmarks and the DPO held-out metrics |
| [[TPU Operations]] | Running both stages on Cloud TPU, and the problems hit along the way |
| [[Results]] | Numbers from the 1–2 December 2026 runs |

## Where the code lives

| Code | Location |
|---|---|
| SFT, MoE, data preparation, local runners, evaluation, VS Code extension | this repository: `offline/` |
| TPU launch, setup and download scripts | this repository: `tpu/` |
| RLHF with DPO (`codemind_rlhf` package) | separate `codemind-rlhf` project, not yet in this repository |
| Qwen2.5-Coder reference code | this repository: `finetuning/`, `examples/`, `demo/`, `qwencoder-eval/`, `source/` |

## Links

- Model: [sudhanshu42844/codemind-1.5b-fp32](https://huggingface.co/sudhanshu42844/codemind-1.5b-fp32) on Hugging Face
- Project page: [su394611-del.github.io/codemind](https://su394611-del.github.io/codemind/)
- Benchmark results page: [su394611-del.github.io/Code-Mind](https://su394611-del.github.io/Code-Mind/)
