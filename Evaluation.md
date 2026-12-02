# Evaluation

Two kinds of evaluation: benchmarks of **generated code** (`offline/eval_codegen.py`), and the
**held-out preference metrics** of the DPO stage.

## 1. Code-generation benchmarks (`offline/eval_codegen.py`)

Compares CodeMind with the original Qwen2.5-Coder-1.5B Base on the same machine and settings:
greedy decoding, one sample per task, the stop words and prompts of Qwen's EvalPlus setup.

| Benchmark | Data (in `qwencoder-eval/base`) | Tasks | Scoring |
|---|---|---|---|
| HumanEval / HumanEval+ | `HumanEvalPlus-v0.1.9.jsonl` | 164 | run outputs vs the reference solution's, on the original and the EvalPlus inputs |
| MBPP / MBPP+ | `MbppPlus-v0.1.0.jsonl` | 399 | same, for MBPP+ |
| Single-line FIM | `fim-bench/hm_fim/data/fim_singleline.jsonl` | 4,792 holes (Python, Java, JavaScript) | exact match of the line and edit similarity; 64 new tokens, 2,048-token window |

```powershell
python offline/eval_codegen.py --limit 10            # quick check, both models, every benchmark
python offline/eval_codegen.py                       # full run (hours); resumes where it stopped
python offline/eval_codegen.py --models codemind --benchmarks humaneval mbpp
python offline/eval_codegen.py --summary             # results table only
.\run_codemind_benchmark.ps1                          # quick check, then the full run, logs in eval_logs\
```

Options: `--codemind-dir`, `--qwen-base-dir`, `--fim-langs py java js`, `--device auto|cuda|cpu`,
`--no-4bit` (on CUDA the default is 4-bit weights to fit small GPUs), `--max-new-tokens`, `--workers`.
Generated code runs in separate Python processes with a time limit.

The scorer is checked against Qwen's published numbers for the original model (HumanEval 43.9,
HumanEval+ 36.6). Local sample so far (SFT model, 18 tasks): HumanEval 4/10, HumanEval+ 4/10,
MBPP 2/8, MBPP+ 1/8.

## 2. DPO held-out metrics

TRL reports these on the 21 pairs held out from DPO training:

| Metric | Meaning | Value |
|---|---|---|
| `eval_loss` | sigmoid DPO loss; 0.693 means no preference | 0.456 |
| `eval_rewards/accuracies` | share of pairs where the model prefers the passing completion | 0.81 (17 of 21) |
| `eval_rewards/margins` | how far the chosen reward exceeds the rejected one | 0.82 |

Preference accuracy measures **ranking**, not generation. The next step is a before-and-after
pass@1 run of the SFT and DPO models with `eval_codegen.py`. `--codemind-dir` accepts either a
folder with `base/` + `moe.safetensors` (the SFT export, loaded with its adapters) or a plain
checkpoint folder (the DPO model, dense only). For a like-for-like comparison, evaluate the SFT
model without its adapters too, or copy its `moe.safetensors` next to the DPO weights.
