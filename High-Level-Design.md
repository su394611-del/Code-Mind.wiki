# High-Level Design

How CodeMind is built, trained and run. For module-level detail see [[Low-Level Design]];
for every flow as a diagram see [[Flow Diagrams]].

## 1. Goals and constraints

| Goal | Design consequence |
|---|---|
| **Private by design**: code, keys and IP never leave the laptop | Inference is local and offline; training happens once, in the cloud, on public permissively licensed code |
| **Built for the cursor** | The core task is fill-in-the-middle: the model sees the code before *and* after the cursor |
| **Four languages** | Python, Java, JavaScript, TypeScript in training data, evaluation and preference problems |
| **Modest hardware** | 1.54B parameters; about 3.5 GB in bfloat16 for inference |
| **Correctness over style** | Alignment rewards code that passes unit tests, not code that looks like a reference |
| **Reproducible** | Every dataset row, preference pair, config and checkpoint shard is a file with a recorded identity |

## 2. System context

```mermaid
flowchart LR
    Dev([Developer]) <--> IDE[Editor<br/>VS Code extension]
    IDE <-->|prefix + suffix<br/>filled middle| RT[CodeMind runtime<br/>on the laptop]
    RT --- W[(Model weights<br/>16-bit, ~3.5 GB)]

    subgraph Cloud["Training — once per release"]
        TPU[Cloud TPU v6e-8]
        GCS[(Cloud Storage<br/>checkpoints, pairs, logs)]
        TPU <--> GCS
    end

    Stack[(The Stack Dedup)] --> TPU
    Tests[(HumanEval+ and<br/>MultiPL-E with tests)] --> TPU
    GCS -->|download once| W
    GCS --> HF[(Hugging Face Hub<br/>codemind-1.5b-fp32)]
```

The only network step is the one-time download of the weights. Every completion runs locally.

## 3. Components

```mermaid
flowchart TB
    subgraph Data["Data"]
        PFC[prepare_fim_corpus.py<br/>FIM shards from The Stack]
        MPE[multipl_e.py<br/>Java/JS/TS problems with tests]
        HEP[HumanEval+<br/>Python problems with tests]
    end
    subgraph Model["Model"]
        QW[Qwen2.5-Coder-1.5B Base]
        HA[Hybrid attention<br/>window 96, full every 4th layer]
        MOE[Sparse adapter MoE<br/>last 2 layers, top-2 of 4]
    end
    subgraph Train["Training"]
        SFT[sft_tpu.py<br/>FSDP on 8 chips]
        GEN[Sampler<br/>generate.py + xla_gen.py]
        REW[Execution reward<br/>reward.py]
        PAIR[Pair builder<br/>pairs.py]
        DPO[DPO trainer<br/>train_dpo.py]
    end
    subgraph Eval["Evaluation"]
        EC["eval_codegen.py<br/>HumanEval(+), MBPP(+), FIM"]
        HO[Held-out DPO pairs]
    end
    subgraph Serve["Serving"]
        RUN[run_moe_fim.py]
        VSC[vscode-fim extension]
        HUB[Hugging Face model + Space]
    end

    PFC --> SFT
    QW --> SFT
    HA --> SFT
    MOE --> SFT
    SFT --> GEN
    MPE --> GEN
    HEP --> GEN
    GEN --> REW --> PAIR --> DPO
    SFT -.reference.-> DPO
    SFT --> EC
    DPO --> HO
    DPO --> HUB
    SFT --> RUN --> VSC
```

| Component | Responsibility | Runs on |
|---|---|---|
| FIM corpus builder | Licence- and secret-filtered FIM windows from The Stack Dedup, repository-level split | Laptop / workstation |
| Problem builders | Turn HumanEval+ and MultiPL-E problems into FIM records that carry unit tests | Any machine with internet |
| SFT trainer | Full fine-tuning of all weights plus MoE routers/adapters, sharded with FSDP | Cloud TPU v6e-8 |
| Sampler | 8 completions per problem; one process per chip; fixed-shape decoding on XLA | Cloud TPU v6e-8 |
| Execution reward | Compiles and runs each completion against its tests | TPU host CPUs |
| Pair builder | Highest vs lowest scoring completion per problem | TPU host CPUs |
| DPO trainer | Preference optimisation against the frozen SFT model | One TPU v6e chip |
| Evaluation harness | CodeMind vs the original Qwen model on the same tests and settings | Laptop GPU or CPU |
| Local runtime | Loads the model (plus MoE weights) and fills the middle | Developer laptop |

## 4. Deployment

```mermaid
flowchart LR
    subgraph Laptop["Developer laptop (Windows)"]
        Code[Source code<br/>offline/, tpu/, codemind-rlhf]
        PS[launch_tpu.ps1]
        Local[Local runtime +<br/>VS Code extension]
    end
    subgraph GCP["Google Cloud — project codemind-516306"]
        VM[TPU VM v6e-8<br/>asia-northeast1-b]
        Bucket[(Cloud Storage bucket)]
    end
    subgraph HFH["Hugging Face"]
        MR[(Model repo<br/>codemind-1.5b-fp32)]
        SP[Static Space<br/>overview page]
    end
    subgraph GH["GitHub"]
        Repo[Code-Mind repository + wiki]
        Pages[GitHub Pages<br/>project and results pages]
    end

    PS -->|create, upload, start| VM
    Code --> Repo
    VM --> Bucket
    Bucket -->|download| Local
    Local -->|hf upload| MR
    MR --- SP
    Repo --> Pages
```

TPUs are created for a run and deleted afterwards; everything worth keeping is copied to
Cloud Storage first, because deleting the TPU deletes its disk.

## 5. Key design decisions

| Decision | Rationale | Trade-off |
|---|---|---|
| Fill-in-the-middle | Inline completion needs both sides of the cursor (Bavarian et al., 2022) | Prompts are longer than left-to-right completion |
| 1.5B base model | Useful code quality at laptop-friendly latency and memory | Lower ceiling than 7B+ models |
| Hybrid attention (window 96, full every 4th layer) | Local layers stay fast on long files; full layers keep global context | Only 7 of 28 layers attend beyond 96 tokens directly |
| Sparse adapter MoE (top-2 of 4, rank 8, last 2 layers) | Extra capacity for little inference cost | Separate `moe.safetensors`; not yet carried into DPO |
| FSDP with fp32 master weights, bf16 compute | Fits full fine-tuning on TPU chips; bf16 is the TPU's native matrix type | Communication between chips every layer |
| Unit tests as the reward | Objective, cheap, no reward model or labelling | Only problems that ship with tests can be used |
| DPO instead of PPO | Learns from fixed pairs; no rollouts; fits one accelerator | Off-policy: pairs are sampled once from the SFT model |
| float32 policy during DPO | DPO updates (lr 5e-6) are too small for bfloat16 weights to register | Twice the memory; converted to 16-bit for release |
| Sampling on 8 chips, DPO on 1 | Sampling is embarrassingly parallel; DPO on 400 pairs is small | DPO needs single-chip workarounds on XLA |

## 6. Quality attributes

- **Privacy**: no network calls at inference; the hosted demo backend is the only exception, and is labelled as such.
- **Cost control**: TPUs are short-lived; jobs run under `nohup`; results go to Cloud Storage before deletion.
- **Resumability**: SFT checkpoints every 2,000 steps per chip; data cursors are saved; generation and evaluation resume where they stopped.
- **Traceability**: every preference pair records the problem id, language, both completions and their rewards.

## 7. Status (2 December 2026)

- SFT complete (1 December): validation perplexity 10.7.
- RLHF with DPO complete (2 December): 81% held-out preference accuracy; model published on Hugging Face.
- Next: before-and-after pass@1 of the SFT and DPO models; carrying the MoE adapters into DPO.
