# Data Pipeline

CodeMind uses two kinds of data: **FIM examples** for supervised fine-tuning, and **coding
problems with unit tests** for RLHF with DPO. Flow diagrams: [[Flow Diagrams]] (section 2).

## 1. FIM corpus for SFT (`offline/prepare_fim_corpus.py`)

| Step | Rule |
|---|---|
| Source | [`bigcode/the-stack-dedup`](https://huggingface.co/datasets/bigcode/the-stack-dedup), streamed per language |
| Languages | Python `.py`; Java `.java`; JavaScript `.js` `.mjs` `.cjs`; TypeScript `.ts` `.tsx` (not `.min.js`, `.d.ts`) |
| Licences | Only repositories whose licences are all in MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC |
| Secrets | Files containing private-key headers or GitHub/AWS-style tokens are skipped |
| Gap | 1–4 consecutive lines, each 8–300 characters, containing letters and not starting as a comment |
| Context | Non-empty prefix and suffix around the gap, trimmed to the token budget |
| Split | Hash of the repository name: about 2% of repositories go to validation, so no repository is in both |
| Deduplication | SQLite store keyed by source blob and excerpt digest (`INSERT OR IGNORE`) |
| Balance | Per-language quotas per split |
| Output | `data/fim-stack/{train,validation}/part-*.jsonl` + manifest; 40 training shards |

Each row keeps its provenance (repository, path, commit, blob, licences, dataset revision),
see the schema in [[Low-Level Design]] (section 4). The run is resumable: progress is committed
to SQLite every 1,000 scanned files.

## 2. Unit-test problems for RLHF

| Language | Source | Built by | Problems | Used |
|---|---|---|---|---|
| Python | HumanEval+ (EvalPlus) | `hf_datasets.py` → `data/fim-python.jsonl`, HumanEval part kept in `data/fim-python-he.jsonl` | 164 | 164 |
| JavaScript | MultiPL-E `humaneval-js`, `mbpp-js` | `multipl_e.py` → `data/fim-javascript.jsonl` | 558 | 500 |
| TypeScript | MultiPL-E `humaneval-ts`, `mbpp-ts` | `multipl_e.py` → `data/fim-typescript.jsonl` | 549 | 500 |
| Java | MultiPL-E `humaneval-java`, `mbpp-java` | `multipl_e.py` → `data/fim-java.jsonl` | 544 | 500 |

`multipl_e.py` loads each MultiPL-E config with `datasets.load_dataset`, falling back to the
Hub's parquet export, and writes one FIM record per problem:

| Field | Value |
|---|---|
| `prefix` | the MultiPL-E prompt: imports, doc comment, signature ending in `{` |
| `suffix` | `"\n}\n"` for JS/TS; `"\n    }\n}\n"` for Java (closes the method and class) |
| `tests` | the MultiPL-E test harness |
| `completion` | empty: MultiPL-E ships no reference solutions |

MultiPL-E does not publish a Python configuration on the Hub, so Python uses EvalPlus.
The MBPP part of the EvalPlus file has only an English description (no function signature),
so it cannot be scored by its tests and is excluded.

## 3. Licences

- The Stack Dedup: permissive-licence files only, provenance kept per row.
- MultiPL-E: MIT. HumanEval+ / MBPP+: EvalPlus.
- Base model Qwen2.5-Coder-1.5B: Apache-2.0.
