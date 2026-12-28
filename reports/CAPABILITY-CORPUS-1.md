# Capability Corpus v1 + Local OLMoE Baseline

**Date:** 2026-11-07 | **Status:** Corpus built and self-verified; local baseline measured; `audit` split untouched; real 80B HF Job blocked pending spend approval.

## 1. Deliverables

- `corpora/capabilities-v1/`: deterministic `generate.py` (seed `20261107`), `verifiers.py`, splits `calibration.jsonl` / `development.jsonl` / `audit.jsonl`, `docs.jsonl` (condition C store), `manifest.json` (SHA-256), `README.md`.
- `capability_eval.py`: greedy evaluator with identical conditions (A in-prompt data, B embedded docs, C deterministic scaffold retriever), per-problem pass/fail, and separate `format_failure` accounting (no LLM self-grading).
- `runs/capability-baseline-olmoe.json` and `runs/capability-baseline-olmoe-calibration.json`.

## 2. Verified Corpus Properties

- Structural split separation across rule chains, constraint types, program bugs, graph topologies, doc sets, operators, and search targets.
- Cross-split normalized duplicate rejection (blocked two real collisions during build).
- Every gold answer passes its own verifier at build time.
- Traps cover distractors, insufficient premises, unjustified conclusions, counterexamples, evidence-flipping errata, irrelevant authoritative sources, no-search queries, and retrieval-required queries.
- Model outputs are parsed strictly as data (`ast.literal_eval` / `json.loads`); model code is never executed.

## 3. Initial v1 Baseline (`12/13/13`, OLMoE-1B-7B, local CPU BF16, greedy, 128 tok)

`development` split (13 problems): **0/13 passed**, **11/13 `format_failure`** (missing `ANSWER:`), **2/13 valid format, wrong answer**.

Key diagnostics:
- `prog_out_dev` (late-binding closure): answered `[0, 1, 2]` vs gold `[2, 2, 2]`.
- `tools_search`: chose to search correctly and retrieved gold doc `R2`, improving answer from hallucinated `"50 l/s"` to correct `940 l/s`, but failed JSON contract (`format_failure`).
- Evidence map: 3/3 claims mapped correctly inside a fenced JSON block with an extra key (`format_failure`).
- Graphs: contradictory output (`"length": 2` alongside `"no path"`).

## 4. Extended v1.1 Baseline (`21/21/22`, same runtime settings)

Extended on `2026-11-07` with the `tables` family (`TOTAL` trap row, join, conditional aggregation), set-closure rule queries (`set_exact`), near-miss constraint checks, verified bug-line fixes, graph reachability, evidence-flipping errata (`dev: 305 vs 312`, `audit: 1.0 vs 0.4`), two-step composition, contradictory premises, and explicit computation tasks. Deterministic SHA-256 hashes verified on re-run; `audit` split untouched.

| Split | Passed | `format_failure` | Artifact |
| --- | ---: | ---: | --- |
| `development` (21) | **1/21** | 14 | `runs/capability-baseline-olmoe.json` |
| `calibration` (21) | **0/21** | 12 | `runs/capability-baseline-olmoe-calibration.json` |

Only full pass: `table_join_dev` (`40 == gold`). Confirmed traps: `csp_check` (accepted near-miss violation on both splits), `prog_out_dev` (`[0,1,2]` vs `[2,2,2]`), `evidence_point_dev` (`307` vs `305`), `tools_search` (retrieved gold values `940` / `1850`, failed JSON format), `table_sum_cal` (`92` vs `152`, `TOTAL` row trap), and partial `rules` set answers.

## 5. Limitations & Blockers

- Measures the small local OLMoE model only—says nothing about Qwen3-Next-80B compressibility or capability.
- Condition C uses a deterministic token-overlap scaffold retriever (not live web search).
- `N=13/21` per split suffices for qualitative diagnostics, not tight statistical power.
- Related `PAIR-EXPERIMENT-1` status: `500/512` job showed `0.012–0.021` domain KL vs `1.38` control KL; `B=512` had no KL floor; `lambda` shift confirmed on OLMoE (`0.346 -> 0.027`); `test_pairlab` `11/11`, `test_moediet`+`test_architectures` `17/17`.
- **Blocker:** real 80B BF16 measurement requires a paid HF Job (`config.hf.qwen3next.pairlab.json`, `rtx-pro-6000x2`, 3h timeout, ~`$10` est.). Free local follow-ups: expand corpus, run paired OLMoE pruned/GGUF comparisons, or feed corpus prompts into KL probes (`calibration -> profile`, `development -> select`, `audit -> audit`).
