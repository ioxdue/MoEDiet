# Local Paired Comparison: Base vs OLMoE Candidates

**Date:** 2026-11-07 | **Cost:** `$0` (local Snapdragon CPU, BF16)  
**Split:** `capabilities-v1.1` `development` (21 problems, greedy, max 128 tokens, strict `ANSWER:` contract; `audit` untouched).

## 1. Models Compared

| Model | Source | Experts/layer | Type |
| --- | --- | ---: | --- |
| `orig` | `OLMoE-1B-7B-0125-Instruct` @ `b89a7c4b` | 64/64 | baseline |
| `mask62` | `runs/pair-olmoe-b62` | 62/64 | **accepted candidate** (hook mask over `orig`) |
| `b32` | `runs/local-smoke` | 32/64 | arbitrary keep-first-32 |
| `b8` | `runs/local-smoke-b8` | 8/64 | arbitrary keep-first-8 |

## 2. Candidate Build (`mask62`)

```powershell
python .\moediet.py build --tags python "c++" devops --budgets 62 --lambda 0 --max-kl 0.10 --eval-tokens 8 --device cpu --out runs/pair-olmoe-b62
```

- **`lambda=0` rationale:** `lambda=0.5` penalizes control-relevant experts by construction (paired HF OLMoE jobs dropped control KL `0.346 -> 0.027` changing only `lambda`). At `lambda=0`, `__control__` stays an honest gate.
- Selection (`62/64`): domain KL `0.002–0.007`, control `0.015` → **passed**.
- Audit (unseen probes): domain KL `0.002–0.005`, control `0.019` → **passed**.
- **Physical checkpoint rejected** (`mask_only_checkpoint_audit_failed`): compacted/reloaded BF16/CPU checkpoint diverged up to `1.44` nats on single positions vs tolerance `0.125` (despite group KL `<= 0.001`) due to router top-k ties. Only the **hook mask** was accepted (no parameter/memory savings).

## 3. Paired Results (21 problems)

| Model | Passed | `format_failure` | Notes |
| --- | ---: | ---: | --- |
| `orig` | 1/21 | 14 | passes `table_join_dev` |
| `mask62` | 1/21 | 13 | passes the same `table_join_dev` |
| `b32` | 0/21 | 21 | format compliance collapses |
| `b8` | 0/21 | 21 | format compliance collapses |

`orig` vs `mask62`: **0 pass/fail flips**, `5/21` byte-identical completions, `16/21` different text with equivalent outcomes (3 internal failure-class shifts between format failure and wrong answer). Matches the `0.002–0.02` nats/token audit KL. Arbitrary `50%` (`b32`) and `87.5%` (`b8`) cuts zero both passes and format compliance (`21/21` format failures).

## 4. Scope & Next Steps

- **Demonstrated:** local pipeline accepts `62/64` at low KL; checkpoint gate honestly blocks tie-induced divergence; `mask62` preserves capability profile while arbitrary cuts collapse it.
- **Not demonstrated:** actual memory compression (`mask62` keeps all weights), scaling to aggressive cuts or `80B`, statistical power (`N=21`, 1 pass), or tie-aware compaction.
- **Blocker:** `80B` test requires the paid `pairlab` HF Job (~`$10`). Local zero-cost follow-ups: expand corpus, run dose-response masks (`56/48`), or investigate top-k tie compaction.
- Raw reports: `runs/capability-baseline-olmoe.json`, `runs/capability-candidate-mask62.json`, `runs/capability-candidate-b32.json`, `runs/capability-candidate-b8.json`, `runs/pair-olmoe-b62/report.json`.
