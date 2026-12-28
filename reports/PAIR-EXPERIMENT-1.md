# Experiment 1 — Single Expert-Pair Sharing (`qwen3_next`)

**Date:** 2026-11-07 | **Status:** Mechanics verified on tiny fixture; real `80B` measurement ready but blocked pending spend approval.  
**Question:** *Does sharing a single pair of experts preserve behavior well enough to justify further compression work?*

## 1. Environment & Prior Context

- Repo: `ioxdue/MoEDiet` (`5f95fd3` at time of experiment); local host: Snapdragon X2 Elite Extreme (CPU-only, `47.6 GiB` RAM, no CUDA).
- Local weights: `OLMoE-1B-7B` only (`13 GB`); `Qwen3-Next-80B` BF16 (`~160 GB`) does not fit locally.
- Isolated env: `.venv-qwen3next` (`torch 2.15.0+cpu`, `transformers 4.57.6`).
- Recovered 7 historical HF job reports (`4` on `Qwen3-Next-80B`) under `reports/hf-jobs/`.
- Methodological note: *Weight-Space Programming* (Takehi et al., 2026) motivates small targeted hypotheses and counterexample checks, but does **not** prove MoE compressibility.

## 2. Five Diagnostic Code Findings (All Confirmed)

1. **Full budget skipped in KL selection** (`moediet.py:182-186`): loop stops at `budget == total`, so `budgets=[512]` (`6aee9302`) never measured a KL noise floor.
2. **Short identity check** (`moediet.py:160`): `encode(...)[:, :8]`, single probe, uncached forward only.
3. **Hooks bypassed on full mask** (`adapters.py:105-106`): `if len(ids) == gate.out_features: continue` → `identity_mask_passed: True` compared the unhooked model to itself.
4. **Contrastive score** (`routing.py:56-57`): `domain - lambda * control`.
5. **Prompt-vs-continuation mismatch:** profiling runs on prompts (`routing.py:45`), while KL evaluates greedy continuations (`fidelity.py:31-49`).

## 3. Historical `Qwen3-Next-80B` HF Job Data

Revision `9c7f2fbe`, corpus `agents-v1`, `max_kl=0.10`, `lambda=0.5`, `eval_tokens=8`:

| Job | Budget | Domain KL (nat/tok) | Control KL | Outcome |
| --- | --- | --- | --- | --- |
| `6aee9302` | `[512]` | none (skipped) | none | identity, no floor |
| `6aee9588` | `64, 128` | `0.75–3.43` | `3.52–4.23` | rejected |
| `6aee97c7` | `192–384` | `0.13–0.37` | `3.03–3.27` (nearly flat) | rejected |
| `6aee9aad` | `500/512` | **`0.012–0.021`** | **`1.38`** | rejected by control only |

Hypotheses:
- **H1 (score design):** with `lambda=0.5`, the selector deliberately drops control-heavy experts first (consistent with flat `3.03–3.27` control KL across `192–384`). Paired OLMoE jobs `6aec530c` (`lambda=0.5`) vs `6aec8115` (`lambda=0.0`) on identical model/revision/corpus/budget cut `62/64` control KL from **`0.346 -> 0.027`** changing only `lambda`.
- **H2 (replay floor):** `0.012–0.021` domain KL at `500/512` may partially reflect BF16 multi-GPU replay floor; unverified until measured (never subtracted blindly).

## 4. Implementation: `pairlab.py`

Isolated module dispatched via `experiment: "pairlab"` in `hf_jobs.py` / `run.py`.

Blocking pre-checks:
- **C1:** base vs replay-base (2 reps) → measured KL floor; frozen tolerance `max(3 * floor, 1e-4)`.
- **C2:** identity check with **hooks actually attached** (`masked_forced`); aborts on mismatch.
- **C3:** null mask through the pruned code path (masks only never-routed experts with `-inf`).
- **C4:** full-forward vs incremental KV-cache coherence (separate from KL).

Minimal experiment: 1 layer (highest mean top-1 routing mass), 1 candidate pair (cosine similarity of co-selected outputs) + 1 random control pair on the same layer. Variants: **A** base, **B** `E_b <- E_a`, **C** `E_a <- E_b`, **D** both `<- E_m` (mean), **E** `D` + closed-form output scale (if `|s - 1| > 1e-3`, with control scale on base). Router/IDs/`top_k` stay unchanged; greedy neuron alignment verified as invariant (disabled by default). No gradient descent, no distillation; `audit` split untouched.

## 5. Verification Results

- `test_pairlab` (`.venv-qwen3next`): **11/11 OK** (forced identity, live hooks, null mask `<= 1e-4`, cache `<= 1e-6`, permutation invariance, exact restore, multiplicity, manifest).
- End-to-end tiny random fixture (`runs/pairlab-tiny-fixture/manifest.json`): `C1 floor = 0.0` (FP32 CPU), `C2` exact, `C4 max Δ = 9.5e-7`, `C3` marked unexercised (all 16 experts routed; covered by the 64-expert unit test). Numeric outputs on random weights say nothing about `80B` compressibility.
- Regression suite (`test_moediet`, `test_architectures`, `.venv-test4554`): **17/17 OK**.

## 6. Evidence Summary & Next Step

- **Measured:** 5 code defects, historical HF job metrics, OLMoE `lambda` effect, `pairlab` mechanics on fixtures.
- **Inferred:** H1 explains control KL; domain KL at `500/512` may be near replay floor.
- **Unverified:** actual `80B` KL floor, real expert-pair quality, or any memory/GGUF savings.

**Decision:** proceed with the real `80B` measurement (**do not** jump to compaction). **Blocker:** requires paid HF Job (`rtx-pro-6000x2`, 3h timeout, ~`$10` est.). Re-evaluate `lambda=0` before any future pruning job if `__control__` is meant to remain an honest gate.

```powershell
.\.venv-qwen3next\Scripts\python.exe .\run.py --config .\config.hf.qwen3next.pairlab.json --repo ioxdue/moediet-runs --dry-run
.\.venv-qwen3next\Scripts\python.exe .\run.py --config .\config.hf.qwen3next.pairlab.json --repo ioxdue/moediet-runs  # billed
```
