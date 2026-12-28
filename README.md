# MoEDiet

From a tag list to a pruned MoE checkpoint, with decoupled selection and audit.
Adapters support `olmoe`, `qwen2_moe`, and `qwen3_moe` on Transformers `4.55.4`; `qwen3_next` uses an isolated Transformers `4.57.6` runtime.
The Hugging Face path for `qwen4_exp` (Qwen3.8-Flash-Next) is blocked at preflight; quantized `qwen4exp` GGUF files are handled separately by `gguf_prune.py`.
Default base model: `allenai/OLMoE-1B-7B-0125-Instruct` (verified revision `b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e`).

See [ARCHITECTURES.md](ARCHITECTURES.md) for custom JSON profiles, schema v2, percentage budgets, and runtime constraints.
[config.hf.v2.json](config.hf.v2.json) demonstrates schema v2 on OLMoE with `lambda=0`; v1 configs remain supported.

## Setup

Three isolated Python environments:

```powershell
# PyTorch pipeline (local or HF worker): compatible PyTorch + Transformers 4.55.4
python -m pip install -r requirements-q4.txt

# Local HF Jobs launcher (no PyTorch)
python -m pip install -r requirements-launcher.txt

# Direct GGUF pruning (no PyTorch/Transformers; gguf-py pinned to llama.cpp 19cce691)
python -m venv .venv-gguf
.\.venv-gguf\Scripts\python.exe -m pip install -r requirements-gguf.txt
```

`qwen3_next` jobs install `requirements-qwen3next.txt` (Transformers `4.57.6`); preflight fails if the pin diverges from the profile.

## Local Pruning

Run from PowerShell in the repo root (Python 3.10+, compatible PyTorch). Auto-building `llama.cpp` requires CMake on `PATH` and a C++ compiler (Visual Studio 2022 ARM64 MSVC tools on Windows ARM64).

```powershell
python .\run.py --config .\config.local.json --tags python "c++" devops
```

Default output GGUF: `.\runs\dev-q4\gguf\Q4_K_M\model-Q4_K_M.gguf` (use a distinct `out` per run).
Relative paths resolve against the config directory and expand environment variables (`%USERPROFILE%`, `$HOME`).
Hub IDs auto-download into the HF cache (`%USERPROFILE%\.cache\huggingface\hub`); alternatively point `"model"` to a local checkpoint directory.

Equivalent CLI without the launcher:

```powershell
python .\moediet.py build --tags python "c++" devops --out runs/dev
python .\moediet.py generate --mask runs/dev/mask.json --prompt "Explain Python closures."
python .\moediet.py generate --model runs/dev/checkpoint --prompt "Explain Python closures."
```

`build` flags: `--budgets`, `--max-kl`, `--eval-tokens`, `--lambda`, `--gguf Q4_K_M`, `--mask-only`, `--corpus`.
`generate --mask` loads the base model recorded in the mask; `generate --model` loads the pruned HF checkpoint.

Re-export an existing run without re-profiling:

```powershell
python .\gguf_export.py --run .\runs\dev-q4 --qtype Q4_0
llama-cli.exe -m .\runs\dev-q4\gguf\Q4_0\model-Q4_0.gguf -p "Explain Python closures." -n 64
```

**Toolchain.** When `llama_dir` and `bin_dir` are `null`:
- On non-Snapdragon hosts, the first export downloads `llama.cpp` `b11185` (`d81aef19941e145d04f88fb180ea89a67d052ab5`), verifies SHA-256, and builds `llama-quantize`, `llama-cli`, and `llama-server` for CPU. Cache defaults to `~/.cache/moediet` (`MOEDIET_TOOLS_CACHE`). Safe tar extraction requires `tarfile.data_filter` (Python 3.12+).
- On Windows ARM64 with the [Snapdragon-X2E94100](https://github.com/mastroiannim/Snapdragon-X2E94100) stack at `%USERPROFILE%\llama-cpp\llama-bin-win-cpu-arm64` (or `HEXAGON_BIN_DIR` / `"bin_dir": "auto"`), `bin_dir` is reused directly without C++ compilation (fetching only the Python converter sources if `llama_dir` is `null`). Sets `ADSP_LIBRARY_PATH`, `GGML_HEXAGON_OPBATCH=512`, `GGML_HEXAGON_VTCM_SIZE=8M`, applies `HTP0` / `GPUOpenCL` heuristics, and logs offload telemetry in `conversion.json`. Override with `MOEDIET_DISABLE_SNAPDRAGON=1` or `--gguf-device cpu`.
- Standalone export accepts `--llama-dir`, `--bin-dir`, `--gguf-device`, `--tensor-split`, and `--bench`. On Snapdragon `HTP0` MoE runs, prefer `--qtype Q4_0` (see [config.local.snapdragon.json](config.local.snapdragon.json)).

## Hugging Face Jobs

Requires only the launcher environment. Token must allow starting Jobs, reading any private source repo, and writing to the target repo.
**HF Jobs bills account compute credits.**

```powershell
hf auth login
python .\run.py --config .\config.hf.json --repo <your-user>/moediet-runs --dry-run
python .\run.py --config .\config.hf.json --repo <your-user>/moediet-runs --tags python "c++" devops
```

`--dry-run` validates offline without downloading or launching compute. Credentials come from `hf auth login` or `HF_TOKEN` (forwarded as a Job secret). Public output repos are rejected unless `allow_public_output: true` is set explicitly. The launcher pins the source commit and uploads only required files.

Outputs are saved under `runs/<JOB_ID>/` in two commits: mask/report/checkpoint **before** conversion, then GGUF after native verification.

```powershell
hf jobs logs JOB_ID
hf download <your-user>/moediet-runs "runs/JOB_ID/gguf/Q4_K_M/model-Q4_K_M.gguf" --local-dir .\download
```

Reload the HF checkpoint with `AutoModelForCausalLM.from_pretrained("<your-user>/moediet-runs", subfolder="runs/JOB_ID/checkpoint")`.
Active profiles: [config.hf.json](config.hf.json) (OLMoE, L4, `Q4_K_M`), [config.hf.qwen3next.prune.json](config.hf.qwen3next.prune.json) (Qwen3-Next-80B prune+export), and [config.hf.qwen3next.pairlab.json](config.hf.qwen3next.pairlab.json) (`pairlab` WIP; see [reports/PAIR-EXPERIMENT-1.md](reports/PAIR-EXPERIMENT-1.md)).
Docs: [HF Jobs](https://huggingface.co/docs/hub/jobs-overview) · [Pricing](https://huggingface.co/docs/hub/jobs-pricing).

## Direct GGUF Pruning

`gguf_prune.py` copies kept quantized expert blocks and router rows directly without creating an F16/BF16 intermediate.
It preserves `top_k`, PLE, shared experts, attention, SSM, hyper-connections, and tokenizer.
Supports `qwen4exp` (separate `gate`/`up`/`down` tensors, `F32` router), including MTP `nextn_predict_layers` blocks and provenance methods `identity`, `manual`, `routing_trace`, and `llama_cpp_router_profile`.
Verified expert tensor types: `Q4_0`, `Q4_1`, `Q5_0`, `IQ3_XXS`, `IQ4_XS`, `IQ4_NL`, `Q2_0`, `IQ2_S`.
Fused layouts, grouped routing, empty/nested metadata arrays, and big-endian GGUFs are rejected.

```powershell
$modelGguf = '<path-to-model>\Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf'
.\.venv-gguf\Scripts\python.exe .\gguf_prune.py inspect --model $modelGguf --budgets 256 192 128
.\.venv-gguf\Scripts\python.exe .\gguf_prune.py inspect --model $modelGguf --identity-selection .\selection.qwen38.json
.\.venv-gguf\Scripts\python.exe .\gguf_prune.py compact --model $modelGguf --selection .\selection.qwen38.json --out .\runs\qwen38-gguf
```

- `inspect` reads headers only (JSON on stdout, progress on stderr); `--identity-selection` implies `--hash` and emits a full-expert manifest (`layers`, sorted unique `expert_ids`, source SHA-256s, `provenance`).
- For manual pruning, edit `expert_ids` (minimum `top_k` per layer) and set `provenance.method` to `manual`. Legacy HF/OLMoE masks are not compatible.
- Public Hub sources (header-only HTTP Range with `If-Match`; compaction still downloads kept bytes):

```powershell
.\.venv-gguf\Scripts\python.exe .\gguf_prune.py inspect-hub --repo-id $repo --revision $revision --path $path --identity-selection .\selection.qwen38.json
.\.venv-gguf\Scripts\python.exe .\gguf_prune.py compact-hub --repo-id $repo --revision $revision --path $path --selection .\selection.qwen38.json --out .\runs\qwen38-gguf
```

Default per-shard limits: 64 MiB header, 1,000,000 directory items, max 20,000 Range requests (`--max-header-bytes`, `--max-directory-items`).
Output is written to a new directory (preserving shard count) with `selection.json` and `report.json` (source/output hashes, `expert_ids[new_id] = old_id`, byte counts, peak RSS), promoted only after full payload re-read verification. Inputs and existing destinations are never overwritten.
Peak disk requires source + output (~146.24 GiB for `UD-IQ4_XS` at 256E; ~174.48 GiB for identity copy).
Final status is `compacted_unvalidated`: `structural_validation.passed=true` certifies binary layout integrity only; `runtime_smoke` and `quality_validation` remain `not_run`. Do not invoke `run.py` for this GGUF path.

## Outputs and Statuses

| File under run dir | Purpose |
| --- | --- |
| `mask.json`, `report.json` | Source metadata, selected experts, probes, scores, KL, top-1 agreement, and decision (only these two files are written on fallback). |
| `checkpoint/` | Physically pruned HF checkpoint + tokenizer. |
| `gguf/<QTYPE>/model-<QTYPE>.gguf` | Native `llama.cpp` artifact (`Q4_K_M` or `Q4_0`). |
| `gguf/<QTYPE>/conversion.json` | Byte sizes, SHA-256, actual tensor types, topology, and CPU smoke test result. |

Statuses: `pruned` (accepted), `unchanged_no_candidate` (no budget passed selection), `unchanged_audit_failed` (audit failed, full mask returned), `mask_only_checkpoint_audit_failed` (reloaded checkpoint diverged from masked path; only mask kept). `--mask-only` exports routing config only.
KL measures fidelity to the base model on probe prefixes, not task correctness or post-quantization degradation.

## Selection Algorithm

1. **Probes:** Distinct `profile`, `select`, and `audit` prompts per tag plus an out-of-domain `__control__` group (built-in probes are English).
2. **Profiling:** Reconstructs native FP32 top-k weights from router logits (excluded experts = 0). `score = mean_tag - lambda * mean_control` (default `--lambda 0.5`).
3. **Selection & Audit:** Keeps top-scoring experts per layer for each budget, runs greedy continuations on identical prefixes, and checks `KL(P_full || P_cand) <= --max-kl` (`0.10` nats/token default) per group (`--eval-tokens 8` max). The first passing budget advances to `audit` on unseen prompts; audit failure falls back to the full mask.

OLMoE defaults: 16 layers, 64 experts, top-8, budgets `8, 16, 32` (fallback `64`).

## Custom Corpus

`--corpus cases.json` replaces built-in templates. Every split must include all normalized tags and `__control__`, with no empty lists or cross-split duplicates. Non-English prompts are supported.

```json
{
  "profile": {"python": ["Diagnose a shared mutable default argument in Python."], "__control__": ["Explain how a map compass works."]},
  "select": {"python": ["Show how yield changes file iteration."], "__control__": ["Explain why a compass needs a declination correction."]},
  "audit": {"python": ["Repair a late-bound lambda in a loop."], "__control__": ["Estimate distance using two points on a scale map."]}
}
```

Default agentic corpus: [corpora/agents-v1.json](corpora/agents-v1.json). Keep `--tags` aligned with corpus group names.

## Safetensors Inventory

```powershell
python .\run.py --config .\config.json --inspect-safetensors
```

Reads headers only (local dir or pinned Hub repo via HTTP Range, no fallback to full download) and validates index, shards, shapes, dtypes, and offsets. Does not validate adapter contracts or enable `qwen4_exp`.

## Tests

```powershell
# PyTorch suite (requirements-q4.txt env)
python -m unittest -v

# GGUF suite (.venv-gguf env)
.\.venv-gguf\Scripts\python.exe -m unittest -v test_gguf_prune
```

The optional native OLMoE/`llama.cpp` test runs only when `MOEDIET_TEST_TOKENIZER` is set (downloads config + tokenizer only; generates tiny random weights):

```powershell
hf download allenai/OLMoE-1B-7B-0125-Instruct --revision b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e --include "config.json" "*token*" --local-dir .\test-tokenizer
$env:MOEDIET_TEST_TOKENIZER = (Resolve-Path .\test-tokenizer).Path
python -m unittest -v
```

Use `MOEDIET_TEST_LLAMA_DIR` to point to a prebuilt `llama.cpp` checkout. GGUF tests synthesize real files across supported quant types without PyTorch.

References: [OLMoE config](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct/blob/b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e/config.json) · [Weights index](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct/blob/b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e/model.safetensors.index.json) · [Transformers 4.55.4 OLMoE](https://github.com/huggingface/transformers/blob/v4.55.4/src/transformers/models/olmoe/modeling_olmoe.py)
