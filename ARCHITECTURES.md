# Architecture Profiles and Schema v2

MoEDiet decouples selection and audit from MoE module access. JSON profiles select an existing Python implementation and declare module/config paths—no dynamic code, imports, or expressions are executed.

## Current Support

| `model_type` | HF profiling, masking & compaction | GGUF export |
| --- | --- | --- |
| `olmoe` | Implemented; tested on real Transformers fixture | Supported (AllenAI 0125 profile only) |
| `qwen2_moe` | Implemented; dense layers + shared experts tested | Disabled |
| `qwen3_moe` | Implemented; dense layers tested | Disabled |
| `qwen4_exp` (Qwen3.8-Flash-Next) | Unsupported; blocked before Job | Disabled |

Executable HF adapters are pinned to **Transformers `4.55.4`** and verified on small random-weight fixtures (not pretrained quality benchmarks).
For quantized `qwen4exp` GGUFs, use the standalone `gguf_prune.py` CLI instead; see [Direct GGUF Pruning](README.md#direct-gguf-pruning).
`qwen3_moe` and `qwen4_exp` are distinct architectures; `architectures/qwen4_exp.json` is an explicit unsupported descriptor. Supporting `qwen4_exp` in HF requires a dedicated adapter for fused experts, nested `text_config`, multimodal paths, PLE, and serialization.

## Experiment Configuration (v2)

`config.hf.v2.json` configures OLMoE with `lambda=0`, mandatory `__control__`, v1 probes, and relative cuts (`48/56/60/62` of `64`).
`config.local.qwen3-moe.json` targets a pre-downloaded checkpoint at `models/qwen3-moe`.

```powershell
# Offline schema, path, and profile check (no network or billing)
python .\run.py --config .\config.hf.v2.json --dry-run

# Resolve Hub revision and read config.json (no weight download or Job launch)
python .\run.py --config .\config.hf.v2.json --preflight

# Execute (mode=hf launches a billed Job)
python .\run.py --config .\config.hf.v2.json
```

Preflight validates model type, profile, routing, budgets, input quantization, and export target (not available RAM or quality). It also runs before HF upload/Job creation. Explicitly unsupported profiles fail even on `--dry-run`. Omitting `architecture_profile` with a Hub ID requires online `--preflight`.

Key v2 fields (v1 remains supported):
- `model`: `id` plus optional `revision` (Hub refs are pinned to a commit SHA).
- `architecture_profile`: built-in name or JSON-relative path; defaults to the built-in matching `model_type`.
- `pruning.budgets` / `pruning.keep_fractions` (mutually exclusive): fractions round up and refer to **routed experts per MoE layer**, not total parameters (`75%` = `48/64` or `384/512`). Values below `top_k` are rejected; dense layers stay intact; fallback to the full model is automatic.
- `preserve_top_k=true`, `shared_experts="preserve"`, and `require_control=true` are enforced invariants in this version.
- `validation`: `max_kl`, `eval_tokens`. `build`: `lambda`, `device`, `dtype`. Duplicate keys/params are rejected.
- `export.format`: `"hf"` saves without conversion; `"gguf"` requires a supported exporter and `Q4_K_M` or `Q4_0`. In `mode="local"`, optional fields include `export.device` (`auto`, `cpu`, `snapdragon`, `HTP0`, `GPUOpenCL`, `HTP0,GPUOpenCL`), `export.tensor_split`, `export.bench`, and `bin_dir: "auto"` (auto-detects `%USERPROFILE%\llama-cpp\llama-bin-win-cpu-arm64` without requiring `llama_dir`).

Execution targets CPU or a single CUDA GPU (no multi-GPU sharding, offload, quantized-weight pruning, or vision inputs).

## Custom Profiles

Start from `architectures/olmoe.json` or `architectures/qwen2_moe.json`:
- `model_type`: exact match to source `config.json`.
- `implementation`: currently `softmax_topk_modulelist_v1`.
- `transformers_version`: exact verified Transformers version.
- `layout`: backbone/layer-list paths on the model, MoE block path per layer, and router/expert/attribute paths inside the block.
- `config`: field paths relative to model config.
- `layer_selection`: `all` or `qwen_sparse_step` (uses `mlp_only_layers` and `decoder_sparse_step`).
- `shared_experts`: list of modules and sigmoid gates to preserve.

`softmax_topk_modulelist_v1` requires bias-free `Linear` routers, `ModuleList` experts, FP32 softmax, top-k, and optional normalization. Fused expert tensors or grouped routing require a new Python adapter (update `adapters.adapter_for`, `architecture.py`, and add small-model tests). Unknown fields and non-declarative paths are rejected; loading uses `AutoModelForCausalLM` without `trust_remote_code`.

## Verification & Reproducibility

Before profiling, the worker reconstructs MoE block outputs on a short prefix and compares them against the native forward pass (catching omitted shared experts, etc.), then validates the identity mask.
When a pruned budget passes both `select` and `audit`, the model is compacted, saved, reloaded, and checked for both original-vs-reloaded audit KL and mask-vs-reloaded numerical equivalence on the audit prefixes.

Log-probability equivalence tolerances (independent of the KL gate): `float32 (atol=1e-4, rtol=1e-5)`, `float16 (0.02, 0.001)`, `bfloat16 (0.125, 0.001)`. On mismatch, only the mask is kept and the temporary checkpoint is discarded.

v2 masks and reports embed the full profile and its SHA-256; checkpoints embed the profile in `config.json` with explicit MoE layer indices. For HF Jobs, profiles and code are bundled in the pinned commit.

```powershell
python -m unittest -v
```

Covers small OLMoE, Qwen2-MoE, and Qwen3-MoE fixtures (normalization, dense layers, shared experts, hook cleanup on exceptions, distribution checks, save/reload, cached generation, non-equivalent checkpoint rejection, v1/v2 validation, simulated HF transport). Native GGUF export test is optional (`MOEDIET_TEST_TOKENIZER`).
