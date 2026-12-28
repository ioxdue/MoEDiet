# Qwen3.8-Flash-Next (`qwen4_exp`) — MoEDiet Adapter Spec

**Date:** 2026-11-05 | **Status:** Design specification only (not enabled in runtime).

MoE pruning is feasible by slicing 3 fused tensors along the expert axis, but requires a dedicated Python adapter (`qwen4_exp_fused_topk_v1`), a runtime newer than Transformers `4.55.4`, and explicit load/save contracts. A Qwen3-MoE JSON profile cannot cover this architecture.

## 1. Evidence Scope

Inspected: public `Qwen/Qwen3.8-Flash-Next` `config.json` on `main`, upstream Transformers at commit `cdb75de4adf71059c01f58dbd2d24d85084a397d`, and local MoEDiet sources.
Revision `b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e` referenced in the experiment profile was **not** readable (index and safetensors headers unverified).
Shapes below reflect the runtime contract derived from code and public config, not a byte-level audit of that snapshot. Only an isolated MoE block check (Section 9) has been executed.

## 2. Reference Config (`config.json`, multimodal wrapper)

| Field | Value |
| --- | --- |
| `model_type` / `architectures[0]` | `qwen4_exp` / `Qwen4ExpForConditionalGeneration` |
| `text_config.model_type` | `qwen4_exp_text` |
| `num_hidden_layers` / `hidden_size` | `48` / `2560` |
| `num_experts` / `num_experts_per_tok` | `512` / `10` |
| `moe_intermediate_size` / `shared_expert_intermediate_size` | `640` / `640` |
| `hidden_act` / `dtype` / `tie_word_embeddings` | `silu` / `bfloat16` / `false` |
| `max_position_embeddings` / `vocab_size` | `262144` / `248320` |
| `hc_count` / `hc_lowrank` | `4` / `320` |
| `ple_layer_ids` (1-indexed) / `ple_embed_dim` / `split_ngram_parts` | `[2]` / `2560` / `128` |
| `mtp_num_hidden_layers` | `1` |
| `transformers_version` | `5.8.0.dev0` (checkpoint metadata, not a reproducible pin) |

`norm_topk_prob` is omitted in `config.json` and defaults to `True` in upstream config code [3]; preflight must resolve this default per pinned runtime. All 48 layers contain MoE blocks; the 3:1 alternation applies to attention only (`36` Gated DeltaNet + `12` QSA at 0-based indices `3, 7, …, 47`, normalized from `full_attention` to `indexed_attention`).

## 3. Module Paths & Runtime Tensor Shapes

| Item | Multimodal (`Qwen4ExpForConditionalGeneration`) | Text-only (`Qwen4ExpForCausalLM`) |
| --- | --- | --- |
| Text config | `model.config.text_config` | `model.config` |
| Text backbone | `model.model.language_model` | `model.model` |
| Layers | `model.model.language_model.layers` | `model.model.layers` |
| MoE block | `layers[i].mlp` | `layers[i].mlp` |
| Vision / LM head | `model.model.visual` / `model.lm_head` | none / `model.lm_head` |

`state_dict` prefixes omit the leading `model.` (`model.language_model.layers.{i}.mlp.` vs `model.layers.{i}.mlp.`). With `E=512, H=2560, I=640, K=10`:

| Relative `state_dict` key | Shape | Pruning action |
| --- | --- | --- |
| `gate.weight` | `[512, 2560]` (`[E, H]`) | slice axis 0 |
| `experts.gate_up_proj` | `[512, 1280, 2560]` (`[E, 2I, H]`) | slice axis 0 (`gate` first `I` rows, `up` next `I`) |
| `experts.down_proj` | `[512, 2560, 640]` (`[E, H, I]`) | slice axis 0 |
| `shared_expert.{gate,up}_proj.weight` | `[640, 2560]` | preserve |
| `shared_expert.down_proj.weight` | `[2560, 640]` | preserve |
| `shared_expert_gate.weight` | `[1, 2560]` | preserve |

`gate` is `Qwen4ExpTextTopKRouter` (not `nn.Linear`) and `experts` is `Qwen4ExpTextExperts` (not `ModuleList`). Hyper-connection width `4H=10240` is reduced to `H=2560` before MoE by `mlp_hyper_connection`.

## 4. Routing & Masking Contract

For each token `x` (bias-free):
1. `z = linear(x, gate.weight)`; softmax in FP32.
2. Top-`K=10` selection; renormalize when `norm_topk_prob=True`, then cast weights to logit dtype.
3. Routed sum: `sum_e w_e * (W_down[e] @ (silu(W_gate[e] @ x) * (W_up[e] @ x)))` + `sigmoid(shared_expert_gate(x)) * shared_expert(x)`.

The router returns `(router_logits, routing_weights, selected_experts)` (`[T, E]`, `[T, K]`, `[T, K]`). Modifying only `router_logits` does **not** prune.

Proposed `masked(model, rows)` contract:
- Validate 48 sorted, unique ID lists in `[0, E)` with uniform budget `10 <= B <= 512`.
- Mask excluded logits to `-inf`, recompute FP32 softmax / top-k / renormalization / cast, and return all three tuple elements (keeping original `0..511` indices).
- Pass through untouched when `B == E`; remove hooks reliably on errors; disallow duplicate hooks or unverified fused kernels.
- Restrict v1 to `norm_topk_prob=True`. Expect minor FP rounding / tie-break differences between masked and compacted execution (no universal bit-exact claim).

## 5. Compaction & Serialization

- Slice `gate.weight`, `experts.gate_up_proj`, and `experts.down_proj` with `index_select(0, S)` into contiguous `nn.Parameter`s preserving dtype, device, and `requires_grad`.
- Set `gate.num_experts = experts.num_experts = B` (`gate.top_k` stays `10`). Update `text_config.num_experts`, any config mirrors, and `model.num_experts` (text wrapper).
- Embed profile and `new_id -> old_id` maps per layer; respect dispatch/offload hooks on multi-device placement.
- **Format separation:** upstream `conversion_mapping.py` [4] can fuse per-expert `experts.{e}.{gate,up,down}_proj.weight` at load time and concatenate `ngram_embedding.shard_*.weight` into `ple.ple_embedding.ngram_embedding.weight`. Never infer on-disk layout from runtime tensor shapes; verify index, shard ordering, and expert counts after export.
- **MTP / Vision:** upstream loaders ignore `^mtp.*` (and `model.visual.*` in text-only mode). Record intentionally excluded keys explicitly. Preserve multimodal wrapper for the first HF release (vision retained but untested by text probes), and explicitly disable MTP if the loader cannot slice/represent it consistently.

## 6. Preserved Modules & Memory Budget

Preserve `linear_attn`, `self_attn` + `indexer`, hyper-connections, `layers[1].ple`, input/output embeddings (`[248320, 2560]` each), `lm_head`, and `visual`.
PLE uses 16 n-gram heads × 160 dims; upstream prime sizing + 128-padding yields `[320001536, 160]` (`51.2B` params, **~95.37 GiB in BF16**, invariant under expert pruning).

Routed trunk experts in BF16 (`48 * E * 3 * 2560 * 640 * 2` bytes):

| Kept `E` / layer | Fraction | Experts (GiB) | Savings vs 512 (GiB) |
| ---: | ---: | ---: | ---: |
| 512 | 100% | 225.000 | 0.000 |
| 496 | 96.875% | 217.969 | 7.031 |
| 480 | 93.75% | 210.938 | 14.063 |
| 448 | 87.5% | 196.875 | 28.125 |
| 384 | 75% | 168.750 | 56.250 |

**Experts + PLE alone occupy ~320.37 GiB BF16** before attention, shared experts, vision, MTP, caches, and save buffers; single-L4 `.to(cuda)` is infeasible.
Use budgets `384/448/480/496` (plus `512` control) to match prior relative cuts (`48/56/60/62` on 64 experts would be only `9.4–12.1%` of 512).

## 7. Planned MoEDiet Changes (`qwen4_exp_fused_topk_v1`)

| Module | Change |
| --- | --- |
| `architecture.py` | Fused-layout validation, nested config, runtime-bound defaults, all 48 layers |
| `adapters.py` / `adapter_for` | Tuple-returning router hook, `index_select` compaction, explicit dispatch |
| `moediet.py` / `preflight.py` | Native wrapper selection, ignored-key accounting, placement strategy, header-only Hub preflight (block quantized checkpoints in v1) |
| `routing.py` / `fidelity.py` | Tuple capture/cast parity, per-layer stats accumulation, hybrid-cache equivalence checks |
| `requirements*.txt` / `hf_jobs.py` | Isolated pinned runtime (keep Transformers `4.55.4` isolated for existing adapters) |
| `architectures/qwen4_exp.json` | Keep `implementation=unsupported` until all acceptance gates pass |
| `gguf_export.py` | Separate project (valid HF checkpoint ≠ valid Q4 GGUF export) |

## 8. Acceptance Gates

1. Small 4-layer full-class fixture covering GDN + QSA, reduced PLE at layer 2, 4 HC streams, and shared expert.
2. Shape/contract check, identity mask, `B=K` and intermediate `B`, batch/multi-token inputs, ties, and tiny weights.
3. Masked-vs-compacted equivalence pre- and post-`save_pretrained`/reload; preserved weights unchanged.
4. Prefill/decode with cache, EOS, and padding; n-gram/QSA index invariance; justified per-dtype tolerances distinct from KL.
5. Verified on-disk format(s) + complete tensor manifest covering MTP and vision policy.
6. Real-checkpoint run only under a verified memory plan with separate tag and `__control__` audits.

## 9. Isolated Check Executed

Extracted `Qwen4ExpText{MLP,Experts,TopKRouter,SparseMoeBlock}` via AST (eager PyTorch `2.15.0+cpu`, FP32 random weights, seed `19`, `E=8, K=2, H=16, I=12, shared=8, B=2, T=7`, kept `[0,2,5,7]`):
- Modifying only `router_logits` leaves output identical: **confirmed**.
- Recomputing the full 3-tuple matches slicing all three tensors: **max abs diff `0.0`**.
- Correct mask changes output vs base: **max abs diff `0.9252310991287231`**.
- Hook cleanup after execution: **confirmed**.

Does **not** validate full model loading, saving, BF16, fused kernels, cache, vision, or quality.

## Sources

- [1] [Qwen3.8-Flash-Next `config.json` (main, 2026-11-05)](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/config.json)
- [2] [`modeling_qwen4_exp.py` @ `cdb75de4`](https://github.com/huggingface/transformers/blob/cdb75de4adf71059c01f58dbd2d24d85084a397d/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py) (MoE 891–987, PLE 1067–1244, decoder 1247–1299, wrappers 1568 / 2362)
- [3] [`configuration_qwen4_exp.py` @ `cdb75de4`](https://github.com/huggingface/transformers/blob/cdb75de4adf71059c01f58dbd2d24d85084a397d/src/transformers/models/qwen4_exp/configuration_qwen4_exp.py)
- [4] [`conversion_mapping.py` @ `cdb75de4`](https://github.com/huggingface/transformers/blob/cdb75de4adf71059c01f58dbd2d24d85084a397d/src/transformers/conversion_mapping.py)
- [5] [Transformers `qwen4_exp` docs](https://huggingface.co/docs/transformers/main/model_doc/qwen4_exp)
