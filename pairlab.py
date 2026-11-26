"""Pair-sharing experiment: one layer, one expert pair, router untouched.

Protocol (frozen before the search):
  C1  original vs replay-original on the same prefixes, with repetitions
      -> measures the KL floor of the measurement itself.
  C2  identity through hooks ACTUALLY INSTALLED on the full expert set.
      Note: adapters.masked() skips hook installation when the mask keeps
      every expert, so the identity check in moediet.build() compares the
      model with itself. C2 exercises the real hook path.
  C3  null mask through the reduced-mask path: mask only experts that no
      probe token routes to; logits must stay within numerical noise.
  C4  full forward (no cache) vs incremental generation with KV cache,
      compared separately from the KL path.

  Then, on one layer: candidates B (E_b<-E_a), C (E_a<-E_b), D (both<-E_m),
  E (D + one motivated scalar correction, only if the diagnosis justifies it).
  Router rows, expert IDs and top-k logic are never changed; when both IDs
  are selected the native sum g_a*E_m + g_b*E_m keeps both contributions.

  Thresholds are derived deterministically from the measured C1 floor:
      kl_tolerance = max(3 * floor, 1e-4)
  No gradient descent, no distillation anywhere in this module.
"""

import argparse
import copy
import hashlib
import json
import math
from contextlib import contextmanager, ExitStack
from pathlib import Path
import subprocess
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from adapters import adapter_for
from fidelity import compare, log_probs
from routing import continuation, encode


# ---------------------------------------------------------------- fixtures

def tiny_fixture(seed=19, num_experts=16, top_k=4, layers=6, hidden=128):
    """Small random Qwen3Next for mechanics tests. No tokenizer, no Hub."""
    from transformers.models.qwen3_next import Qwen3NextConfig, Qwen3NextForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen3NextConfig(
        vocab_size=256, hidden_size=hidden, num_hidden_layers=layers,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        intermediate_size=hidden, moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_experts=num_experts, num_experts_per_tok=top_k,
        linear_key_head_dim=16, linear_value_head_dim=16,
        linear_num_key_heads=4, linear_num_value_heads=4, linear_conv_kernel_dim=4,
        full_attention_interval=4, decoder_sparse_step=1, mlp_only_layers=[0],
        max_position_embeddings=512, norm_topk_prob=True,
        eos_token_id=255, pad_token_id=0, bos_token_id=1,
        attn_implementation='eager',
    )
    return Qwen3NextForCausalLM(cfg).eval()


class _PadShim:
    pad_token_id = 0


def sample_ids(seed, count=6, length=24, vocab=256):
    gen = torch.Generator().manual_seed(seed)
    return [torch.randint(2, vocab, (1, length), generator=gen) for _ in range(count)]


# ------------------------------------------------------------------- traces

@torch.inference_mode()
def traces_from_ids(model, ids_list, steps, group):
    """Greedy continuations + no-cache log-probs; fidelity.Trace without tokenizer."""
    from fidelity import Trace
    traces = []
    for ids in ids_list:
        ids = ids.to(model.get_input_embeddings().weight.device)
        sequence = continuation(model, _PadShim, ids, steps)
        used = sequence.shape[1] - ids.shape[1]
        if used < 1:
            raise ValueError('Continuazione vuota.')
        prefix = sequence[:, :-1].cpu()
        traces.append(Trace(group, prefix, log_probs(model, prefix, used), ids.shape[1]))
    return traces


# ----------------------------------------------------------------- controls

@torch.inference_mode()
def control_replay_floor(model, traces, repetitions=2):
    """C1: replay the SAME model on the same prefixes; KL must be ~0."""
    floors = []
    for _ in range(repetitions):
        floors.append(compare(traces, [log_probs(model, t.prefix, len(t.original)) for t in traces]))
    return floors


@contextmanager
def masked_forced(model, rows):
    """Like adapters.masked but installs hooks even when rows keep every expert."""
    adapter = adapter_for(model)
    layers = adapter.validate_rows(model, rows)
    with ExitStack() as stack:
        for block, ids in zip(layers, rows):
            gate = adapter.router(block)
            excluded = torch.ones(gate.out_features, device=gate.weight.device, dtype=torch.bool)
            excluded[ids] = False

            def mask_logits(module, args, logits, excluded=excluded):
                return logits.masked_fill(excluded, -torch.inf)

            stack.callback(gate.register_forward_hook(mask_logits).remove)
        yield


@torch.inference_mode()
def control_forced_identity(model, probe):
    """C2: full mask with hooks actually installed must be an exact identity."""
    adapter = adapter_for(model)
    device = model.get_input_embeddings().weight.device
    probe = probe[:, :64].to(device)
    base = model(input_ids=probe, use_cache=False).logits
    rows = [list(range(adapter.router(block).out_features)) for block in adapter.blocks(model)]
    with masked_forced(model, rows):
        masked = model(input_ids=probe, use_cache=False).logits
    delta = (base - masked).abs().max().item()
    return {'passed': bool(torch.equal(base, masked)), 'max_abs_delta': delta,
            'hooks_installed_on_all_layers': True,
            'note': 'moediet.build identity check installs zero hooks (adapters.masked skips full rows)'}


@torch.inference_mode()
def control_null_mask(model, ids_list):
    """C3: mask only never-routed experts through the reduced-mask path.

    Hooks ARE installed (rows shorter than the full set), so -inf flows
    through softmax; tokens never routing to masked experts must keep
    identical top-k weights up to numerical noise.
    """
    adapter = adapter_for(model)
    blocks = adapter.blocks(model)
    device = model.get_input_embeddings().weight.device
    total = adapter.router(blocks[0]).out_features
    top_k = read_top_k(adapter, blocks[0])
    used = [set() for _ in blocks]
    for ids in ids_list:
        for i, logits in enumerate(adapter.router_logits(model, ids.to(device))):
            _, chosen = adapter.weights(blocks[i], logits)
            used[i] |= set(chosen.reshape(-1).tolist())
    rows, dropped = [], 0
    keeps = []
    for i in range(len(blocks)):
        keep = sorted(used[i]) if len(used[i]) >= top_k else list(range(total))
        keeps.append(keep)
    uniform = max(len(k) for k in keeps)  # validate_rows requires a uniform budget
    for keep in keeps:
        if len(keep) < uniform:
            fill = [e for e in range(total) if e not in keep][:uniform - len(keep)]
            keep = sorted(keep + fill)  # extra kept experts are harmless for identity
        dropped += total - len(keep)
        rows.append(keep)
    probe = ids_list[0][:, :64].to(device)
    base = model(input_ids=probe, use_cache=False).logits
    with adapter.masked(model, rows):
        masked = model(input_ids=probe, use_cache=False).logits
    return {'hooks_path_exercised': dropped > 0,
            'never_routed_experts_masked': int(dropped),
            'layers_with_hooks': sum(1 for r in rows if len(r) < total),
            'max_abs_delta': float((base - masked).abs().max()),
            'mean_abs_delta': float((base - masked).abs().mean())}


def read_top_k(adapter, block):
    from architecture import read_path
    return read_path(block, adapter.layout['top_k'])


@torch.inference_mode()
def control_cache_coherence(model, ids_list, steps=8):
    """C4: no-cache log-probs vs incremental KV-cache generation scores."""
    device = model.get_input_embeddings().weight.device
    deltas = []
    for ids in ids_list:
        ids = ids.to(device)
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=steps,
                             do_sample=False, num_beams=1, use_cache=True, pad_token_id=0,
                             output_scores=True, return_dict_in_generate=True)
        cached = torch.stack([s[0].float().log_softmax(-1) for s in out.scores])  # [steps, vocab]
        prefix = out.sequences[:, :-1]
        plain = log_probs(model, prefix, cached.shape[0])
        deltas.append(float((cached.cpu() - plain).abs().max()))
    return {'max_abs_delta': max(deltas), 'per_prompt': deltas}


# ------------------------------------------------------- layer probing

@torch.inference_mode()
def routing_concentration(model, prefixes):
    """Mean top-1 routing weight per layer, one backbone pass per prefix."""
    adapter = adapter_for(model)
    blocks = adapter.blocks(model)
    device = model.get_input_embeddings().weight.device
    sums = torch.zeros(len(blocks), dtype=torch.float64)
    n = 0
    for ids in prefixes:
        for i, logits in enumerate(adapter.router_logits(model, ids.to(device))):
            weights, _ = adapter.weights(blocks[i], logits)
            sums[i] += weights.max(dim=-1).values.double().sum().cpu()
        n += logits.shape[0]
    return (sums / n).tolist()


@torch.inference_mode()
def capture_layer(model, layer_pos, prefixes):
    """Capture MoE block inputs/outputs and routing weights for one layer."""
    adapter = adapter_for(model)
    blocks = adapter.blocks(model)
    block = blocks[layer_pos]
    gate = adapter.router(block)
    device = model.get_input_embeddings().weight.device
    store = {'x': [], 'y': []}

    def pre_hook(module, args):
        store['x'].append(args[0].detach().reshape(-1, args[0].shape[-1]).float().cpu())

    def post_hook(module, args, output):
        out = output[0] if isinstance(output, tuple) else output
        store['y'].append(out.detach().reshape(-1, out.shape[-1]).float().cpu())

    handles = [block.register_forward_pre_hook(pre_hook), block.register_forward_hook(post_hook)]
    try:
        from architecture import read_path
        backbone = read_path(model, adapter.layout['backbone'])
        for ids in prefixes:
            backbone(input_ids=ids.to(device), use_cache=False,
                     output_router_logits=False, return_dict=True)
    finally:
        for h in handles:
            h.remove()
    x = torch.cat(store['x'])
    y = torch.cat(store['y'])
    logits = gate(x.to(gate.weight.device)).float().cpu()
    weights, chosen = adapter.weights(block, logits)
    return {'x': x, 'y': y, 'weights': weights, 'chosen': chosen, 'block': block}


@torch.inference_mode()
def block_output(block, x):
    n, h = x.shape
    out = block(x.to(next(block.parameters()).device).view(1, n, h))  # sparse MLP wants 3D
    out = out[0] if isinstance(out, tuple) else out
    return out.detach().reshape(n, h).float().cpu()


@torch.inference_mode()
def expert_table(block, x, adapter):
    """E_i(x) for every expert on the captured inputs."""
    experts = adapter.experts(block)
    device = next(experts[0].parameters()).device
    return [experts[i](x.to(device)).detach().float().cpu() for i in range(len(experts))]


def pair_scores(cap, adapter, min_co=4):
    """Rank candidate pairs by output cosine similarity on co-selected tokens.

    Routing stats only narrow candidates (co-selection count); the ranking
    signal is the measured agreement of the two experts on the same inputs.
    No semantic role is attributed to any expert.
    """
    block, chosen = cap['block'], cap['chosen']
    total = len(adapter.experts(block))
    counts = torch.zeros(total, dtype=torch.long)
    co = torch.zeros(total, total, dtype=torch.long)
    for e in range(total):
        counts[e] = (chosen == e).any(-1).sum()
    for row in chosen:
        ids = row.unique()
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                co[ids[i], ids[j]] += 1
                co[ids[j], ids[i]] += 1
    cand = [(a, b) for a in range(total) for b in range(a + 1, total)
            if co[a, b] >= min_co and counts[a] >= min_co and counts[b] >= min_co]
    if not cand:
        return [], co, counts
    table = expert_table(block, cap['x'], adapter)
    results = []
    for a, b in cand:
        both = ((chosen == a).any(-1)) & ((chosen == b).any(-1))
        idx = both.nonzero().reshape(-1)
        ea, eb = table[a][idx], table[b][idx]
        cos = torch.nn.functional.cosine_similarity(ea, eb, dim=-1).mean().item()
        rel = ((ea - eb).norm(dim=-1) / (ea.norm(dim=-1) + eb.norm(dim=-1) + 1e-12)).mean().item()
        results.append({'pair': [a, b], 'co_tokens': int(idx.numel()), 'cosine': cos, 'rel_gap': rel})
    results.sort(key=lambda r: (-r['cosine'], r['pair']))
    return results, co, counts


# ------------------------------------------------------------- interventions

def _copy_expert(dst, src):
    for p_dst, p_src in zip(dst.parameters(), src.parameters()):
        p_dst.data.copy_(p_src.data)


def _scale_down(expert, s):
    for name, p in expert.named_parameters():
        if 'down_proj' in name:
            p.data.mul_(s)
            return
    raise ValueError('down_proj non trovato nell\'esperto.')


def mean_into_both(experts, a, b):
    ea = copy.deepcopy(experts[a])
    eb = copy.deepcopy(experts[b])
    for e in (a, b):
        for p, pa, pb in zip(experts[e].parameters(), ea.parameters(), eb.parameters()):
            p.data.copy_((pa.data + pb.data) / 2)
    return ea, eb


@torch.inference_mode()
def neuron_permutation(expert_a, expert_b):
    """Greedy permutation aligning b's intermediate neurons to a's.

    Applied consistently to gate/up rows and down columns it leaves each
    expert's function EXACTLY unchanged (reindexing only). Greedy matching,
    deterministic; not Hungarian (no scipy dependency in the job runtime).
    """
    ga = {n: p for n, p in expert_a.named_parameters()}
    gb = {n: p for n, p in expert_b.named_parameters()}
    inter = ga['gate_proj.weight'].shape[0]

    def features(g):
        # per-neuron signature: [gate row, up row, down column] -> [inter, 3*hidden]
        rows = torch.cat([g['gate_proj.weight'].float(), g['up_proj.weight'].float(),
                          g['down_proj.weight'].float().t()], dim=1)
        return torch.nn.functional.normalize(rows, dim=-1)

    sim = features(ga) @ features(gb).t()
    perm = torch.full((inter,), -1, dtype=torch.long)
    taken = torch.zeros(inter, dtype=torch.bool)
    order = sim.max(dim=1).values.argsort(descending=True)
    for i in order.tolist():
        row = sim[i].clone()
        row[taken] = -torch.inf
        j = int(row.argmax())
        perm[i] = j
        taken[j] = True
    assert not (perm < 0).any(), 'Permutazione incompleta.'
    return perm


def apply_permutation(expert, perm):
    """Permute intermediate neurons; exact function invariance (reindexing)."""
    with torch.no_grad():
        for name, p in expert.named_parameters():
            if name.startswith('gate_proj') or name.startswith('up_proj'):
                p.data.copy_(p.data[perm])
            elif name.startswith('down_proj'):
                p.data.copy_(p.data[:, perm])


# ------------------------------------------------------------- the experiment

@torch.inference_mode()
def local_error(block, cap, affected):
    y2 = block_output(block, cap['x'])
    y0, x = cap['y'], cap['x']
    num = (y2 - y0).norm(dim=-1)
    den = (y0 - x).norm(dim=-1) + 1e-9  # block's own contribution as scale
    if not affected.any():
        return {'mean_rel': 0.0, 'max_rel': 0.0, 'mean_rel_all': float(num.mean() / den.mean()),
                'affected_tokens': 0}
    return {'mean_rel': float((num[affected] / den[affected]).mean()),
            'max_rel': float((num[affected] / den[affected]).max()),
            'mean_rel_all': float(num.mean() / den.mean()),
            'affected_tokens': int(affected.sum())}


@torch.inference_mode()
def run_variants(model, cap, pair, traces, adapter, fit_scale=True):
    """B/C/D(+E) on the captured layer; weights restored after each variant."""
    block = cap['block']
    a, b = pair
    experts = adapter.experts(block)
    chosen, w = cap['chosen'], cap['weights']
    affected = ((chosen == a).any(-1)) | ((chosen == b).any(-1))
    saved = {e: copy.deepcopy(experts[e].state_dict()) for e in (a, b)}

    def restore():
        for e in (a, b):
            experts[e].load_state_dict(saved[e])

    def kl_now():
        return compare(traces, [log_probs(model, t.prefix, len(t.original)) for t in traces])

    results = {}
    for name, (src, dst) in {'B_Eb<-Ea': (a, b), 'C_Ea<-Eb': (b, a)}.items():
        _copy_expert(experts[dst], experts[src])
        results[name] = {'local': local_error(block, cap, affected), 'kl': kl_now()}
        restore()

    # D: shared expert E_m = mean(E_a, E_b) assigned to BOTH ids.
    mean_into_both(experts, a, b)
    results['D_shared_mean'] = {'local': local_error(block, cap, affected), 'kl': kl_now()}

    # E: D + one scalar output correction, closed-form least squares on the
    # captured tokens. Motivated only if D's damage is mostly amplitude.
    if fit_scale:
        device = next(experts[a].parameters()).device
        x = cap['x']
        em = experts[a](x.to(device)).float().cpu()  # shared expert E_m output
        ga = torch.zeros(x.shape[0])
        gb = torch.zeros(x.shape[0])
        for tok in range(x.shape[0]):
            for slot in range(chosen.shape[1]):
                if chosen[tok, slot] == a:
                    ga[tok] += w[tok, slot]
                elif chosen[tok, slot] == b:
                    gb[tok] += w[tok, slot]
        idx = affected.nonzero().reshape(-1)
        current = block_output(block, x)
        resid = (cap['y'] - current)[idx]
        contrib = ((ga + gb)[idx, None]) * em[idx]
        denom = float((contrib * contrib).sum())
        s = 1.0 + (float((resid * contrib).sum()) / denom if denom > 1e-12 else 0.0)
        if math.isfinite(s) and abs(s - 1.0) > 1e-3:
            _scale_down(experts[a], s)
            _scale_down(experts[b], s)
            results['E_D+scalar'] = {'scale': s, 'local': local_error(block, cap, affected),
                                     'kl': kl_now(),
                                     'hypothesis': 'il danno di D e soprattutto di ampiezza',
                                     'falsifier': 'se E non riduce l\'errore locale rispetto a D, l\'ipotesi cade'}
            # control: same scalar on the ORIGINAL pair -> generic improvement check
            restore()
            _scale_down(experts[a], s)
            _scale_down(experts[b], s)
            results['E_control_on_original'] = {'scale': s, 'local': local_error(block, cap, affected)}
        else:
            results['E_D+scalar'] = {'scale': s, 'skipped': 'correzione non motivata (|s-1| <= 1e-3)'}
    restore()
    return results


# ------------------------------------------------------------------ manifest

def git_head():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              cwd=HERE, check=True).stdout.strip()
    except Exception:
        return None


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def full_experiment(model, ids_by_group, out_dir, layer_pos=None, steps=8, seed=0,
                    min_co=4, model_id='tiny-fixture', revision=None, corpus_path=None):
    out = {'model': model_id, 'revision': revision, 'git_head': git_head(),
           'torch': torch.__version__, 'transformers': __import__('transformers').__version__,
           'dtype': str(model.get_input_embeddings().weight.dtype), 'seed': seed, 'steps': steps,
           'corpus_sha256': sha256_file(corpus_path) if corpus_path else None,
           'device': str(next(model.parameters()).device),
           'groups': {g: len(v) for g, v in ids_by_group.items()}}
    adapter = adapter_for(model)
    blocks = adapter.blocks(model)
    device = model.get_input_embeddings().weight.device

    print('[T] tracce greedy per gruppo...', flush=True)
    traces = [t for group, ids_list in ids_by_group.items()
              for t in traces_from_ids(model, ids_list, steps, group)]
    prefixes = [t.prefix for t in traces]

    print('[C1] pavimento di replay...', flush=True)
    floors = control_replay_floor(model, traces, repetitions=2)
    floor = max(g['kl_nats_per_token'] for f in floors for g in f.values())
    out['C1_replay_floor'] = floors
    out['kl_floor'] = floor
    out['kl_tolerance'] = max(3 * floor, 1e-4)
    out['threshold_rule'] = 'kl_tolerance = max(3 * floor, 1e-4), congelata prima della ricerca'

    print('[C2] identita con hook installati...', flush=True)
    dev0 = ids_by_group[sorted(ids_by_group)[0]][0]
    out['C2_forced_identity'] = control_forced_identity(model, dev0)
    if not out['C2_forced_identity']['passed']:
        out['decision'] = 'STOP: controllo identita fallito; esperimenti di fusione fermati.'
        _write(out_dir, out)
        return out

    print('[C3] maschera nulla attraverso il percorso ridotto...', flush=True)
    all_ids = [i for v in ids_by_group.values() for i in v]
    out['C3_null_mask'] = control_null_mask(model, all_ids)

    print('[C4] coerenza cache KV vs forward completo...', flush=True)
    out['C4_cache'] = control_cache_coherence(model, all_ids[:3], steps)

    print('[S] selezione del layer (routing concentrato)...', flush=True)
    if layer_pos is None:
        conc = routing_concentration(model, prefixes)
        layer_pos = max(range(len(blocks)), key=lambda i: conc[i])
        out['layer_selection'] = {'criterion': 'max mean top-1 routing weight sui prefissi dev+control',
                                  'concentration_by_layer': conc}
    out['layer_pos'] = layer_pos

    print('[S] cattura del layer e selezione della coppia...', flush=True)
    cap = capture_layer(model, layer_pos, prefixes)
    ranking, co, counts = pair_scores(cap, adapter, min_co=min_co)
    out['candidate_pairs'] = ranking[:8]
    if not ranking:
        out['decision'] = 'STOP: nessuna coppia co-selezionata a sufficienza su questo layer.'
        _write(out_dir, out)
        return out
    pair = ranking[0]['pair']
    gen = torch.Generator().manual_seed(seed)
    others = [r['pair'] for r in ranking[1:]]
    control_pair = others[int(torch.randint(len(others), (1,), generator=gen))] if others else None
    out['pair'] = pair
    out['control_pair'] = control_pair

    for label, pr in (('chosen', pair), ('random_control', control_pair)):
        if pr is None:
            continue
        print(f'[X] varianti per la coppia {label} {pr}...', flush=True)
        out[f'variants_{label}'] = run_variants(model, cap, pr, traces, adapter)
    _write(out_dir, out)
    return out


def _write(out_dir, out):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / 'manifest.json'
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    print(f'Manifest: {path}')


# ------------------------------------------------------------------- HF job

def job_main(cfg, work_dir, publish=None):
    """Entry point for the HF worker: real model, corpus probes, full protocol.

    Calibration (profile split), development (select split) and audit
    (audit split) stay separated: this first experiment uses ONLY the
    select split for traces/capture; the audit split is never touched here
    and stays available for a final, independent audit.
    """
    from moediet import load_model, load_tokenizer, resolve_source
    from probes import clean_tags, make_probes
    tags = clean_tags(cfg['tags'])
    corpus = make_probes(tags, cfg.get('corpus'))
    p = cfg.get('pairlab', {})
    cfg_src, source = resolve_source(cfg['model'], cfg['build'].get('revision'), fingerprint=False,
                                     architecture_profile=cfg.get('architecture_profile')
                                     or cfg.get('architecture'))
    model = load_model(source, 'cuda', cfg['build'].get('dtype', 'auto'), cfg_src.moediet_architecture)
    tok = load_tokenizer(source)
    steps = int(p.get('eval_tokens', 8))

    ids_by_group = {}
    for tag in tags:
        ids_by_group[tag] = [encode(model, tok, text, reserve=steps) for text in corpus['select'][tag]]
    ids_by_group['__control__'] = [encode(model, tok, text, reserve=steps)
                                   for text in corpus['select']['__control__']]
    out = full_experiment(model, ids_by_group, work_dir, layer_pos=p.get('layer'),
                          steps=steps, seed=int(p.get('seed', 0)),
                          min_co=int(p.get('min_co_tokens', 16)),
                          model_id=cfg['model'], revision=source.get('revision'),
                          corpus_path=cfg.get('corpus'))
    if publish:
        publish(work_dir, '')
    return out


# ----------------------------------------------------------------------- CLI

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--tiny-fixture', action='store_true', help='Modello casuale piccolo: solo meccanica')
    parser.add_argument('--fixture-seed', type=int, default=19)
    parser.add_argument('--ids-seed', type=int, default=1234)
    parser.add_argument('--steps', type=int, default=8)
    parser.add_argument('--layer', type=int, default=None)
    parser.add_argument('--min-co', type=int, default=4)
    args = parser.parse_args(argv)
    if not args.tiny_fixture:
        raise SystemExit('Senza --tiny-fixture serve job_main (HF) o un modello locale: vedi il report.')
    model = tiny_fixture(seed=args.fixture_seed)
    ids = sample_ids(args.ids_seed)
    full_experiment(model, {'dev': ids}, args.out, layer_pos=args.layer, steps=args.steps,
                    seed=args.fixture_seed, min_co=args.min_co)


if __name__ == '__main__':
    main()
