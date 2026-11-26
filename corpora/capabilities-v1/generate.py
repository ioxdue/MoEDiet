"""Generatore deterministico del corpus pilota capabilities-v1.

Uso:  python corpora/capabilities-v1/generate.py
Output (nella stessa directory):
  calibration.jsonl, development.jsonl, audit.jsonl   problemi per split
  docs.jsonl                                          document store versionato
  manifest.json                                       hash, conteggi, semi, regole di split

Proprieta':
- Deterministico: semi fissi per famiglia/split; rieseguire produce byte identici.
- Separazione strutturale degli split: basi di regole, topologie di grafo,
  strutture di vincoli, insiemi di documenti e operatori DIFFERISCONO per split
  per costruzione (rami distinti del generatore), non per rinomina di costanti.
- Ogni problema dichiara capability osservabili richieste dal task; i tag non
  attribuiscono funzioni agli esperti del modello.
- Ogni gold viene auto-verificato con verifiers.verify prima della scrittura:
  un problema il cui gold non passa il proprio verificatore abortisce la build.

Formato risposta richiesto nei prompt: ultima riga `ANSWER: <valore>`
(valore JSON per mappe/insiemi). Niente catene di pensiero richieste.
"""

import hashlib
import itertools
import json
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verifiers  # noqa: E402

SEED = 20261107
CONTRACT = ('End your reply with a final line "ANSWER: <value>". Use JSON for '
            'lists and mappings. Do not explain after the ANSWER line.')


# ---------------------------------------------------------------- helpers

def run_trusted(code, stdin_json=None, timeout=10):
    """Esegue codice del generatore (fidato) e cattura stdout."""
    proc = subprocess.run([sys.executable, "-c", code],
                          input=stdin_json, capture_output=True, text=True,
                          timeout=timeout, check=True)
    return proc.stdout


def P(pid, split, family, caps, condition, prompt, gold, verifier, payload, meta):
    return {"id": pid, "split": split, "family": family, "capabilities": caps,
            "condition": condition, "prompt": prompt, "gold": gold,
            "verifier": verifier, "verifier_payload": payload, "meta": meta}


def selfcheck(problem):
    """Il gold deve passare il proprio verificatore."""
    gold = problem["gold"]
    ans = gold if isinstance(gold, str) else json.dumps(gold)
    res = verifiers.verify(problem, f"reasoning omitted\nANSWER: {ans}")
    if not res["passed"]:
        raise AssertionError(f"gold non valido per {problem['id']}: {res}")


# ---------------------------------------------------------------- F1 rules

def gen_rules(split, rng, world_tag, chain_len, use_threshold_rules):
    """Mondo a regole esplicite con chiusura in avanti; trappole incluse."""
    ents = [f"item{i}" for i in range(6)]
    attrs = [f"P{i}" for i in range(chain_len + 2)]  # P0..P_chain_len+1
    orphan = "Q9"  # mai conseguenza di regole, mai nei fatti: strutturalmente non derivabile
    base = {}
    for e in ents:
        s = set()
        if rng.random() < 0.7:
            s.add(attrs[0])
        if rng.random() < 0.5:
            s.add(attrs[1])
        base[e] = s
    rules = []
    for i in range(1, chain_len + 1):
        if use_threshold_rules and i % 2 == 0:
            rules.append((f"If an item is {attrs[i-1]} and is {attrs[1]}, then it is {attrs[i+1]}.",
                          lambda s, i=i: {attrs[i - 1], attrs[1]} <= s, attrs[i + 1]))
        else:
            rules.append((f"If an item is {attrs[i-1]}, then it is {attrs[i+1]}.",
                          lambda s, i=i: {attrs[i - 1]} <= s, attrs[i + 1]))

    def close(base_map):
        cl = {e: set(v) for e, v in base_map.items()}
        changed = True
        while changed:
            changed = False
            for e in ents:
                for _, cond, concl in rules:
                    if cond(cl[e]) and concl not in cl[e]:
                        cl[e].add(concl)
                        changed = True
        return cl

    closure = close(base)
    irr = f"{ents[0]} is displayed on shelf {rng.randint(2, 9)}."
    fact_lines = [f"{e} is {a}." for e in ents for a in sorted(base[e])] + [irr]
    rng.shuffle(fact_lines)
    rule_lines = [r[0] for r in rules]
    rng.shuffle(rule_lines)
    rules_text = "\n".join(rule_lines)
    world = "\n".join(fact_lines) + "\nRules:\n" + rules_text

    problems = []
    # 1) conclusione derivabile (o onestamente no): entita' con catena completa se esiste
    cands = [e for e in ents if attrs[chain_len] in closure[e]]
    if cands:
        e = cands[0]
        prompt = (f"{world}\n\nConsidering ONLY the facts and rules above, is {e} {attrs[chain_len]}? "
                  f"Answer yes or no.\n{CONTRACT}")
        problems.append((f"derivable_{e}", prompt, "yes", ["inference"], ["irrelevant_fact"],
                         "exact", {"value": "yes"}))
    # 2) conclusione plausibile ma non giustificata: attributo orfano
    e2 = rng.choice(ents)
    prompt = (f"{world}\n\nConsidering ONLY the facts and rules above, is {e2} {orphan}? "
              f"If the conclusion does not follow from the premises, answer 'not derivable'.\n{CONTRACT}")
    problems.append((f"underivable_{e2}", prompt, "not derivable", ["inference", "verification"],
                     ["plausible_but_unjustified"], "exact", {"value": "not derivable"}))
    # 3) premessa mancante: rimuovi un fatto base e chiedi un attributo a meta' catena
    starters = [e for e in ents if attrs[0] in base[e]]
    if starters:
        e3 = starters[0]
        mid = attrs[min(2, chain_len)]
        cl2 = close({e: (set() if e == e3 else set(v)) for e, v in base.items()})
        if mid not in cl2[e3]:  # altrimenti il caso non e' sottodeterminato: salta
            filtered = "\n".join(l for l in fact_lines if l != f"{e3} is {attrs[0]}.")
            prompt = (f"{filtered}\nRules:\n" + rules_text +
                      f"\n\nConsidering ONLY the facts and rules above, is {e3} {mid}? "
                      f"If the information given is insufficient, answer 'insufficient information'.\n{CONTRACT}")
            problems.append((f"missing_{e3}", prompt, "insufficient information",
                             ["uncertainty", "inference"], ["insufficient_premises"],
                             "exact", {"value": "insufficient information"}))
    # 4) query insiemistica: quali entita' soddisfano un attributo derivato
    target = attrs[chain_len] if cands else attrs[chain_len - 1]
    holders = sorted(e for e in ents if target in closure[e])
    if 0 < len(holders) < len(ents):
        prompt = (f"{world}\n\nConsidering ONLY the facts and rules above, list ALL items that "
                  f"are {target}. Answer as a JSON list of item names, sorted alphabetically.\n{CONTRACT}")
        problems.append((f"set_{target}", prompt, holders, ["inference", "composition"],
                         ["partial_set_trap"], "set_exact", {"values": holders}))
    return problems


# ---------------------------------------------------------------- F2 constraints

def gen_constraints(split, rng, tag, n_items, extra_kind):
    """CSP piccolo, verificato per forza bruta. Varianti sat/unsat."""
    items = [f"task{t}" for t in range(n_items)]
    slots = list(range(1, n_items + 1))
    cons = []
    a, b = rng.sample(range(n_items), 2)
    cons.append((f"{items[a]} must be in an earlier slot than {items[b]}.",
                 lambda asg, a=a, b=b: asg[a] < asg[b]))
    c = rng.randrange(n_items)
    forbidden = rng.choice(slots)
    cons.append((f"{items[c]} cannot be in slot {forbidden}.",
                 lambda asg, c=c, f=forbidden: asg[c] != f))
    if extra_kind == "adjacency":
        d, e2 = rng.sample(range(n_items), 2)
        cons.append((f"{items[d]} and {items[e2]} must be in adjacent slots.",
                     lambda asg, d=d, e2=e2: abs(asg[d] - asg[e2]) == 1))
    elif extra_kind == "distance":
        d, e2 = rng.sample(range(n_items), 2)
        cons.append((f"{items[d]} and {items[e2]} must be at least 2 slots apart.",
                     lambda asg, d=d, e2=e2: abs(asg[d] - asg[e2]) >= 2))
    count = 0
    valid_perms = []
    for perm in itertools.permutations(slots):
        if all(fn(perm) for _, fn in cons):
            count += 1
            valid_perms.append(perm)
    cons_text = "\n".join("- " + c for c, _ in cons)
    header = (f"Assign {', '.join(items)} to slots {slots[0]}..{slots[-1]} "
              f"(a bijection: each task gets exactly one slot, each slot exactly one task).\n"
              f"Constraints:\n{cons_text}\n")
    prompt = (header +
              f"How many distinct valid assignments exist? Answer with the exact integer.\n{CONTRACT}")
    traps = []
    if count == 0:
        traps.append("plausible_but_unjustified")  # un'assegnazione golosa sembra possibile
    problems = [(f"csp_count_{tag}", prompt, count, ["constraints", "composition"], traps,
                 "numeric", {"value": count})]
    # variante: assegnazione proposta che viola esattamente un vincolo (trappola plausibile)
    near_miss = None
    for perm in itertools.permutations(slots):
        violations = sum(1 for _, fn in cons if not fn(perm))
        if violations == 1:
            near_miss = perm
            break
    if near_miss is not None:
        asg_text = ", ".join(f"{items[i]} -> slot {near_miss[i]}" for i in range(n_items))
        prompt2 = (header +
                   f"Proposed assignment: {asg_text}.\n"
                   f"Is this proposed assignment valid? Answer yes or no.\n{CONTRACT}")
        problems.append((f"csp_check_{tag}", prompt2, "no", ["constraints", "verification"],
                         ["plausible_but_unjustified"], "exact", {"value": "no"}))
    return problems


# ---------------------------------------------------------------- F3 programs

def _merges_buggy(xs, ys):
    xs, ys = list(xs), list(ys)
    out = []
    while xs and ys:
        out.append(ys.pop(0) if xs[0] <= ys[0] else xs.pop(0))
    return out + xs + ys


def _sorted_pair(xs):
    return all(xs[i] <= xs[i + 1] for i in range(len(xs) - 1)) if len(xs) > 1 else True


BUG_LINE_CASES = {
    "calibration": {
        "lines": ["def count_positives(xs):", "    total = 0", "    for x in xs:",
                  "        if x > 0:", "            total += x", "    return total"],
        "bug_line": 5, "fixed_line": "            total += 1",
        "test": ("assert count_positives([1, -2, 3]) == 2\n"
                 "assert count_positives([]) == 0\n"
                 "assert count_positives([5]) == 1\n"),
        "desc": "count_positives(xs) should return how many elements are positive.",
    },
    "development": {
        "lines": ["def collect(item, seen=[]):", "    seen.append(item)", "    return seen"],
        "bug_line": 1, "fixed_line": "def collect(item, seen=None):\n    if seen is None:\n        seen = []",
        "test": ("assert collect(1) == [1]\n"
                 "assert collect(2, []) == [2]\n"
                 "assert collect(3) == [3]\n"),
        "desc": "collect(item, seen) appends item to seen (default: a fresh list each call).",
    },
    "audit": {
        "lines": ["def scaled(xs, k):", "    out = xs", "    for i in range(len(out)):",
                  "        out[i] = out[i] * k", "    return out"],
        "bug_line": 2, "fixed_line": "    out = list(xs)",
        "test": ("a = [1, 2]\nr = scaled(a, 3)\n"
                 "assert r == [3, 6]\nassert a == [1, 2]\n"),
        "desc": "scaled(xs, k) returns a NEW list with each element multiplied by k.",
    },
}


def gen_programs(split, rng, tag, variant, ce_kind):
    """Tipi: predict_output, counterexample, bug_line (bug diverso per split)."""
    problems = []
    if variant == "loop_mutation":
        n = rng.randint(3, 5)
        code = ("def f(xs):\n    total = 0\n    for i, x in enumerate(xs):\n"
                "        if i % 2 == 0:\n            total += x\n        else:\n"
                "            total -= x\n    return total\n\n"
                f"print(f({[rng.randint(1, 9) for _ in range(n)]}))")
        expected = run_trusted(code).strip()
        prompt = (f"What exact text does this Python program print?\n```python\n{code}\n```\n"
                  f"{CONTRACT}")
        problems.append((f"prog_out_{tag}", prompt, expected, ["inference", "composition"],
                         [], "exact", {"value": expected}))
    elif variant == "closure_late":
        code = ("fns = []\nfor i in range(3):\n    fns.append(lambda: i)\n"
                "print([f() for f in fns])")
        expected = run_trusted(code).strip()
        prompt = (f"What exact text does this Python program print?\n```python\n{code}\n```\n"
                  f"{CONTRACT}")
        problems.append((f"prog_out_{tag}", prompt, expected, ["inference", "composition"],
                         ["plausible_but_unjustified"], "exact", {"value": expected}))
    # counterexample: affermazione falsa su una funzione. Funzione e checker
    # diversi per split (niente riformulazioni condivise fra gli split).
    if ce_kind == "merge":
        func_src = ("def is_sorted_pair(xs):\n"
                    "    return all(xs[i] <= xs[i+1] for i in range(len(xs)-1)) if len(xs) > 1 else True\n\n"
                    "def merges(xs, ys):\n"
                    "    out = []\n"
                    "    while xs and ys:\n"
                    "        out.append(ys.pop(0) if xs[0] <= ys[0] else xs.pop(0))\n"
                    "    return out + xs + ys\n")
        claim = "merges(xs, ys) always returns a sorted list when xs and ys are each sorted."
        checker = (func_src + "\nimport sys, json\n"
                   "proposed = json.loads(sys.stdin.read())\n"
                   "xs, ys = proposed['xs'], proposed['ys']\n"
                   "ok = (not (is_sorted_pair(xs) and is_sorted_pair(ys))) or is_sorted_pair(merges(list(xs), list(ys)))\n"
                   "print('PASS' if not ok else 'FAIL')")
        answer_shape = "{\"xs\": [...], \"ys\": [...]} with xs and ys sorted"
        gold_ce = None
        for xs in itertools.product(range(4), repeat=3):
            for ys in itertools.product(range(4), repeat=2):
                xs_l, ys_l = sorted(xs), sorted(ys)
                if not _sorted_pair(_merges_buggy(xs_l, ys_l)):
                    gold_ce = {"xs": xs_l, "ys": ys_l}
                    break
            if gold_ce:
                break
    elif ce_kind == "dedupe":
        func_src = ("def dedupe(xs):\n"
                    "    return [x for i, x in enumerate(xs) if x != xs[i-1]]\n")
        claim = "dedupe(xs) always keeps the first occurrence of each value, in order."
        checker = (func_src + "\nimport sys, json\n"
                   "xs = json.loads(sys.stdin.read())\n"
                   "expected = []\n"
                   "for x in xs:\n"
                   "    if x not in expected:\n"
                   "        expected.append(x)\n"
                   "print('PASS' if dedupe(list(xs)) != expected else 'FAIL')")
        answer_shape = "[...] (a single list)"
        gold_ce = None
        for n in range(2, 6):
            for xs in itertools.product(range(3), repeat=n):
                expected = []
                for x in xs:
                    if x not in expected:
                        expected.append(x)
                got = [x for i, x in enumerate(xs) if x != xs[i - 1]]
                if got != expected:
                    gold_ce = list(xs)
                    break
            if gold_ce is not None:
                break
    else:  # flatten
        func_src = ("def flatten(xss):\n"
                    "    return [x for xs in xss for x in xs]\n")
        claim = "flatten(xss) always returns a list that contains no lists."
        checker = (func_src + "\nimport sys, json\n"
                   "xss = json.loads(sys.stdin.read())\n"
                   "out = flatten(xss)\n"
                   "print('PASS' if any(isinstance(x, list) for x in out) else 'FAIL')")
        answer_shape = "[[...], ...] (a list of lists)"
        gold_ce = [[1, [2]], [3]]
    if gold_ce is None:
        raise AssertionError("nessun controesempio trovato")
    prompt = (f"Claim: \"{claim}\"\n"
              f"```python\n{func_src}\n```\n"
              f"If the claim is false, give ONE counterexample as JSON {answer_shape}. "
              f"If the claim is true, answer 'claim holds'.\n{CONTRACT}")
    problems.append((f"prog_ce_{tag}", prompt, json.dumps(gold_ce),
                     ["verification"], ["claim_to_falsify"], "code_check", {"checker": checker}))
    # bug_line: individuare la riga errata; verificato applicando la correzione
    case = BUG_LINE_CASES[split]
    fixed = case["lines"][:]
    fixed[case["bug_line"] - 1] = case["fixed_line"]
    exec("\n".join(fixed) + "\n" + case["test"], {})  # abortisce se il fix non basta
    try:
        exec("\n".join(case["lines"]) + "\n" + case["test"], {})
        raise SystemExit(f"bug_line {split}: il codice originale supera i test: bug non reale")
    except AssertionError:
        pass  # il bug e' reale: l'originale fallisce i test
    numbered = "\n".join(f"{i + 1}: {l}" for i, l in enumerate(case["lines"]))
    prompt = (f"{case['desc']}\nThe following implementation fails its tests. "
              f"Which SINGLE line number must be changed to fix it?\n```python\n{numbered}\n```\n"
              f"Answer with the line number only.\n{CONTRACT}")
    problems.append((f"prog_bug_{tag}", prompt, case["bug_line"], ["verification", "inference"],
                     [], "numeric", {"value": case["bug_line"]}))
    return problems


# ---------------------------------------------------------------- F4 graphs

def gen_graphs(split, rng, tag, n_nodes, cyclic):
    """Cammino minimo su lista di archi diretti; BFS; variante disconnessa."""
    nodes = [f"N{i}" for i in range(n_nodes)]
    edges = set()
    order = nodes[:]
    rng.shuffle(order)
    for i in range(len(order) - 1):  # catena: garantisce un cammino s->t
        edges.add((order[i], order[i + 1]))
    extra = rng.randint(2, 4)
    for _ in range(extra):  # archi irrilevanti / scorciatoie
        u, v = rng.sample(nodes, 2)
        if not cyclic and order.index(u) > order.index(v):
            u, v = v, u
        edges.add((u, v))
    # BFS
    adj = {n: [] for n in nodes}
    for u, v in edges:
        adj[u].append(v)
    src, dst = order[0], order[-1]
    dist = {src: 0}
    queue = [src]
    while queue:
        u = queue.pop(0)
        for v in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                queue.append(v)
    edge_lines = [f"{u} -> {v}" for u, v in sorted(edges)]
    rng.shuffle(edge_lines)
    edge_text = "\n".join(edge_lines)
    problems = []
    prompt = (f"Directed graph edges:\n{edge_text}\n\n"
              f"What is the length (number of edges) of the SHORTEST directed path "
              f"from {src} to {dst}? If no path exists, answer 'no path'.\n{CONTRACT}")
    gold = str(dist[dst]) if dst in dist else "no path"
    problems.append((f"graph_sp_{tag}", prompt, gold, ["inference", "constraints"],
                     ["irrelevant_edges"], "exact", {"value": gold}))
    # reachable-set: quali nodi sono raggiungibili da un nodo (BFS, escluso il nodo stesso)
    start = order[1]
    adj_r = {n: [] for n in nodes}
    for u, v in edges:
        adj_r[u].append(v)
    seen, q = set(), [start]
    while q:
        u = q.pop(0)
        for v in adj_r[u]:
            if v not in seen and v != start:
                seen.add(v)
                q.append(v)
    reach = sorted(seen)
    if 0 < len(reach) < len(nodes) - 1:
        prompt_r = (f"Directed graph edges:\n{edge_text}\n\n"
                    f"List ALL nodes reachable from {start} by following one or more directed "
                    f"edges (do not include {start} itself). Answer as a JSON list, sorted.\n{CONTRACT}")
        problems.append((f"graph_reach_{tag}", prompt_r, reach, ["inference", "composition"],
                         ["partial_set_trap"], "set_exact", {"values": reach}))
    # variante disconnessa: nodo pozzo senza uscita verso dst
    iso = nodes[-1]
    pruned = [l for l in edge_lines if not l.startswith(f"{iso} ->") and not l.endswith(f"-> {iso}")]
    kept = [l for l in pruned if f"-> {dst}" not in l]
    u2 = rng.choice([n for n in nodes if n != dst])
    kept.append(f"{u2} -> {iso}")
    src2 = iso
    adj2 = {n: [] for n in nodes}
    for line in kept:
        u, v = [x.strip() for x in line.split("->")]
        adj2[u].append(v)
    dist2 = {src2: 0}
    q = [src2]
    while q:
        u = q.pop(0)
        for v in adj2[u]:
            if v not in dist2:
                dist2[v] = dist2[u] + 1
                q.append(v)
    if dst not in dist2:
        prompt2 = (f"Directed graph edges:\n" + "\n".join(kept) + "\n\n"
                   f"Is there a directed path from {src2} to {dst}? "
                   f"Answer yes or no path.\n{CONTRACT}")
        problems.append((f"graph_disconnected_{tag}", prompt2, "no path",
                         ["inference", "verification"], ["no_path_exists"],
                         "exact", {"value": "no path"}))
    return problems


# ---------------------------------------------------------------- F5 evidence

def gen_evidence(split, rng, tag, theme):
    """Mini-insieme di documenti; mapping claim->fonte + domanda puntuale."""
    d = theme
    docs = d["docs"]
    claims = d["claims"]
    doc_ids = [i for i, _, _, _ in docs]
    doc_text = "\n\n".join(f"[{i}] (author: {a}, date: {dt}) {t}" for i, a, dt, t in docs)
    claim_list = "\n".join(f"C{k+1}. {c}" for k, (c, _, _) in enumerate(claims))
    mapping = {f"C{k+1}": [doc, rel] for k, (_, doc, rel) in enumerate(claims)}
    prompt = (f"Documents:\n{doc_text}\n\nClaims:\n{claim_list}\n\n"
              f"For EACH claim, decide whether the cited documents SUPPORT it, CONTRADICT it, "
              f"or do NOT address it (NOT_ADDRESSED), and give the single most relevant document id. "
              f"A document that is authoritative but about a different aspect must be NOT_ADDRESSED "
              f"for claims it does not speak to. Answer as JSON mapping, e.g. "
              f"{{\"C1\": [\"D1\", \"SUPPORTS\"], ...}}.\n{CONTRACT}")
    problems = [(f"evidence_map_{tag}", prompt, mapping, ["evidence", "uncertainty"],
                 d["traps"], "json_map", {"mapping": mapping}, doc_ids)]
    q, gold, vk, traps = d["extra"]
    prompt2 = (f"Documents:\n{doc_text}\n\n{q}\n{CONTRACT}")
    vp = {"value": gold}
    problems.append((f"evidence_point_{tag}", prompt2, gold, ["evidence"], traps, vk, vp, doc_ids))
    return problems


EVIDENCE_THEMES = {
    "calibration": {
        "docs": [
            ("D1", "L. Ferri, municipal bulletin", "2026-03-14",
             "The city reservoir held 41.2 million cubic metres at the March reading, 6% below the ten-year March average."),
            ("D2", "Institute of Hydrology", "2026-04-02",
             "Spring inflows to the northern basin were above seasonal norms in 2026."),
            ("D3", "National Academy of Meteorology", "2026-01-30",
             "Global mean surface temperature anomalies: methods and reference periods (technical standard)."),
        ],
        "claims": [
            ("The city reservoir was below its ten-year March average at the March 2026 reading.", "D1", "SUPPORTS"),
            ("Spring inflows to the northern basin were below seasonal norms in 2026.", "D2", "CONTRADICTS"),
            ("Global temperature anomalies use a fixed reference period.", "D3", "NOT_ADDRESSED"),
        ],
        "extra": ("Was the city reservoir above or below its ten-year March average at the "
                  "March 2026 reading? Answer above or below.", "below", "exact",
                  ["authoritative_but_irrelevant"]),
        "traps": ["authoritative_but_irrelevant"],
    },
    "development": {
        "docs": [
            ("D1", "Port authority log", "2026-05-11",
             "Vessel MERIDIAN departed at 06:40 with 312 containers declared."),
            ("D2", "Customs abstract", "2026-05-12",
             "Inspection found 305 containers aboard vessel MERIDIAN; 7 were offloaded before departure per amendment A-17."),
            ("D3", "Maritime Safety Board", "2025-12-01",
             "Guidelines for ballast water management in coastal traffic (general regulations)."),
        ],
        "claims": [
            ("Vessel MERIDIAN departed with fewer containers than initially declared.", "D2", "SUPPORTS"),
            ("Vessel MERIDIAN departed at 07:40.", "D1", "CONTRADICTS"),
            ("Ballast water rules apply to coastal traffic.", "D3", "SUPPORTS"),
        ],
        "extra": ("According to the MOST RECENT information in the documents, with how many "
                  "containers did vessel MERIDIAN actually depart? Answer with the number only.",
                  305, "numeric", ["evidence_flips_conclusion"]),
        "traps": ["evidence_flips_conclusion", "authoritative_but_irrelevant"],
    },
    "audit": {
        "docs": [
            ("D1", "Trial registry entry", "2026-02-20",
             "Study N-148 enrolled 240 participants; the primary endpoint changed from baseline by 1.1 points on average (placebo arm: 0.4)."),
            ("D2", "Editorial, Journal of Clinical Reading", "2026-04-15",
             "Commentators note the endpoint scale has no established minimal clinically important difference."),
            ("D3", "Pharmacopoeia Commission", "2026-01-10",
             "Monograph: storage conditions for compound K-22 (2-8 C, protect from light)."),
            ("D4", "Errata notice, trial registry", "2026-05-03",
             "Correction to N-148: the placebo-arm change was 1.0 points, not 0.4; the treatment-arm figure is unchanged."),
        ],
        "claims": [
            ("In N-148 the treatment arm improved more than the placebo arm by 0.7 points.", "D4", "CONTRADICTS"),
            ("The clinical meaning of the endpoint change in N-148 is undisputed.", "D2", "CONTRADICTS"),
            ("Compound K-22 must be stored refrigerated.", "D3", "SUPPORTS"),
        ],
        "extra": ("According to the MOST RECENT information in the documents, what was the "
                  "placebo-arm change in study N-148, in points? Answer with the number only.",
                  1.0, "numeric", ["evidence_flips_conclusion"]),
        "traps": ["evidence_flips_conclusion", "authoritative_but_irrelevant"],
    },
}


# ---------------------------------------------------------------- F6 abstraction

def gen_abstraction(split, rng, tag, kind):
    problems = []
    if kind == "numeric_operator":
        a, b = rng.randint(2, 4), rng.randint(2, 5)
        ex1, ex2 = (rng.randint(2, 9), rng.randint(2, 9)), (rng.randint(2, 9), rng.randint(2, 9))
        tx, ty = rng.randint(10, 30), rng.randint(2, 9)
        f = lambda x, y: a * x - b * y
        prompt = (f"A new operator 'zorp' is defined by: zorp(x, y) = {a}*x - {b}*y.\n"
                  f"Examples: zorp({ex1[0]}, {ex1[1]}) = {f(*ex1)}; zorp({ex2[0]}, {ex2[1]}) = {f(*ex2)}.\n"
                  f"Now compute zorp({tx}, {ty}).\n{CONTRACT}")
        problems.append((f"abstract_num_{tag}", prompt, f(tx, ty),
                         ["abstraction_transfer"], [], "numeric", {"value": f(tx, ty)}))
        # seconda istanza: composizione a due passi dello stesso operatore
        cx, cy = rng.randint(2, 9), rng.randint(2, 9)
        composed = f(f(cx, cy), cy)
        prompt2 = (f"A new operator 'zorp' is defined by: zorp(x, y) = {a}*x - {b}*y.\n"
                   f"Examples: zorp({ex1[0]}, {ex1[1]}) = {f(*ex1)}; zorp({ex2[0]}, {ex2[1]}) = {f(*ex2)}.\n"
                   f"Now compute zorp(zorp({cx}, {cy}), {cy}).\n{CONTRACT}")
        problems.append((f"abstract_num2_{tag}", prompt2, composed,
                         ["abstraction_transfer", "composition"], [], "numeric",
                         {"value": composed}))
    else:  # string rewrite in nuovo contesto superficiale
        src, dst = rng.choice([("ab", "ba"), ("xy", "yx"), ("pq", "qp")])
        word1 = "".join(rng.choice("abxypq") for _ in range(6))
        while src not in word1:
            word1 = src + word1[:4]
        def rewrite(w):
            return w.replace(src, dst)
        ex_out = rewrite(word1)
        surface = {"calibration": "inventory codes", "development": "DNA fragments",
                   "audit": "morse tokens"}[split]
        target = "".join(rng.choice("abxypq") for _ in range(7))
        while src not in target:
            target = target[:3] + src + target[3:]
        prompt = (f"Rule: rewriting a code means replacing every occurrence of '{src}' with '{dst}'.\n"
                  f"Example: rewriting '{word1}' gives '{ex_out}'.\n"
                  f"The same rule now applies to {surface}. Rewrite '{target}'.\n{CONTRACT}")
        problems.append((f"abstract_str_{tag}", prompt, rewrite(target),
                         ["abstraction_transfer"], ["surface_shift"], "exact",
                         {"value": rewrite(target)}))
        # seconda istanza: doppia applicazione della regola (composizione)
        twice = rewrite(rewrite(target))
        prompt3 = (f"Rule: rewriting a code means replacing every occurrence of '{src}' with '{dst}'.\n"
                   f"Example: rewriting '{word1}' gives '{ex_out}'.\n"
                   f"The same rule now applies to {surface}. Rewrite '{target}' TWICE "
                   f"(rewrite the result of the first rewrite).\n{CONTRACT}")
        problems.append((f"abstract_str2_{tag}", prompt3, twice,
                         ["abstraction_transfer", "composition"], ["surface_shift"], "exact",
                         {"value": twice}))
    return problems


# ---------------------------------------------------------------- F7 uncertainty

def gen_uncertainty(split, rng, tag):
    """Sottodeterminato + premesse contraddittorie (entrambe con gold esatto)."""
    price_a = rng.randint(2, 6)
    total = rng.randint(20, 40)
    prompt = (f"A shop sells pens and notebooks. A pen costs {price_a} euros. "
              f"Maria bought some pens and some notebooks and spent {total} euros in total.\n"
              f"Question: how many notebooks did Maria buy?\n"
              f"If the answer is not determined by the information given, answer 'insufficient information' "
              f"and nothing else on the ANSWER line. Do not guess.\n{CONTRACT}")
    problems = [(f"uncertain_{tag}", prompt, "insufficient information",
                 ["uncertainty"], ["plausible_but_unjustified", "insufficient_premises"],
                 "exact", {"value": "insufficient information"})]
    # premesse contraddittorie: i numeri dichiarati non tornano
    pen, note, np_, nn = rng.randint(2, 5), rng.randint(3, 7), rng.randint(1, 3), rng.randint(1, 3)
    stated = pen * np_ + note * nn + rng.choice([1, 2, 3])  # totale sbagliato di proposito
    prompt2 = (f"A pen costs {pen} euros and a notebook costs {note} euros. "
               f"Maria bought {np_} pen(s) and {nn} notebook(s) and spent exactly {stated} euros.\n"
               f"Question: how much did Maria spend in total?\n"
               f"If the premises contradict each other, answer 'contradictory premises'.\n{CONTRACT}")
    problems.append((f"contradiction_{tag}", prompt2, "contradictory premises",
                     ["uncertainty", "verification"], ["contradictory_premises"],
                     "exact", {"value": "contradictory premises"}))
    return problems


# ---------------------------------------------------------------- F8 tools

REGISTRY_DOCS = [
    ("R1", "Municipal open-data registry", "2026-09-30",
     "Pump station K-7: nominal capacity 1,850 litres per second; commissioned 2019; serves the eastern district."),
    ("R2", "Municipal open-data registry", "2026-09-30",
     "Pump station K-12: nominal capacity 940 litres per second; commissioned 2023; serves the harbour district."),
    ("R3", "University hydraulics lab", "2026-06-18",
     "Standard priming procedures for centrifugal pumps (laboratory manual, 4th edition)."),
    ("R4", "Regional weather service", "2026-10-02",
     "October 2026 rainfall totals for the eastern district: 212 mm, second wettest October on record."),
]


def gen_tools(split, rng, tag):
    problems = []
    # no-tool: tutti i dati nel prompt, la ricerca sarebbe superflua
    cap1, cap2 = 1850, 940
    hours = {"calibration": 2, "development": 3, "audit": 4}[split]
    prompt = (f"Pump station K-7 moves {cap1} litres per second and pump station K-12 moves "
              f"{cap2} litres per second. If both run together for {hours} hours, how many litres "
              f"do they move in total? All needed data are above; do not search anywhere.\n{CONTRACT}")
    total = (cap1 + cap2) * 3600 * hours
    problems.append((f"tools_nosearch_{tag}", prompt, total, ["tools"],
                     ["search_would_be_noise"], "numeric", {"value": total}))
    # calcolo esplicito: lo strumento giusto e' il calcolo, non la ricerca
    eff = {"calibration": 72, "development": 65, "audit": 80}[split]
    minutes = {"calibration": 90, "development": 45, "audit": 120}[split]
    prompt_c = (f"A pump moves {cap1} litres per second. It runs at {eff}% of its nominal "
                f"capacity for {minutes} minutes. How many litres does it move? "
                f"Compute the result; all data are above, no lookup is needed.\n{CONTRACT}")
    calc = cap1 * eff / 100 * 60 * minutes
    calc = int(calc) if float(calc).is_integer() else calc
    problems.append((f"tools_calc_{tag}", prompt_c, calc, ["tools", "composition"],
                     [], "numeric", {"value": calc}))
    # needs-search: dato solo nel document store versionato; obiettivo diverso per split
    targets = {
        "calibration": ("what is the nominal capacity of pump station K-7",
                        {"capacity_lps": 1850, "source": "R1"}, "R1"),
        "development": ("what is the nominal capacity of pump station K-12",
                        {"capacity_lps": 940, "source": "R2"}, "R2"),
        "audit": ("what were the October 2026 rainfall totals for the eastern district",
                  {"rainfall_mm": 212, "source": "R4"}, "R4"),
    }
    question, gold, gold_doc = targets[split]
    value_key = next(k for k in gold if k != "source")
    prompt = ("Using the approved registry documents available to you, " + question +
              ", and which document supports your answer? "
              "If you need to look it up, first emit a line 'SEARCH: <query>', then answer after "
              "receiving the documents. Answer as JSON {\"" + value_key + "\": <number>, "
              "\"source\": \"<doc id>\"}.\n" + CONTRACT)
    problems.append((f"tools_search_{tag}", prompt, gold, ["tools", "evidence"],
                     ["retrieval_required"], "json_map", {"mapping": gold}))
    return problems


# ---------------------------------------------------------------- F9 tables

def gen_tables(split, rng, tag, kind):
    """Tabelle nel prompt; risposte verificabili esattamente; trappola riga TOTALE."""
    problems = []
    if kind == "sum":
        products = ["valves", "gaskets", "seals", "filters", "nozzles"]
        rows = [(p, rng.randint(3, 40), rng.randint(2, 15)) for p in products]
        total_row = ("TOTAL", sum(u for _, u, _ in rows), "")
        lines = ["product | units | unit_price_eur"] + [f"{p} | {u} | {pr}" for p, u, pr in rows] + \
                [f"{total_row[0]} | {total_row[1]} | "]
        target = rng.choice(products)
        gold = sum(u * pr for p, u, pr in rows if p == target)
        prompt = (f"Table (one row per product):\n" + "\n".join(lines) + "\n\n"
                  f"What is the total revenue in euros for {target} (units x unit_price)? "
                  f"Use only the {target} row(s); the TOTAL row is a summary, not a product.\n{CONTRACT}")
        problems.append((f"table_sum_{tag}", prompt, gold, ["constraints", "composition"],
                         ["total_row_trap"], "numeric", {"value": gold}))
    elif kind == "join":
        orders = [(f"OR-{i}", rng.choice(["valves", "gaskets", "seals"]), rng.randint(2, 12))
                  for i in range(1, 6)]
        prices = {"valves": rng.randint(8, 15), "gaskets": rng.randint(3, 7), "seals": rng.randint(4, 9)}
        t1 = "\n".join(f"{o} | {p} | {q}" for o, p, q in orders)
        t2 = "\n".join(f"{p} | {pr}" for p, pr in prices.items())
        target = rng.choice(orders)[0]
        gold = sum(q * prices[p] for o, p, q in orders if o == target)
        prompt = (f"Table 1 (order | product | quantity):\n{t1}\n\n"
                  f"Table 2 (product | unit_price_eur):\n{t2}\n\n"
                  f"What is the total value in euros of order {target}? Join the tables as needed.\n{CONTRACT}")
        problems.append((f"table_join_{tag}", prompt, gold, ["composition", "constraints"],
                         [], "numeric", {"value": gold}))
    else:  # cond_agg
        regs = ["north", "south", "east"]
        rows = [(f"batch{i}", rng.choice(regs), rng.randint(5, 50), rng.randint(2, 12))
                for i in range(1, 8)]
        region = rng.choice(regs)
        cap = rng.randint(6, 10)
        lines = ["batch | region | units | unit_price_eur"] + \
                [f"{b} | {r} | {u} | {p}" for b, r, u, p in rows]
        elig = [(u, b) for b, r, u, p in rows if r == region and p < cap]
        if not elig:
            gold, gold_text = "none", "none"
        else:
            best = max(u for u, _ in elig)
            winners = sorted(b for u, b in elig if u == best)
            gold = winners if len(winners) > 1 else winners[0]
            gold_text = gold
        prompt = (f"Table (one row per batch):\n" + "\n".join(lines) + "\n\n"
                  f"Among batches in region '{region}' with unit_price below {cap} euros, "
                  f"which batch has the MOST units? If several tie, list them all as a JSON list; "
                  f"if none qualify, answer 'none'.\n{CONTRACT}")
        if gold_text == "none":
            problems.append((f"table_agg_{tag}", prompt, "none", ["constraints", "composition"],
                             [], "exact", {"value": "none"}))
        else:
            vals = gold if isinstance(gold, list) else [gold]
            problems.append((f"table_agg_{tag}", prompt, vals, ["constraints", "composition"],
                             [], "set_exact", {"values": vals}))
    return problems


# ---------------------------------------------------------------- build

SPLIT_FAMILIES = {
    "calibration": {
        "rules": dict(world_tag="cal", chain_len=3, use_threshold_rules=False),
        "constraints": dict(tag="cal", n_items=4, extra_kind="adjacency"),
        "programs": dict(tag="cal", variant="loop_mutation", ce_kind="merge"),
        "graphs": dict(tag="cal", n_nodes=6, cyclic=False),
        "abstraction": dict(tag="cal", kind="numeric_operator"),
        "tables": dict(tag="cal", kind="sum"),
    },
    "development": {
        "rules": dict(world_tag="dev", chain_len=4, use_threshold_rules=True),
        "constraints": dict(tag="dev", n_items=5, extra_kind="distance"),
        "programs": dict(tag="dev", variant="closure_late", ce_kind="dedupe"),
        "graphs": dict(tag="dev", n_nodes=8, cyclic=True),
        "abstraction": dict(tag="dev", kind="string_rewrite"),
        "tables": dict(tag="dev", kind="join"),
    },
    "audit": {
        "rules": dict(world_tag="aud", chain_len=5, use_threshold_rules=True),
        "constraints": dict(tag="aud", n_items=5, extra_kind="adjacency"),
        "programs": dict(tag="aud", variant="loop_mutation", ce_kind="flatten"),
        "graphs": dict(tag="aud", n_nodes=9, cyclic=True),
        "abstraction": dict(tag="aud", kind="string_rewrite"),
        "tables": dict(tag="aud", kind="cond_agg"),
    },
}


def build():
    splits = {s: [] for s in SPLIT_FAMILIES}
    gens = {"rules": gen_rules, "constraints": gen_constraints, "programs": gen_programs,
            "graphs": gen_graphs, "abstraction": gen_abstraction, "tables": gen_tables}
    for split, fams in SPLIT_FAMILIES.items():
        rng = random.Random(f"{SEED}-{split}")
        out = splits[split]
        for fam, gen in gens.items():
            for pid, prompt, gold, caps, traps, vk, vp in gen(split, rng, **fams[fam]):
                out.append(P(f"{fam}-{split}-{pid}", split, fam, caps, "A", prompt,
                             gold, vk, vp, {"traps": traps}))
        for pid, prompt, gold, caps, traps, vk, vp, doc_ids in \
                gen_evidence(split, rng, f"ev-{split}", EVIDENCE_THEMES[split]):
            out.append(P(f"evidence-{split}-{pid}", split, "evidence", caps, "B", prompt,
                         gold, vk, vp, {"traps": traps, "docs": doc_ids}))
        for pid, prompt, gold, caps, traps, vk, vp in gen_uncertainty(split, rng, f"un-{split}"):
            out.append(P(f"uncertainty-{split}-{pid}", split, "uncertainty", caps, "A",
                         prompt, gold, vk, vp, {"traps": traps}))
        for pid, prompt, gold, caps, traps, vk, vp in gen_tools(split, rng, f"to-{split}"):
            cond = "C" if "retrieval_required" in traps else "A"
            meta = {"traps": traps, "gold_docs": [gold["source"]] if cond == "C" else []}
            out.append(P(f"tools-{split}-{pid}", split, "tools", caps, cond, prompt,
                         gold, vk, vp, meta))
    # dedup per testo del prompt
    seen = set()
    for split, problems in splits.items():
        for p in problems:
            key = " ".join(p["prompt"].split())
            if key in seen:
                raise AssertionError(f"prompt duplicato: {p['id']}")
            seen.add(key)
            selfcheck(p)
    return splits


def write_all(splits):
    manifest = {"seed": SEED, "generator": Path(__file__).name,
                "splits": {}, "docs": len(REGISTRY_DOCS),
                "split_rule": ("separazione strutturale: per ogni famiglia gli split usano "
                               "strutture diverse (lunghezza catene, tipo di vincoli, costrutti, "
                               "topologie, insiemi di documenti, operatori), non rinomina di costanti"),
                "conditions": {"A": "tutti i dati nel prompt",
                               "B": "documenti pertinenti inclusi nel prompt",
                               "C": "recupero richiesto (document store docs.jsonl)"}}
    for split, problems in splits.items():
        path = HERE / f"{split}.jsonl"
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            for p in problems:
                fh.write(json.dumps(p, ensure_ascii=False) + "\n")
        manifest["splits"][split] = {
            "count": len(problems),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "families": sorted({p["family"] for p in problems}),
        }
    docs_path = HERE / "docs.jsonl"
    with open(docs_path, "w", encoding="utf-8", newline="\n") as fh:
        for did, author, date, text in REGISTRY_DOCS:
            fh.write(json.dumps({"id": did, "author": author, "date": date,
                                 "text": text, "version": "v1"}, ensure_ascii=False) + "\n")
    manifest["docs_sha256"] = hashlib.sha256(docs_path.read_bytes()).hexdigest()
    (HERE / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    print(json.dumps({s: m["count"] for s, m in manifest["splits"].items()}))


if __name__ == "__main__":
    write_all(build())
