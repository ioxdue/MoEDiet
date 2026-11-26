"""Valutatore del corpus capabilities-v1 per originale e candidati.

Misura il SUCCESSO VERIFICATO sui compiti (non la KL: quella resta alla
pipeline MoEDiet). Originale e ogni candidato vengono misurati nelle stesse
condizioni:

  A  tutti i dati necessari nel prompt;
  B  documenti pertinenti forniti direttamente;
  C  recupero via retriever scaffold sul document store versionato
     (corpora/capabilities-v1/docs.jsonl). Il recupero e' una funzione
     dell'applicazione, qui uno scaffold deterministico a sovrapposizione
     di token; la decisione di cercare resta del modello (riga SEARCH:).
     Il recupero e la risposta sono punteggiati separatamente.

Unita' di osservazione: il PROBLEMA (non il token). Generazione greedy.
I fallimenti di formato sono riportati distintamente dai fallimenti di
contenuto. Niente autovalutazione LLM: solo verifiers.py.

Uso:
  python capability_eval.py --model allenai/OLMoE-1B-7B-0125-Instruct \
      --split development --out runs/capability-baseline-olmoe.json
  # sottoinsieme / ripresa:
  python capability_eval.py --model ... --split development \
      --ids rules-development-derivable_item0 --out partial.json --append
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORPUS = HERE / "corpora" / "capabilities-v1"
sys.path.insert(0, str(CORPUS))
import verifiers  # noqa: E402


def load_problems(split):
    path = CORPUS / f"{split}.jsonl"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_docs():
    path = CORPUS / "docs.jsonl"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def retrieve(query, docs, k=3):
    """Retriever scaffold: conteggio token in comune (minuscolo), tie-break per id."""
    q = set(query.lower().split())
    scored = sorted(((len(q & set(d["text"].lower().split())), d["id"], d) for d in docs),
                    key=lambda t: (-t[0], t[1]))
    return [d for _, _, d in scored[:k]]


def corpus_manifest():
    path = CORPUS / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, cwd=HERE, check=True).stdout.strip()
    except Exception:
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--split", default="development",
                        choices=["calibration", "development", "audit"])
    parser.add_argument("--ids", nargs="*", default=None, help="solo questi problemi")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--append", action="store_true",
                        help="unisci al report esistente (per esecuzioni a chunk)")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--mask", default=None,
                        help="mask.json MoEDiet: valuta la variante mascherata "
                             "(hook sull'originale), non un checkpoint fisico")
    args = parser.parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    mask_rows = None
    if args.mask:
        sys.path.insert(0, str(HERE))
        mask_doc = json.loads(Path(args.mask).read_text(encoding="utf-8"))
        if mask_doc.get("format") != "moediet.mask.v2":
            raise SystemExit("mask: formato non riconosciuto")
        mask_rows = [list(map(int, layer)) for layer in mask_doc["expert_mask"]]
        src = mask_doc["source"]["id"]
        if args.model != src:
            print(f"[mask] --model={args.model} ignorato: la maschera vale per {src}", flush=True)
        args.model = src

    problems = load_problems(args.split)
    if args.ids:
        wanted = set(args.ids)
        problems = [p for p in problems if p["id"] in wanted]
        missing = wanted - {p["id"] for p in problems}
        if missing:
            raise SystemExit(f"ID non trovati nello split {args.split}: {sorted(missing)}")
    docs = load_docs()

    dtype = getattr(torch, args.dtype)
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision,
                                                 torch_dtype=dtype)
    model.eval()

    def generate(prompt, max_new):
        inputs = tok(prompt, return_tensors="pt")
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False,
                                 num_beams=1, pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return text, int(out.shape[1] - inputs["input_ids"].shape[1])

    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    if mask_rows is not None:
        from routing import masked
        _mask_ctx = masked(model, mask_rows)
        _mask_ctx.__enter__()  # hook attivi per tutta la valutazione; rimossi a fine

    results = {}
    for p in problems:
        t0 = time.time()
        record = {"id": p["id"], "family": p["family"], "capabilities": p["capabilities"],
                  "condition": p["condition"], "split": p["split"]}
        prompt = p["prompt"]
        retrieval = None
        completion, ntok = generate(prompt, args.max_new_tokens)
        if p["condition"] == "C":
            search_line = next((l.split("SEARCH:", 1)[1].strip()
                                for l in completion.splitlines() if l.strip().startswith("SEARCH:")),
                               None)
            got_docs = []
            if search_line is not None:
                got_docs = retrieve(search_line, docs)
                doc_block = "\n\n".join(f"[{d['id']}] (author: {d['author']}, date: {d['date']}) "
                                        f"{d['text']}" for d in got_docs)
                prompt2 = (prompt + "\n\nAssistant: SEARCH: " + search_line +
                           "\n\nRetrieved documents:\n" + doc_block +
                           "\n\nNow answer the original question.")
                completion2, ntok2 = generate(prompt2, args.max_new_tokens)
                completion = completion + "\n[retrieval]\n" + completion2
                ntok += ntok2
            retrieval = {"searched": search_line is not None, "query": search_line,
                         "returned_docs": [d["id"] for d in got_docs],
                         "gold_docs": p["meta"].get("gold_docs", []),
                         "gold_retrieved": bool(set(p["meta"].get("gold_docs", []))
                                                & {d["id"] for d in got_docs})}
        res = verifiers.verify(p, completion)
        record.update({
            "passed": res["passed"], "detail": res["detail"],
            "format_failure": isinstance(res["detail"], str) and res["detail"].startswith("format_failure"),
            "completion": completion, "tokens_generated": ntok,
            "seconds": round(time.time() - t0, 2),
            "retrieval": retrieval,
        })
        results[p["id"]] = record
        print(f"[{p['id']}] passed={res['passed']} fmt_fail={record['format_failure']} "
              f"tok={ntok} s={record['seconds']}", flush=True)

    if mask_rows is not None:
        _mask_ctx.__exit__(None, None, None)

    report = {"model": args.model, "revision": args.revision, "dtype": args.dtype,
              "mask": args.mask,
              "mask_sha256": hashlib.sha256(Path(args.mask).read_bytes()).hexdigest()
                             if args.mask else None,
              "split": args.split, "max_new_tokens": args.max_new_tokens,
              "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "git_head": git_head(), "corpus_manifest": corpus_manifest(),
              "note": ("successo verificato per PROBLEMA; format_failure riportato a parte; "
                       "retriever scaffold deterministico per la condizione C"),
              "results": results}
    if args.append and args.out.exists():
        old = json.loads(args.out.read_text(encoding="utf-8"))
        if old.get("model") != report["model"] or old.get("split") != report["split"] \
                or old.get("mask") != report["mask"]:
            raise SystemExit("append: modello/split/maschera del report esistente non coincidono")
        old["results"].update(results)
        old["date_utc"] = report["date_utc"]
        report = old
    # aggregati: per capability e per family; conteggio format_failure separato
    agg = {}
    for r in report["results"].values():
        keys = [("family", r["family"])] + [("capability", c) for c in r["capabilities"]]
        for kind, key in keys:
            a = agg.setdefault(f"{kind}:{key}", {"n": 0, "passed": 0, "format_failures": 0})
            a["n"] += 1
            a["passed"] += int(r["passed"])
            a["format_failures"] += int(r["format_failure"])
    report["aggregates"] = agg
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    n = len(report["results"])
    ok = sum(1 for r in report["results"].values() if r["passed"])
    ff = sum(1 for r in report["results"].values() if r["format_failure"])
    print(f"Report: {args.out} | {ok}/{n} passati, {ff} format failure")


if __name__ == "__main__":
    main()
