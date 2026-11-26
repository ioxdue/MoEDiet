"""Maschere profilate per la curva dose-risposta (solo misura, non certificazione).

Riusa la profilazione della pipeline MoEDiet (routing.profile, stesse sonde
built-in, stesso scoring) e il formato mask.v2, ma NON applica il gate KL:
i budget sotto soglia non sono candidati accettati — sono punti di misura
per trovare dove il corpus capabilities-v1 inizia a rilevare regressione.
Ogni maschera prodotta dichiara "measurement_only": true.

Uso:
  python profile_masks.py --tags python "c++" devops --lambda 0 \
      --budgets 56 48 32 --out runs/dose-masks
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

from adapters import adapter_for  # noqa: E402
from architecture import profile_hash  # noqa: E402
from moediet import FORMAT, load_model, load_tokenizer, resolve_source, verify_manifest  # noqa: E402
from probes import clean_tags, make_probes  # noqa: E402
from routing import profile, select_experts  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="allenai/OLMoE-1B-7B-0125-Instruct")
    parser.add_argument("--tags", nargs="+", required=True)
    parser.add_argument("--lambda", dest="penalty", type=float, default=0.0)
    parser.add_argument("--budgets", nargs="+", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    tags = clean_tags(args.tags)
    corpus = make_probes(tags, None)  # sonde built-in, come il build b62
    cfg, source = resolve_source(args.model, None, fingerprint=True,
                                 architecture_profile=None)
    adapter = adapter_for(cfg)
    native = adapter.topology(cfg)
    total = native["experts_per_layer"]
    tok = load_tokenizer(source)
    model = load_model(source, args.device, "auto", adapter.spec)
    dtype = str(model.get_input_embeddings().weight.dtype).split(".")[-1]

    print("Profilazione dei router (condivisa da tutti i budget)...", flush=True)
    score, tokens = profile(model, tok, corpus["profile"], tags, args.penalty)

    args.out.mkdir(parents=True, exist_ok=True)
    for budget in args.budgets:
        if not (native["experts_per_token"] <= budget <= total):
            raise SystemExit(f"Budget {budget} fuori da [{native['experts_per_token']}, {total}]")
        rows = select_experts(score, budget)
        manifest = {"format": FORMAT, "source": source, "routing": native,
                    "profile_dtype": dtype, "architecture": adapter.spec,
                    "architecture_sha256": profile_hash(adapter.spec),
                    "target_tags": tags, "retained_per_layer": budget,
                    "expert_mask": rows,
                    "measurement_only": True,
                    "note": ("Punto di misura della curva dose-risposta: nessun gate KL "
                             "applicato; non e' un candidato accettato dalla pipeline."),
                    "lambda": args.penalty,
                    "profile_tokens_per_layer_by_group": tokens}
        verify_manifest(manifest, model, source)
        path = args.out / f"mask-b{budget}.json"
        path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"mask {budget}/{total}: {path}", flush=True)


if __name__ == "__main__":
    main()
