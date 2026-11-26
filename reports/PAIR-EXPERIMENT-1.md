# Esperimento 1 — Condivisione di una coppia di esperti (qwen3_next)

Data: 2026-11-07. Autore: sessione sperimentale MoEDiet. Stato: **meccanica verificata, misura sul modello reale pronta ma bloccata (serve autorizzazione di spesa)**.

Domanda sperimentale: *la condivisione di una singola coppia di esperti preserva abbastanza bene il comportamento da giustificare ulteriore lavoro?*

---

## 1. Ricognizione

| Voce | Stato |
| --- | --- |
| Repository | `ioxdue/MoEDiet`, HEAD `5f95fd3`, worktree pulito, allineato a `origin` |
| Hardware locale | ASUS Zenbook A16, Snapdragon X2 Elite Extreme (Oryon, solo CPU), 47,6 GiB RAM utilizzabili, Adreno X2-90, nessuna GPU CUDA |
| Pesi locali | Solo OLMoE-1B-7B (13 GB in cache) e metadati Qwen3-Next/Coder-Next. **L'80B BF16 (~160 GB) non è caricabile su questa macchina** |
| Runtime | `.venv-qwen3next`: torch 2.15.0+cpu, transformers 4.57.6 (pin del profilo `qwen3_next`) |
| Credenziali HF | Presenti; repository risultati `ioxdue/moediet-runs` accessibile |
| Report dei Job precedenti | **Recuperati** (7 run, di cui 4 su Qwen3-Next-80B), copiati in `reports/hf-jobs/` |

La fonte metodologica (Takehi et al., *Weight-Space Programming*, 2 nov 2026) mostra che un LLM
frontier può leggere/scrivere pesi con diagnosi motivata su reti piccole e su un 0.8B; **non
dimostra** la comprimibilità dei MoE né che modifiche mirate ricostruiscano capacità perse.
La riusciuta dell'Esperimento 8 dipendeva da un difetto singolo e localizzato (loop di ragionamento);
l'esperimento di controllo su Gemma 270M (nessun difetto singolo) è fallito. Trattata quindi come
ispirazione di metodo (ipotesi piccole, controesempi cercati), non come evidenza.

## 2. Verifica delle cinque piste diagnostiche

Tutte e cinque **confermate** sul codice corrente:

1. **Budget completo saltato nella selezione KL** — `moediet.py:182-186`: il ciclo si ferma a
   `budget == total` ("KL = 0 by construction") e con `budgets=[512]` il confronto non parte mai
   (`budgets[0] < total` è falso). Conseguenza: il Job identità B=512 (`6aee9302`) **non ha misurato
   alcun pavimento KL** — nessuna voce in `selection`. Il pavimento di misura sull'80B non è mai
   stato misurato.
2. **Controllo identità su frammento breve** — `moediet.py:160`: `encode(...)[:, :8]`, una sola
   sonda, solo forward senza cache.
3. **Hook non installato con maschera completa** — `adapters.py:105-106`: `if len(ids) == gate.out_features: continue`.
   Conseguenza (più forte della pista originale): il controllo identità di `moediet.build` confronta
   il modello **con se stesso senza alcun hook**; può fallire solo per non-determinismo hardware,
   non per errori del percorso di mascheramento. `identity_mask_passed: True` nei report non attesta
   il percorso degli hook.
4. **Score = uso dominio − λ·uso controllo** — `routing.py:56-57`.
5. **Profilazione sui prompt, valutazione sulle continuazioni** — `routing.py:45` (solo prompt)
   vs `fidelity.py:31-49` (continuazioni greedy, KL sulle posizioni generate).

## 3. Analisi dei report recuperati (misurato, non inferito)

Job Qwen3-Next-80B (revisione `9c7f2fbe`, corpus `agents-v1`, max_kl 0,10, λ 0,5, eval 8):

| Job | Budget | KL domini (nat/token) | KL controllo | Esito |
| --- | --- | --- | --- | --- |
| `6aee9302` | [512] | — (nessuna misura) | — | identità, nessun floor |
| `6aee9588` | 64, 128 | 0,75–3,43 | 3,52–4,23 | respinto |
| `6aee97c7` | 192–384 | 0,13–0,37 | **3,03–3,27 (quasi costante)** | respinto |
| `6aee9aad` | **500/512** | **0,012–0,021** | **1,38** | respinto dal solo controllo |

La "divergenza significativa a 500/512" riferita è quindi, nei dati, **divergenza del gruppo di
controllo** (1,38 nat/token, top1 0,80), mentre i domini restano a 0,012–0,021 — sotto la soglia
0,10, se il floor lo consente. Due spiegazioni candidate, in ordine di semplicità:

- **H1 (design dello score).** Con λ=0,5 la selezione depriorizza *per costruzione* gli esperti
  usati dal controllo: i 12 esperti potati per strato sono quelli a basso `dominio − 0,5·controllo`,
  cioè sproporzionatamente rilevanti per il controllo. La KL di controllo alta è il prodotto
  atteso del criterio, non necessariamente un malfunzionamento. **Evidenza appaiata**: i Job OLMoE
  `6aec530c` (λ=0,5) e `6aec8115` (λ=0,0) condividono modello, revisione, corpus (hash identico),
  budget e eval_tokens; a budget 62/64 la KL di controllo passa da **0,346 a 0,027** cambiando solo λ.
- **H2 (floor di misura).** La KL di dominio 0,012–0,021 a 500/512 potrebbe essere in parte
  pavimento di replay (BF16, multi-GPU, replay senza cache vs generazione con cache). Non
  verificabile oggi: il floor non è mai stato misurato (punto 1). **Non sottraiamo alcun floor**
  dai risultati, come da protocollo.

Nessuna causa è dimostrata: H1 spiega il gruppo di controllo, H2 resta aperta per i domini.
La scala costante della KL di controllo fra 192 e 384 (~3,0–3,3) è coerente con H1 (gli esperti
"di controllo" vengono potati a qualunque budget ≤ 500 con λ=0,5).

## 4. Implementazione: `pairlab.py`

Nuovo modulo isolato (nessuna modifica alla pipeline esistente; unica integrazione: dispatch
`experiment: pairlab` in `hf_jobs.py`/`run.py`).

**Controlli preliminari (bloccanti)**

- **C1** originale vs replay-originale sugli stessi prefissi, 2 ripetizioni → floor KL misurato;
  tolleranza congelata: `max(3 × floor, 1e-4)`.
- **C2** identità con hook **effettivamente installati** su tutto l'insieme (`masked_forced`) —
  colma il punto diagnostico 3. Se fallisce: stop, nessuna fusione.
- **C3** maschera nulla attraverso il percorso ridotto (mascherati solo esperti mai instradati;
  hook attivi, `-inf` attraverso la softmax).
- **C4** coerenza forward completo vs generazione incrementale con KV cache, separata dalla KL.

**Esperimento minimo** — un layer (criterio congelato: massima massa di routing top-1 media),
una coppia scelta per similarità di coseno delle uscite sui token co-selezionati (le statistiche
di routing restringono solo i candidati; nessun ruolo semantico attribuito), più una coppia di
controllo casuale dallo stesso layer. Varianti: **A** originale; **B** E_b←E_a; **C** E_a←E_b;
**D** entrambi←E_m (media); **E** D + scala d'uscita in forma chiusa, solo se |s−1|>1e-3, con
controllo della stessa scala sull'originale. Router, ID e top-k invariati: quando entrambi gli ID
sono selezionati il contributo è nativamente `(g_a+g_b)E_m`. Allineamento neuronale (permutazione
greedy, applicata coerentemente a gate/up/down) implementato e verificato come invarianza esatta,
**non** ancora usato nella media di default. Nessun gradient descent, nessuna distillazione.
Split audit del corpus mai toccato.

## 5. Risultati

**Test di meccanica** — `python -m unittest -v test_pairlab` in `.venv-qwen3next`: **11/11 OK**
(identità forzata esatta; hook vivi quando si pota; maschera nulla entro 1e-4; cache coerente entro
1e-6; permutazione invariante; restore esatto; molteplicità preservata; manifest scritto).
**Solo meccanica**: la fixture è un Qwen3Next casuale.

**Run end-to-end su fixture** — `runs/pairlab-tiny-fixture/manifest.json`: C1 floor = 0,0 (fp32 CPU);
C2 esatto; C4 max Δ 9,5e-7; C3 onestamente riportato come "non esercitato" su questa fixture
(16 esperti tutti instradati; il percorso ridotto è coperto dal test dedicato con 64 esperti).
Le varianti B/C/D/E girano e producono metriche locali e KL. I valori numerici su pesi casuali
**non dicono nulla** sulla comprimibilità dell'80B.

**Regressioni** — suite esistente (`test_moediet`, `test_architectures`, `.venv-test4554`): 17/17 OK.

## 6. Misurato / inferito / non verificato

- **Misurato**: i 5 punti diagnostici sul codice; i numeri dei Job HF citati; l'effetto λ sul
  controllo nel confronto appaiato OLMoE; la meccanica di pairlab su fixture.
- **Inferito (ipotesi)**: H1 come spiegazione della KL di controllo su qwen3_next; la possibilità
  che la KL di dominio a 500/512 sia vicina al floor.
- **Non verificato**: il floor KL sull'80B; qualsiasi affermazione su coppie di esperti del modello
  reale; risparmio di memoria/GGUF/distribuzione (una coppia condivisa non compatta nulla da sola).

## 7. Decisione e blocco

**Decisione: approfondire.** La meccanica è sana, il protocollo di misura corregge i tre difetti
strutturali individuati, e la domanda sperimentale è ben posta. **Non** passare alla compattazione.

**Blocco preciso**: la misura sul modello reale richiede un Job HF a pagamento (l'80B BF16 non
rientra nei 48 GB locali; nessuna GPU CUDA locale). Stima costo: simile al Job identità
(budget di credito ~10 USD su `rtx-pro-6000x2`, timeout 3 h; carico comparabile: ~100 forward +
replay delle varianti). **Nessun Job avviato.**

Comando per proseguire (dopo autorizzazione di spesa), da PowerShell nella radice del repository:

```powershell
.\.venv-qwen3next\Scripts\python.exe .\run.py --config .\config.hf.qwen3next.pairlab.json --repo ioxdue/moediet-runs --dry-run   # già verificato
.\.venv-qwen3next\Scripts\python.exe .\run.py --config .\config.hf.qwen3next.pairlab.json --repo ioxdue/moediet-runs            # avvio a pagamento
```

Il Job esegue C1–C4, seleziona layer e coppia su split `select` (32 prompt: agents/tools/evals +
controllo), valuta A–E con floor misurato in-job, e pubblica `manifest.json` in
`runs/<JOB_ID>/` sul repository dei risultati.

Nota sullo score λ: qualunque futuro esperimento di pruning o fusione con λ>0 deve attendersi la
divergenza del controllo come effetto del criterio; se il controllo deve restare un gate onesto,
valutare λ=0 o uno score che non penalizzi l'uso sul controllo. Da decidere prima del prossimo
Job di pruning, non durante.
