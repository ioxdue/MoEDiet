# Corpus capacità v1 + baseline locale OLMoE

Data: 2026-11-07. Stato: **corpus costruito e auto-verificato; baseline locale misurata;
audit split intatto; misura sul modello reale 80B bloccata (budget Job HF da autorizzare)**.

## 1. Cosa è stato consegnato

- `corpora/capabilities-v1/` — corpus pilota: `generate.py` (deterministico, seed 20261107),
  `verifiers.py`, split `calibration.jsonl` (12), `development.jsonl` (13), `audit.jsonl` (13),
  `docs.jsonl` (document store versionato per la condizione C), `manifest.json` (hash SHA-256),
  `README.md` (tag, famiglie, trappole, regole di split).
- `capability_eval.py` (radice) — valutatore: stesse condizioni per originale e candidati
  (A dati nel prompt, B documenti inclusi, C recupero via retriever scaffold deterministico);
  generazione greedy; successo verificato per PROBLEMA; format failure riportati a parte;
  nessuna autovalutazione LLM.
- `runs/capability-baseline-olmoe.json` — baseline completa split development.

## 2. Proprietà del corpus (verificate in build)

- Separazione strutturale degli split: per ogni famiglia gli split usano strutture diverse
  (lunghezza catene di regole, tipo di vincoli, costrutti dei programmi, topologie dei grafi,
  insiemi di documenti, operatori, obiettivi di ricerca) — non rinomina di costanti.
- Il validatore rifiuta prompt duplicati normalizzati anche fra split: durante la build ha
  bloccato due contaminazioni reali (stesso controesempio e stessa domanda di ricerca in
  split diversi), corrette rendendo gli artefatti strutturalmente distinti per split.
- Ogni gold passa il proprio verificatore prima della scrittura (auto-verifica in build).
- Trappole presenti: informazione irrilevante, premesse insufficienti, conclusioni plausibili
  ma non giustificate, claim da falsificare con controesempio, evidenza che rovescia la
  conclusione (errata), fonte autorevole ma non pertinente, domande senza bisogno di strumenti,
  domande con ricerca necessaria.
- La risposta del modello è interpretata solo come dato (`ast.literal_eval`/`json.loads`);
  il codice del modello non viene mai eseguito; i checker girano in sottoprocesso con timeout.

## 3. Baseline misurata (OLMoE-1B-7B-0125-Instruct, locale, CPU, BF16)

Split `development`, 13 problemi, greedy, max 128 token nuovi, report
`runs/capability-baseline-olmoe.json`:

| Esito | Conteggio |
| --- | --- |
| Passati (contratto stretto) | **0/13** |
| Format failure (nessuna riga `ANSWER:`) | 11/13 |
| Formato corretto, contenuto errato | 2/13 |

Lettura onesta dei fallimenti (completamenti conservati verbatim nel report):

- **Trappola closure late-binding** (`prog_out_dev`): risposto `[0, 1, 2]`, gold `[2, 2, 2]` —
  errore semantico classico, formato corretto.
- **Tools/search** (`tools_search`): decisione di cercare **corretta**, query sensata,
  documento gold R2 recuperato dallo scaffold; prima bozza senza fonte aveva inventato
  "50 l/s" con fonte falsa; dopo il recupero ha risposto 940 l/s — valore giusto, formato
  non conforme (manca il JSON richiesto). Il recupero ha migliorato la risposta: segnale
  che la condizione C misura qualcosa di diverso da A/B.
- **Evidence map**: mappatura claim→fonte semanticamente corretta su 3/3 claim ma dentro un
  blocco ```json con chiave spuria → format failure.
- **Grafi**: risposte incoerenti ("length": 2 insieme a "no path").
- Nessuna calibrazione per eloquenza: la conformità al contratto è parte della misura ed è
  riportata distintamente; il protocollo è identico per originale e candidati.

Confronto appaiato possibile: ID problema stabili, stesse condizioni → ogni candidato può
essere confrontato problema-per-problema con questa baseline (McNemar quando N lo consente;
con N=13 per split il potere è basso: serve lo stesso corpus su più famiglie o pool di split).

## 4. Limiti dichiarati

- La baseline è sul **modello piccolo** disponibile in locale, NON sul target
  Qwen3-Next-80B. Non dice nulla sulla comprimibilità dell'80B né sulle sue capacità.
- Il retriever della condizione C è uno **scaffold deterministico** a sovrapposizione di
  token sullo store versionato; la rete reale (query, URL, data, contenuto) è una fase
  successiva con protocollo delle fonti identico per originale e candidato.
- N=13 per split: utile a validare la misura e a diagnosi qualitative; insufficiente per
  confronti statistici stretti. L'audit split non è stata toccata.
- Nessuna fixture sintetica è spacciata per risultato sul modello reale: le misure di
  pairlab su fixture Qwen3Next casuale attestano solo la meccanica (report PAIR-EXPERIMENT-1).

## 5. Stato della misura (richiamo da PAIR-EXPERIMENT-1, riverificato oggi)

- Dati grezzi dei Job confermati: 500/512 → KL domini 0,012–0,021 nat/token, controllo 1,38;
  Job identità B=512 senza alcuna misura di floor; effetto λ confermato su confronto
  appaiato OLMoE (controllo 0,346→0,027 cambiando solo λ).
- Suite: `test_pairlab` 11/11, `test_moediet`+`test_architectures` 17/17.
- Il percorso di misura corretto (C1 floor di replay, C2 identità con hook installati,
  C3 maschera nulla, C4 coerenza cache) è implementato in `pairlab.py` e pronto per il Job.

## 6. Blocco e decisione richiesta

**Blocco preciso**: la misura dell'esperimento coppia sul modello reale richiede un Job HF
a pagamento (`config.hf.qwen3next.pairlab.json`, flavor `rtx-pro-6000x2`, timeout 3 h,
stima ~10 USD di credito). L'80B BF16 non è caricabile su questa workstation (47,6 GiB,
nessuna CUDA) e non esiste alternativa locale fedele.

**Decisione proposta**: autorizzare il Job pairlab. In alternativa, lavoro locale
proseguibile senza spesa: estensione del corpus (più famiglie/problemi per split),
baseline OLMoE su calibration, e integrazione dei prompt del corpus come sonde KL della
pipeline esistente (mapping calibration→profile, development→select, audit→audit).

---

## Aggiornamento 2026-11-07 (estensione locale, nessuna spesa)

Scelta dell'utente: estendere corpus e baseline locali senza Job a pagamento.

### Corpus esteso (v1.1)

- 21/21/22 problemi (calibration/development/audit), da 12/13/13. Nuova famiglia
  **tables** (somma con riga TOTALE-trappola / join / aggregazione condizionale).
- Nuove varianti: query insiemistica su chiusura di regole (`set_exact`), verifica di
  assegnazione near-miss (viola esattamente un vincolo), bug-line con verifica del fix
  (l'originale fallisce i test, il fix li passa — entrambi controllati in build),
  reachable-set su grafi, domanda puntuale su documenti con **flip di evidenza**
  (dev: 305 vs 312; audit: 1,0 vs 0,4), operatore composto a due passi e doppia
  riscrittura (composizione), premesse contraddittorie, problema di calcolo esplicito.
- Invariati: separazione strutturale degli split, auto-verifica di ogni gold in build,
  determinismo (hash SHA-256 verificati su riesecuzione), niente esecuzione di codice
  del modello. Audit split mai toccata dalle misure.

### Baseline OLMoE-1B-7B rieseguita sul corpus esteso

Stesse condizioni della v1 (locale, CPU, BF16, greedy, max 128 token, contratto stretto):

| Split | Passati | Format failure | Report |
| --- | --- | --- | --- |
| development (21) | **1/21** | 14 | `runs/capability-baseline-olmoe.json` |
| calibration (21) | **0/21** | 12 | `runs/capability-baseline-olmoe-calibration.json` |

Unico passaggio pieno: `table_join_dev` (join fra tabelle, 40 = gold).
Quasi-passaggi e trappole confermate (formato corretto, contenuto errato):

- **csp_check** (entrambi gli split): risposto "yes" a un'assegnazione che viola
  esattamente un vincolo — la trappola near-miss morde.
- **prog_out_dev** (closure late-binding): `[0, 1, 2]` invece di `[2, 2, 2]`.
- **evidence_point_dev**: 307 invece di 305 — il flip di evidenza non è stato seguito.
- **tools_search** (entrambi gli split): decisione di cercare corretta e documento gold
  recuperato (dev: valore 940 giunto in risposta testuale; cal: 1850), ma JSON finale
  non conforme → fallimento di forma su risposta sostanzialmente instradata.
- **table_sum_cal**: 92 invece di 152 — coerente con la trappola della riga TOTALE.
- **rules set queries**: sottoinsiemi errati (es. attesi 4 item, risposti 2 sbagliati).

### Lettura d'insieme

- Il corpus esteso discrimina di più: 42 problemi misurati su due split, con trappole
  che producono errori **prevedibili e interpretabili**, non rumore.
- Il collo di bottiglia di OLMoE-1B-7B-Instruct è doppio: conformità al contratto di
  output (12–14 format failure su 21) e ragionamento su trappole strutturate. I due
  effetti sono riportati separatamente per non confonderli.
- Il modello piccolo resta un banco di prova della misura, non un surrogato del target
  80B: nessuna inferenza sulla comprimibilità dell'80B è possibile da questi dati.
- Il blocco sul modello reale è invariato: serve il Job pairlab (~10 USD) oppure,
  restando locali, il prossimo passo naturale è usare questo corpus per una baseline
  del **candidato GGUF/pruning OLMoE** già producibile in locale (pipeline esistente),
  ottenendo il primo confronto appaiato originale↔candidato interamente gratuito.
