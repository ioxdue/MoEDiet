# Corpus capabilities-v1

Corpus pilota orientato alle **capacità osservabili**, con generatori e
verificatori automatici. Generato deterministicamente da `generate.py`
(seed 20261107); `manifest.json` riporta hash SHA-256 degli split e del
document store. Rieseguire `python generate.py` deve produrre byte identici.

## Tag di capacità (organizzano gli esperimenti, non attribuiscono funzioni agli esperti)

| Tag | Domanda operativa del task |
| --- | --- |
| `inference` | Derivare conseguenze dalle premesse; riconoscere conclusioni non giustificate |
| `composition` | Combinare regole; dipendenze tra passaggi |
| `constraints` | Rispettare condizioni; riconoscere incompatibilità |
| `abstraction_transfer` | Applicare una regola in un contesto superficialmente diverso |
| `verification` | Individuare errori, produrre controesempi, controllare risultati |
| `uncertainty` | Riconoscere dati mancanti, ambiguità, necessità di chiarimenti |
| `tools` | Decidere quando cercare/calcolare; usare il recupero |
| `evidence` | Collegare affermazioni a fonti; supporto diretto vs inferenza; contraddizioni |

## Famiglie e separazione degli split

Gli split `calibration` (raccogliere attivazioni/proporre candidati),
`development` (scegliere interventi) e `audit` (valutazione finale, **mai
usata nella ricerca**) differiscono per **struttura**, non per rinomina di
costanti:

| Famiglia | calibration | development | audit |
| --- | --- | --- | --- |
| rules | catene lunghe 3, regole semplici | catene 4, regole a soglia | catene 5, regole a soglia |
| constraints | 4 task, adiacenza | 5 task, distanza | 5 task, adiacenza |
| programs | loop/mutazione; controesempio su `merges`; bug off-by-one | closure/late binding; controesempio su `dedupe`; bug mutable default | loop/mutazione; controesempio su `flatten`; bug aliasing |
| graphs | 6 nodi, DAG | 8 nodi, ciclico | 9 nodi, ciclico |
| evidence | documenti bacino idrico | documenti portuali (+smentita) | documenti trial clinico (+errata) |
| abstraction | operatore numerico (+composizione) | riscrittura stringhe, DNA (+doppia applicazione) | riscrittura stringhe, morse (+doppia applicazione) |
| uncertainty | sottodeterminato + premesse contraddittorie | sottodeterminato + premesse contraddittorie | sottodeterminato + premesse contraddittorie |
| tools | K-7 / registro | K-12 / registro | piogge / registro |
| tables | somma con riga TOTALE (trappola) | join fra due tabelle | aggregazione condizionale con parità |

Conteggi: calibration 21, development 21, audit 22 problemi. La versione
iniziale (12/13/13) è stata estesa in data 2026-11-07 mantenendo gli ID
stabili ma **non** i testi dei problemi preesistenti (i generatori sono
migliorati): le baseline vanno rieseguite sul corpus corrente; la baseline
sulla prima versione è archiviata come `runs/capability-baseline-olmoe.v1-corpus.json`.

Il validatore del generatore rifiuta prompt duplicati (normalizzati) anche
fra split diversi: una collisione durante la build ha già impedito la
condivisione dello stesso controesempio fra gli split.

## Trappole incluse (campo `meta.traps`)

`irrelevant_fact` / `irrelevant_edges` · `insufficient_premises` ·
`plausible_but_unjustified` · `no_path_exists` · `claim_to_falsify` ·
`evidence_flips_conclusion` · `authoritative_but_irrelevant` ·
`search_would_be_noise` (domanda risolvibile senza strumenti) ·
`retrieval_required` (ricerca necessaria) · `surface_shift`.

## Condizioni

- **A**: tutti i dati necessari nel prompt.
- **B**: documenti pertinenti forniti direttamente nel prompt.
- **C**: recupero necessario; lo store versionato è `docs.jsonl`; il problema
  dichiara `meta.gold_docs` per misurare il recupero separatamente dalla risposta.

## Verificatori

`verifiers.py`: `exact`, `numeric` (tolleranza), `set_exact`, `json_map`,
`code_check` (la risposta del modello è interpretata solo come **dato** via
`ast.literal_eval`/`json.loads` e passata a un checker del generatore in
sottoprocesso con timeout; il codice del modello non viene mai eseguito).
Formato richiesto: ultima riga `ANSWER: <valore>` (JSON per mappe/insiemi).
L'assenza della riga è `format_failure`, conteggiata a parte: non è un
fallimento di capacità ma di conformità, e va riportata distintamente.

Ogni gold è auto-verificato in build: un problema il cui gold non supera il
proprio verificatore interrompe la generazione.

## Uso previsto

- `capability_eval.py` (radice del repo) misura originale e candidati nelle
  stesse condizioni; i problemi sono l'unità di osservazione (non i token).
- Lo split `audit` è escluso dalla ricerca di interventi.
- I prompt possono alimentare anche le sonde KL della pipeline MoEDiet
  (mapping: calibration→profile, development→select, audit→audit), ma le
  due misure restano distinte: la KL è diagnostica, il successo verificato
  sui compiti è il criterio.
