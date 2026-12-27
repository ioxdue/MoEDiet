# MoEDiet

Da una lista di tag a un checkpoint MoE potato, con selezione e audit separati.
Gli adattatori supportano OLMoE, Qwen2-MoE e Qwen3-MoE con Transformers 4.55.4;
il profilo `qwen3_next` usa un runtime isolato con Transformers 4.57.6.
Il percorso HF di Qwen3.8-Flash-Next (`qwen4_exp`) è bloccato prima del Job;
per i suoi GGUF già quantizzati esiste il comando locale separato `gguf_prune.py`.
L'originale predefinito è `allenai/OLMoE-1B-7B-0125-Instruct` (revisione verificata
`b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e`).

La guida [ARCHITECTURES.md](ARCHITECTURES.md) descrive i profili JSON personalizzati,
lo schema v2, i budget percentuali e i limiti. L'esempio [config.hf.v2.json](config.hf.v2.json)
mantiene OLMoE e usa lambda=0; le configurazioni v1 restano compatibili.
Lo storico degli esperimenti precedenti è recuperabile dalla cronologia git.

## Setup

Tre ambienti separati, a seconda dell'operazione:

```powershell
# Pipeline torch (locale o worker HF): PyTorch compatibile + Transformers 4.55.4
python -m pip install -r requirements-q4.txt

# Launcher HF sul PC che invia il Job (senza PyTorch)
python -m pip install -r requirements-launcher.txt

# Operazioni GGUF dirette (senza torch/Transformers): gguf-py fissato al commit
# 19cce6919992fdffd92e0ac152caaf1e2b8f254e di llama.cpp (il solo gguf==0.19.0 PyPI
# non identifica quella revisione e non include Q2_0)
python -m venv .venv-gguf
.\.venv-gguf\Scripts\python.exe -m pip install -r requirements-gguf.txt
```

Il profilo `qwen3_next` invia ai Job `requirements-qwen3next.txt`
(Transformers 4.57.6, pin uguale alla versione dichiarata dal profilo:
preflight rifiuta il Job se le due versioni divergono).

## Pruning locale

PowerShell nella cartella del progetto, Python 3.10+ con build PyTorch compatibile.
Per la prima compilazione automatica di llama.cpp servono CMake sul PATH e un
compilatore C++ (su Windows ARM64, Visual Studio 2022 con strumenti MSVC ARM64).

```powershell
python .\run.py --config .\config.local.json --tags python "c++" devops
```

Il GGUF prodotto con il profilo predefinito è
`.\runs\dev-q4\gguf\Q4_K_M\model-Q4_K_M.gguf`. Per una nuova build scegli un'altra `out`.
I percorsi relativi nel JSON sono risolti rispetto alla cartella del JSON e supportano
variabili d'ambiente (`%USERPROFILE%`, `$HOME`). Con un ID Hub il download è automatico
(cache HF predefinita `%USERPROFILE%\.cache\huggingface\hub`); in alternativa imposta
`"model"` a una directory locale con `config.json`, tokenizer, pesi e indice.

CLI equivalente senza launcher:

```powershell
python .\moediet.py build --tags python "c++" devops --out runs/dev
python .\moediet.py generate --mask runs/dev/mask.json --prompt "Explain Python closures."
python .\moediet.py generate --model runs/dev/checkpoint --prompt "Explain Python closures."
```

`build` accetta `--budgets`, `--max-kl`, `--eval-tokens`, `--lambda`, `--gguf Q4_K_M`,
`--mask-only`, `--corpus`. `generate --mask` usa l'originale registrato nella maschera;
`generate --model` carica il checkpoint HF. Per il GGUF si usa llama.cpp.

Per convertire un risultato esistente senza ripetere la profilazione:

```powershell
python .\gguf_export.py --run .\runs\dev-q4 --qtype Q4_0
llama-cli.exe -m .\runs\dev-q4\gguf\Q4_0\model-Q4_0.gguf -p "Spiega una closure Python." -n 64
```

**Toolchain.** Con `llama_dir` e `bin_dir` a `null`, su sistemi non Snapdragon al primo export il programma scarica
il sorgente verificato di llama.cpp b11185 (commit `d81aef19941e145d04f88fb180ea89a67d052ab5`),
controlla lo SHA-256 e compila `llama-quantize`, `llama-cli` e `llama-server` per CPU. Cache:
`~/.cache/moediet`, modificabile con `MOEDIET_TOOLS_CACHE`. L'estrazione sicura richiede
`tarfile.data_filter` (Python 3.12). Su Windows ARM64 con lo stack
[Snapdragon-X2E94100](https://github.com/mastroiannim/Snapdragon-X2E94100) installato in
`%USERPROFILE%\llama-cpp\llama-bin-win-cpu-arm64` (o `HEXAGON_BIN_DIR` / `"bin_dir": "auto"`),
`bin_dir` viene usato direttamente senza compilazione C++ (scaricando solo i sorgenti Python di
conversione se `llama_dir` è `null`), imposta `ADSP_LIBRARY_PATH`, `GGML_HEXAGON_OPBATCH=512` e
`GGML_HEXAGON_VTCM_SIZE=8M`, applica le euristiche hardware `HTP0` / `GPUOpenCL` e salva la telemetria
di offload in `conversion.json`. Per disabilitare il rilevamento automatico imposta
`MOEDIET_DISABLE_SNAPDRAGON=1` oppure `--gguf-device cpu`. Per riusare una build esistente imposta `llama_dir`
(directory con `convert_hf_to_gguf.py` e `gguf-py/`) e opzionalmente `bin_dir`; l'export separato
accetta `--llama-dir`, `--bin-dir`, `--gguf-device`, `--tensor-split` e `--bench`. Su Snapdragon per
i modelli MoE ed esecuzioni NPU `HTP0` è preferibile `--qtype Q4_0` (vedi `config.local.snapdragon.json`).

## Hugging Face Jobs

Sul PC che invia il Job serve solo il launcher. Il token deve poter avviare Jobs,
leggere l'eventuale sorgente privata e scrivere nella destinazione.
**HF Jobs usa credito di calcolo dell'account: l'invio reale è a pagamento.**

```powershell
hf auth login
python .\run.py --config .\config.hf.json --repo tuo-utente/moediet-runs --dry-run
python .\run.py --config .\config.hf.json --repo tuo-utente/moediet-runs --tags python "c++" devops
```

`--dry-run` controlla il profilo offline, senza download né build. L'ultimo comando
avvia il Job. Le credenziali vengono lette da `hf auth login` o `HF_TOKEN` e passate
al Job come secret. Una destinazione pubblica viene rifiutata salvo opt-in esplicito
`allow_public_output` nel profilo. Il launcher fissa il commit dell'originale e invia
i soli file necessari; il Job legge il codice da quel commit.

Il Job salva maschera/report e l'eventuale checkpoint sul Hub **prima** della conversione,
poi il GGUF in un secondo commit dopo la verifica nativa, sotto `runs/<JOB_ID>/`.

```powershell
hf jobs logs JOB_ID
hf download tuo-utente/moediet-runs "runs/JOB_ID/gguf/Q4_K_M/model-Q4_K_M.gguf" --local-dir .\download
```

Il checkpoint HF si ricarica con
`AutoModelForCausalLM.from_pretrained("tuo-utente/moediet-runs", subfolder="runs/JOB_ID/checkpoint")`.
[HF Jobs](https://huggingface.co/docs/hub/jobs-overview) ·
[Tariffe](https://huggingface.co/docs/hub/jobs-pricing)

Profili HF attivi: [config.hf.json](config.hf.json) (OLMoE, L4, Q4_K_M),
[config.hf.qwen3next.prune.json](config.hf.qwen3next.prune.json) (Qwen3-Next-80B,
prune+export Q4_K_M) e [config.hf.qwen3next.pairlab.json](config.hf.qwen3next.pairlab.json)
(esperimento appaiato `experiment: "pairlab"`, work in progress: vedi
[reports/PAIR-EXPERIMENT-1.md](reports/PAIR-EXPERIMENT-1.md)).
In HF si possono cambiare `flavor` e `timeout`; `--tags` sostituisce i tag nel JSON.

## Pruning diretto GGUF Qwen3.8

`gguf_prune.py` legge gli shard locali e copia i blocchi quantizzati degli esperti
conservati insieme alle righe dei router. Mantiene top-k, PLE, shared expert, attenzione,
SSM, hyper-connections e tokenizer; non crea un intermedio F16/BF16. Supporta
l'architettura GGUF `qwen4exp` (matrici gate/up/down separate, router F32); tipi verificati
Q5_0, IQ3_XXS, IQ4_XS, IQ4_NL, Q2_0 e IQ2_S. Layout fusi, routing a gruppi, metadati array
vuoti/annidati e GGUF big-endian sono rifiutati.

```powershell
$modelGguf = '<path-al-modello>\Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf'
.\.venv-gguf\Scripts\python.exe .\gguf_prune.py inspect --model $modelGguf --budgets 256 192 128
.\.venv-gguf\Scripts\python.exe .\gguf_prune.py inspect --model $modelGguf --identity-selection .\selection.qwen38.json
.\.venv-gguf\Scripts\python.exe .\gguf_prune.py compact --model $modelGguf --selection .\selection.qwen38.json --out .\runs\qwen38-gguf
```

`inspect` legge solo le intestazioni (JSON su stdout, avanzamento su stderr); senza
`--hash` non legge i payload. `--identity-selection` implica `--hash` e crea un manifesto
con tutti gli esperti: versione, architettura, nomi/dimensioni/SHA-256 sorgenti, `layers`
(`layer` + `expert_ids` ordinati, unici, di uguale numerosità) e provenienza. Per una
selezione manuale modifica le liste e imposta `provenance.method` a `manual`, mantenendo
almeno top-k esperti per layer. Le vecchie maschere HF/OLMoE non sono manifesti GGUF
compatibili.

Sorgente pubblica Hub (header-only, HTTP Range con `If-Match`, nessun fallback al
download completo; la compattazione trasferisce comunque tutti i byte mantenuti):

```powershell
.\.venv-gguf\Scripts\python.exe .\gguf_prune.py inspect-hub --repo-id $repo --revision $revision --path $path --identity-selection .\selection.qwen38.json
.\.venv-gguf\Scripts\python.exe .\gguf_prune.py compact-hub --repo-id $repo --revision $revision --path $path --selection .\selection.qwen38.json --out .\runs\qwen38-gguf
```

Budget predefiniti per shard: 64 MiB di header e 1.000.000 di elementi di directory,
massimo 20.000 richieste Range (`--max-header-bytes`, `--max-directory-items` per abbassarli).

L'output è una nuova directory con gli shard ridotti (numero conservato), `selection.json`
e `report.json` (hash sorgenti/finali, mappa `expert_ids[new_id] = old_id`, byte effettivi,
picco residente). La directory viene promossa solo dopo aver riletto e verificato tutti i
payload finali; input e destinazioni esistenti non vengono sovrascritti. Occorre spazio per
sorgente più risultato (circa 146,24 GiB per UD-IQ4_XS con candidato 256, 174,48 GiB per la
copia identità). Lo stato finale è **`compacted_unvalidated`**: `structural_validation.passed=true`
certifica la trasformazione dei file; `runtime_smoke` e `quality_validation` restano `not_run`.
Profilazione sul corpus agentico, audit delle distribuzioni, inferenza reale e prestazioni
Snapdragon restano da implementare. Non avviare `run.py` aspettandosi questo percorso GGUF:
il launcher HF mantiene le proprie precondizioni.

## Output

| File sotto la cartella dell'esecuzione | Utilizzo |
| --- | --- |
| `mask.json`, `report.json` | Sorgente, esperti selezionati ed esito. In caso di ripiego all'originale si ottengono solo questi due file. |
| `checkpoint/` | Modello potato completo con tokenizer, ricaricabile con Transformers. |
| `gguf/Q4_K_M/model-Q4_K_M.gguf` | Modello per llama.cpp (con `Q4_0` directory e file usano `Q4_0`). |
| `gguf/Q4_K_M/conversion.json` | Byte, SHA-256, tipi reali delle matrici, topologia e prova di esecuzione CPU. |

`report.json` riporta sonde, token di profilazione, score, budget provati, KL, accordo
top-1 e decisione finale. La maschera applica `−∞` ai logit esclusi prima della softmax;
con il checkpoint fisico i tensori rimossi sono assenti dal file. Embedding, attenzione e
testa linguistica restano: la percentuale di esperti rimossi e il risparmio di parametri
hanno denominatori diversi.

Stati: `pruned` (taglio accettato), `unchanged_no_candidate` (nessun budget ridotto ha
superato la selezione), `unchanged_audit_failed` (audit fallito, maschera completa),
`mask_only_checkpoint_audit_failed` (il checkpoint ricaricato diverge dal percorso
mascherato: conservata solo la maschera). Con `--mask-only` viene esportata solo la
configurazione di routing. La KL misura la fedeltà al modello originale sui prefissi
delle sonde, non la correttezza dei programmi generati: per quella serve una misura
separata. La KL del checkpoint non misura il degrado aggiunto dalla quantizzazione;
la prova nativa del GGUF misura caricabilità ed esecuzione su CPU.

## Come viene scelta la dimensione

1. **Sonde.** Per ciascun tag il controller prepara istruzioni distinte per profilazione,
   selezione e audit, più un gruppo di controllo con argomenti esterni. Le sonde integrate
   sono in inglese.
2. **Profilazione.** Per ogni token e strato il controller ricostruisce i pesi del top-k
   nativo dai logit del router in FP32; gli esperti esclusi contribuiscono zero.
   `score = media_tag − lambda × media_controllo` (`--lambda` default 0,5).
3. **Selezione e audit.** Per ogni budget si mantengono gli esperti con score maggiore
   per strato. Il candidato genera continuazioni greedy sugli stessi prefissi e viene
   confrontato con `KL(P_intero || P_candidato)`, mediata per gruppo. Il primo budget che
   supera la soglia in tutti i gruppi passa a un audit su sonde nuove; se l'audit fallisce
   si restituisce la maschera completa. `--max-kl 0.10` è la tolleranza in nat/token,
   applicata separatamente a ogni gruppo; `--eval-tokens 8` la lunghezza massima delle
   continuazioni (EOS può terminarle prima).

Per il checkpoint AllenAI: 16 strati, 64 esperti, top-8; budget predefiniti 8, 16, 32 con
ripiego a 64. La selezione si ferma al primo budget accettato; l'audit non viene riutilizzato
per scegliere un altro budget.

## Sonde proprie

`--corpus casi.json` sostituisce i template. Ogni split richiede tutti i tag normalizzati
e `__control__`; liste vuote o testi duplicati (anche tra split) interrompono l'esecuzione.
Sono accettati prompt in italiano. Esempio per `--tags python`:

```json
{
  "profile": {"python": ["Diagnose a shared mutable default argument in Python."], "__control__": ["Explain how a map compass works."]},
  "select": {"python": ["Show how yield changes file iteration."], "__control__": ["Explain why a compass needs a declination correction."]},
  "audit": {"python": ["Repair a late-bound lambda in a loop."], "__control__": ["Estimate distance using two points on a scale map."]}
}
```

Il corpus agentico predefinito è [corpora/agents-v1.json](corpora/agents-v1.json).
Non cambiare `--tags` senza fornire un corpus con gli stessi gruppi.

## Inventario safetensors

```powershell
python .\run.py --config .\config.json --inspect-safetensors
```

Inventaria gli header senza caricare i pesi: directory `mode=local` o repository Hub
`mode=hf` (revisione risolta a un commit, richieste HTTP Range, nessun fallback al
download completo). Controlla indice, shard, forme, dtype e offset; non verifica il
contratto di un adapter, non legge i payload e non abilita `qwen4_exp`.

## Test

```powershell
# Suite torch (ambiente con requirements-q4.txt)
python -m unittest -v

# Suite GGUF (ambiente .venv-gguf)
.\.venv-gguf\Scripts\python.exe -m unittest -v test_gguf_prune
```

La prova nativa OLMoE/llama.cpp è opzionale e viene saltata senza `MOEDIET_TEST_TOKENIZER`.
Per includerla scarica **solo** configurazione e tokenizer ufficiali:

```powershell
hf download allenai/OLMoE-1B-7B-0125-Instruct --revision b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e --include "config.json" "*token*" --local-dir .\test-tokenizer
$env:MOEDIET_TEST_TOKENIZER = (Resolve-Path .\test-tokenizer).Path
python -m unittest -v
```

Richiede le dipendenze Q4 e la toolchain C++ (scarica i sorgenti llama.cpp se la cache è
vuota; `MOEDIET_TEST_LLAMA_DIR` per usare un checkout già compilato). La fixture genera
pesi casuali temporanei: non scarica i pesi del 7B. I test GGUF usano file sintetici reali
con i sei formati verificati e non richiedono torch.

[Configurazione AllenAI](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct/blob/b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e/config.json) ·
[Indice dei pesi](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct/blob/b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e/model.safetensors.index.json) ·
[Implementazione OLMoE in Transformers 4.55.4](https://github.com/huggingface/transformers/blob/v4.55.4/src/transformers/models/olmoe/modeling_olmoe.py)