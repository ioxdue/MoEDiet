# Confronto appaiato locale: originale vs candidati OLMoE

Data: 2026-11-07. Costo: **zero** (tutto in locale, CPU Snapdragon, BF16).
Split: `development` del corpus capabilities-v1.1 (21 problemi, greedy, max 128 token,
contratto stretto `ANSWER:`). Audit split mai toccata.

## 1. I quattro modelli a confronto

| Modello | Provenienza | Esperti/strato | Natura |
| --- | --- | --- | --- |
| `orig` | OLMoE-1B-7B-0125-Instruct @ `b89a7c4b` | 64/64 | baseline già misurata |
| `mask62` | pipeline MoEDiet locale (`runs/pair-olmoe-b62`) | 62/64 | **candidato accettato** (maschera hook sull'originale) |
| `b32` | smoke: keep-first-32 arbitrario (`runs/local-smoke`) | 32/64 | contrasto arbitrario medio |
| `b8` | smoke: keep-first-8 arbitrario (`runs/local-smoke-b8`) | 8/64 | contrasto arbitrario estremo |

## 2. Produzione del candidato con la pipeline esistente

Comando: `moediet.py build --tags python "c++" devops --budgets 62 --lambda 0 --max-kl 0.10
--eval-tokens 8 --device cpu --out runs/pair-olmoe-b62`.

- **Decisione λ=0 documentata**: con λ=0,5 lo score depriorizza per costruzione gli esperti
  rilevanti per il controllo (evidenza appaiata HF: controllo 0,346→0,027 cambiando solo λ);
  con λ=0 il gruppo di controllo resta un gate onesto, non una variabile dello score.
- Selezione 62/64: KL domini 0,002–0,007, controllo 0,015 → **accettato**.
- Audit su sonde nuove: KL domini 0,002–0,005, controllo 0,019 → **accettato**.
- **Checkpoint fisico RIFIUTATO** (`mask_only_checkpoint_audit_failed`): la variante
  compattata e ricaricata diverge dal percorso mascherato fino a 1,44 nat su singole
  posizioni (tolleranza 0,125) pur con KL per gruppo ≤ 0,001. Il gate ha impedito la
  certificazione di un artefatto che in BF16/CPU, su pareggi del top-k del router, non
  riproduce il percorso mascherato. Il candidato valutato è quindi la **maschera**
  (pesi originali residenti): è il candidato accettato, non una compressione distribuibile.

## 3. Risultati appaiati (21 problemi)

| Modello | Passati | Format failure | Note |
| --- | --- | --- | --- |
| orig | 1/21 | 14 | passa `table_join_dev` |
| mask62 | 1/21 | 13 | passa **lo stesso** `table_join_dev` |
| b32 | 0/21 | 21 | collassa anche la conformità al formato |
| b8 | 0/21 | 21 | idem |

Confronto orig↔mask62 a livello di problema: **0 movimenti sui passaggi** (stesso problema
superato), 5/21 completamenti byte-identici, 16 diversi ma con esiti equivalenti
(movimenti solo interni ai fallimenti: 3 problemi cambiano tipo di fallimento,
F↔contenuto errato). Coerente con la KL audit di 0,002–0,02 nat/token: a questa
granularità la variante accettata è **indistinguibile** dall'originale.

Confronto con i contrasti arbitrari: rimozione del 50% (b32) o 87,5% (b8) degli esperti
scelti **senza profilazione** azzera sia i passaggi sia la conformità al contratto
(21/21 format failure). Il corpus misura quindi in entrambe le direzioni: non rileva
danno dove la KL dice "fedele", rileva collasso dove il danno è reale.

## 4. Cosa questo esperimento dimostra e cosa no

**Misurato**: (a) la pipeline locale produce un candidato accettato a 62/64 con KL
bassa; (b) il gate del checkpoint fisico rifiuta onestamente l'artefatto compattato;
(c) la maschera accettata preserva il profilo di capacità misurato sul corpus
(0 regressioni sui passaggi, McNemar non informativo per mancanza di movimenti);
(d) il corpus separa nettamente pruning profilato delicato da pruning arbitrario.

**Non dimostrato**: (a) che mask62 sia una compressione — i pesi restano residenti;
(b) che il risultato scala a budget più aggressivi o al target 80B; (c) potenza
statistica: 21 problemi, 1 solo passaggio — il test non può rilevare regressioni piccole;
(d) che la fisica del checkpoint (pareggi top-k) sia risolvibile senza intervento
dedicato (es. compattazione consapevole dei pareggi o percorso GGUF con gate D15).

## 5. Blocco invariato e prossimi passi possibili

Il blocco sul modello reale 80B resta il Job pairlab (~10 USD). In locale, senza spesa:
- estendere il corpus (più problemi per split → potenza statistica);
- provare budget intermedi profilati (56/48) come maschere, misurando dove il corpus
  inizia a rilevare regressione — curva dose-risposta gratuita;
- indagare il fallimento mask↔compact (pareggi top-k) come esperimento a sé.

Report grezzi: `runs/capability-baseline-olmoe.json`, `runs/capability-candidate-mask62.json`,
`runs/capability-candidate-b32.json`, `runs/capability-candidate-b8.json`,
`runs/pair-olmoe-b62/report.json`.
