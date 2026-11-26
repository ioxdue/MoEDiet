# Curva dose-risposta locale: maschere profilate 62/56/48/32 su corpus capabilities

Data: 2026-11-08. Costo: **zero** (CPU locale, BF16, greedy, max 128 token).
Split `development` (21 problemi, contratto stretto `ANSWER:`). Audit intatta.
Maschere da `profile_masks.py` (stessa profilazione del build b62: sonde built-in
python/c++/devops, λ=0); sotto il gate sono **punti di misura**, non candidati accettati
(`measurement_only: true` nel manifest). Contrasti arbitrari keep-first-N da smoke precedenti.

## 1. Risultati per dose

| Modello | Esperti/strato | Passati | Format failure | Stessa classe esito vs orig | Completamenti identici |
| --- | --- | --- | --- | --- | --- |
| orig | 64 | 1/21 | 14 | 21/21 | 21/21 |
| mask62 (accettato dal gate) | 62 | 1/21 | 13 | 18/21 | 5/21 |
| mask56 | 56 | 4/21 | 10 | 13/21 | 1/21 |
| mask48 | 48 | 0/21 | 18 | 15/21 | 1/21 |
| mask32 | 32 | 0/21 | 18 | 17/21 | 0/21 |
| b32 arbitrario | 32 | 0/21 | 21 | 14/21 | 0/21 |
| b8 arbitrario | 8 | 0/21 | 21 | 14/21 | 0/21 |

## 2. Lettura onesta (Occam)

1. **La metrica "passati" è dominata dal churn, non dal segnale.** La curva non è
   monotona (1 → 1 → 4 → 0 → 0). I 4 passaggi di mask56 sono tre `rules` + `tools_search`
   "guadagnati" per un cambio di tempistica EOS (il modello aggiunge la riga `ANSWER:`
   dopo lo stesso blocco JSON dell'originale), mentre mask56 **perde** `table_join_dev`,
   l'unico passaggio solido dell'originale. Vincite e perdite in entrambe le direzioni =
   rimescolamento di casi marginali, non miglioramento né regressione dimostrabile.
2. **La conformità al formato è il rivelatore più sensibile a questa scala**: 14 → 13 →
   10 → 18 → 18. Resta nel rumore fino a 56, degrada chiaramente a 48 e 32. È coerente
   con l'idea che il danno si manifesti prima come instabilità del comportamento
   superficiale, ma n=21 non consente soglie strette.
3. **Il contrasto arbitrario resta il peggiore** (21/21 format failure a entrambi i
   budget), ma a 32/64 la distanza dal profilato (18/21) è più stretta di quanto la
   narrativa "collasso vs preservato" suggerirebbe: a zero passaggi entrambi, la
   differenza residua è di forma, non di contenuto verificato.
4. **Niente qui contraddice l'accettazione di mask62 da parte del gate KL**, e niente
   autorizza a salire oltre 56 con questo strumento di misura: sotto 56 il churn è così
   ampio che il corpus non può certificare né preservazione né danno specifico.

## 3. Conseguenze metodologiche (per il lavoro sull'80B)

- Il contratto stretto è fragile rispetto a perturbazioni piccole: i pass/fail si
  spostano per tempistica EOS. Serve riportare sempre churn e format failure accanto ai
  passaggi — fatto qui e reso strutturale nei report.
- Con un modello base debole (1-4 passaggi su 21), il corpus misura la **sensibilità
  dello strumento**, non la capacità del modello: la curva dose-risposta diventerà
  informativa solo con un modello che supera una frazione sostanziale dei problemi
  (l'80B, o un intermedio). La misura è pronta e calibrata; il soggetto no.
- La separazione format failure / errore di contenuto si è confermata necessaria:
  senza di essa, i "miglioramenti" spurii di mask56 sarebbero stati letti come segnale.

## 4. Stato e prossimo passo

Blocco invariato: la misura sull'80B richiede il Job pairlab (~10 USD). In alternativa,
restando a costo zero: (a) estendere il corpus per potenza; (b) valutare un modello
intermedio disponibile in cache se caricabile localmente; (c) chiudere qui la fase
locale e consolidare codice e report (commit), in attesa della decisione sul Job.

Report grezzi: `runs/capability-candidate-mask{56,48,32}.json`,
`runs/dose-masks/mask-b{56,48,32}.json`, tabella appaiata completa in questa directory
(ricalcolabile dai JSON).
