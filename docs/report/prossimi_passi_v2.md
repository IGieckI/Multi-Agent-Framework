# Prossimi passi (tolti da report_v2 il 2026-11-29)

Testo originale della sezione "Prossimi passi" di docs/report/report_v2.typ. I rimandi @sec-cf e @sec-baseline sono le sezioni "L'effetto dei singoli messaggi: ripunteggio dei turni registrati" e "Una correzione: quanto gli agenti si imitano davvero".


Prima, senza nuove run: ripunteggiare Llama e Qwen3-8B con la risposta corretta (@sec-cf) e rifare con loro le misure dei singoli messaggi. Poi, in ordine:

- **Il lato del ricevente, mirato a chi deve fare due passi:** con i nomi inventati, la riga e l'istruzione a condividere, il ripunteggio mostra che la ricetta ricevuta sposta solo chi ha già l'intermedio. Da provare: un elenco di chi sa cosa, un'istruzione che chiede di dire "prima crea X con queste due, poi combinalo con Y" (il piano intero e non la sola ricetta), una riga con l'affidabilità dei compagni, e due o tre riformulazioni dell'istruzione. Per Gemma 3-4B il problema è dire, non leggere: l'istruzione va resa più forte per chi ha le note.
- **Rompere il ciclo dell'agente singolo:** lo stesso agente con il budget della squadra ma con il prompt che varia (ordine dell'inventario mescolato, o i propri tentativi falliti in evidenza), per separare il vantaggio della messa in comune da quello di avere un prompt che cambia.
- **Misure di adozione standard:** calcolare nel framework il confronto con la squadra muta della @sec-baseline, così che ogni nuovo esperimento lo riporti.
- **Asimmetria graduale:** dare le ricette del percorso a 1, 2, 3 o 6 agenti, con nomi inventati e riga, per vedere dove la comunicazione passa da guadagno (+45 con le note divise) a nessun guadagno (−7,5 quando tutti hanno tutto).
- Un secondo modello da 8B di un'altra famiglia (per esempio Llama 3.1-8B) sui nomi inventati con la riga, che d'ora in avanti sono le impostazioni predefinite dei nuovi esperimenti.
- I messaggi placebo non servono più: messaggi di un altro obiettivo non agiscono come quelli veri (@sec-cf).

