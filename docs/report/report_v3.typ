// Rapporto sugli esperimenti, v3 (v2 + sezioni del 5 dicembre). Compilare con:  python docs/report/build.py --v3 --pdf
// (oppure: typst compile docs/report/report_v3.typ). Legge gli stessi dati e grafici della v2.
// Le sezioni della v1 leggono data/data.json (make_data.py), le nuove data/data_v2.json (make_data_v2.py);
// i grafici sono in figures/ (make_figures.py, make_figures_v2.py: v2_*.svg).
// Il testo e i numeri citati nel testo si modificano qui a mano.

#let d = json("data/data.json")
#let d2 = json("data/data_v2.json")

// ---------- stile
#set document(title: "Comunicazione tra agenti LLM in WordCraft (v3)", author: "Giacomo Antonelli")
#set page(paper: "a4", margin: (x: 2.2cm, y: 2.3cm), numbering: "1")
#set text(font: ("Libertinus Serif", "Noto Serif"), size: 10.5pt, lang: "it")
#set smartquote(quotes: (double: "“”"))   // virgolette inglesi invece delle «» italiane
#set par(justify: true, leading: 0.62em, spacing: 0.95em)
#show heading: set text(font: ("Noto Sans", "DejaVu Sans"), weight: "bold", fill: rgb("#0b0b0b"))
#show heading.where(level: 1): it => { v(0.9em); text(14pt, it); v(0.3em) }
#show heading.where(level: 2): it => { v(0.5em); text(11pt, it); v(0.15em) }
#set heading(numbering: "1.1")
#show figure.caption: set text(9pt)
#set figure(gap: 0.8em)
#show figure: set block(breakable: false)
#set table(stroke: none, inset: (x: 5pt, y: 3.2pt))
#show table: set text(9pt, font: ("Noto Sans", "DejaVu Sans"), hyphenate: false)
#show table: set par(justify: false)
#show table.cell.where(y: 0): set text(weight: "bold")

// ---------- numeri in formato italiano
#let f(x) = if x == none { "–" } else { str(calc.round(x, digits: 1)).replace(".", ",") }
#let sg(x) = if x == none { "–" } else if x > 0 { "+" + f(x) } else if x < 0 { "−" + f(-x) } else { "0" }
#let ci(c) = if c == none { "–" } else [#sg(c.d) #text(fill: rgb("#52514e"), size: 0.9em)[[#sg(c.lo); #sg(c.hi)]]]
#let p(r) = if r == none { "–" } else { f(r.p) }
#let NAME = ("qwen3-4b": "Qwen3-4B", "qwen3-8b": "Qwen3-8B", "gemma3-4b": "Gemma 3-4B", "llama3.2-3b": "Llama 3.2-3B",
  "qwen3-0.6b": "Qwen3-0.6B", "qwen3-1.7b": "Qwen3-1.7B", "gemma3-1b": "Gemma 3-1B", "llama3.2-1b": "Llama 3.2-1B",
  "smollm2-360m": "SmolLM2-360M", "smollm2-1.7b": "SmolLM2-1.7B", "mock_norepeat": "Casuali", "all": "Tutti")
#let M4 = ("qwen3-4b", "qwen3-8b", "gemma3-4b", "llama3.2-3b")
#let M3 = ("qwen3-4b", "gemma3-4b", "llama3.2-3b")
#let rule = table.hline(stroke: 0.6pt + rgb("#52514e"))
#let thin = table.hline(stroke: 0.4pt + rgb("#c3c2b7"))
#let NAME2 = NAME + ("gemma3-12b": "Gemma 3-12B")
#let f2(x) = if x == none { "–" } else { str(calc.round(x, digits: 2)).replace(".", ",") }
// differenza appaiata con intervallo e, in grigio, obiettivi vinti/persi (test del segno esatto)
#let cs(c) = if c == none { "–" } else [#ci(c) #text(fill: rgb("#52514e"), size: 0.85em)[#c.w/#c.l]]
#let small(body) = { show table: set text(8pt); body }   // tabelle larghe
#let VER = ("all_independent": "muti", "base": "comun.", "one_agent": "1 agente")

// ---------- titolo
#align(left)[
  #text(font: ("Noto Sans", "DejaVu Sans"), 20pt, weight: "bold")[Report Esperimenti Novembre–Dicembre (v3)]
  #v(-0.4em)
]
#v(0.6em)

*Novità della v3 (5 dicembre):* quattro sezioni nuove prima delle conclusioni: la diversità indotta tra agenti (@sec-div), l'agente singolo con l'inventario mescolato (@sec-shuffle), un secondo compito con puzzle logici (@sec-puzzle) e la comunicazione con vettori di attivazione (@sec-steer). La @sec-cf ora include Llama e Qwen3-8B ripunteggiati, e le conclusioni sono aggiornate.

*Novità della v2:* dalla @sec-big in poi riportano gli esperimenti lanciati dopo la prima versione (7–12 novembre): modelli più grandi, il ciclo dell'intermedio, squadre miste, una revisione critica dei risultati e gli esperimenti che ne sono seguiti (canali, nomi inventati), la confidenza dei modelli e i turni in sequenza. Le ultime sezioni prima delle conclusioni correggono le misure di quanto gli agenti si imitano (@sec-baseline) e riportano gli ultimi esperimenti (aggiornamento del 26 novembre): i nomi inventati con la riga degli oggetti creati e un agente a parità di token (@sec-made2), e il ripunteggio dei singoli messaggi (@sec-cf). Le sezioni precedenti sono quelle della v1, con rimandi dove i nuovi risultati le correggono.

= Recap

Il task studia il comportamento di squadre di piccoli modelli open che giocano a WordCraft. A ogni turno un agente combina due oggetti del proprio inventario per ottenerne uno nuovo e ha un numero limitato di turni (per ora 4) per creare un oggetto obiettivo. La difficoltà si regola con la profondità (quanti passaggi servono servono per raggiungere l'obiettivo) e con i distrattori (oggetti inutili nell'inventario).

I protocolli/topologie che ho utilizzato in questi esperimenti sono stati: Completamente connesso (tutti leggono i messaggi di tutti), Stella (c'è un nodo centrale che fa da intermediario tra i vari agenti), ed alcune varianti del completamente connesso dove condividono solo i risultati delle combinazioni, solo i successi o solo i fallimenti.

Come 'baseline' di confronto ho usato queste, dove la configurazione topologica/protocollo resta uguale: gli stessi agenti senza collegamenti (team che non comunica), un agente singolo con lo stesso numero di turni, un agente singolo con il budget di token dell'intera squadra, una squadra muta con temperature diverse per agente. 

Il successo di una squadra significa che almeno un agente ha creato l'obiettivo.

Per le run ho utilizzato sempre il cluster giano, in particolare ho cercato di runnare il più possibile sulle rtx 2080 (meno occupate in generale), ma per molte cose ho dovuto usare le L40, tipo per esperimenti multi-modello, o Gemma che ha bisogno dei bfloat, che altrimenti va in overflow. In ogni caso, ogni run è riproducibile dai config.

= Primo test

*Obiettivo:* capire quali modelli e quali impostazioni del compito fossero utilizzabili (gli llm riescono a capire la task e rispondere correttamente?). 

*Configurazione:* 10 modelli × 3 protocolli (6 agenti isolati, 6 completamente connessi, stella con 3) × 4 impostazioni (profondità 1 o 2 × 0 o 3 distrattori) × 6 repliche × 3 versioni, temperatura 1.0

#figure(
  table(columns: (auto, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), align: (left, right, right, right, right, right, right),
    rule,
    [Modello], [Agente singolo], [C. conn. muti], [C. conn. comun.], [Stella muti], [Stella comun.], [Risposte rifiutate],
    thin,
    ..for (m, v) in d.pilot { (NAME.at(m), p(v.one), p(v.fc_mute), p(v.fc_talk), p(v.st_mute), p(v.st_talk), f(v.refused)) },
    rule),
  caption: [Percentuale di successo per modello e percentuale di risposte rifiutate dal parser.],
) <tab-pilot>

*Analisi dei risultati*
- La comunicazione non ha aiutato in modo significativo nessun modello, e i casi più netti vanno nella direzione opposta: nel completamente connesso Gemma 3-4B scende dal 71% al 46% e SmolLM2-360M dal 46% al 29%. Solo SmolLM2-1.7B sale (dal 54% al 62%)
- Il guadagno di una squadra segue la diversità dei suoi agenti: gli agenti Qwen3 si comportano quasi come copie (ridondanza 0,76–0,95) e in squadra guadagnano poco (Qwen3-8B: 54% da solo, 58% in squadra). Llama 3.2 e SmolLM2 sono i più vari (ridondanza 0,50–0,66) e guadagnano di più: Llama 3.2-3B passa dal 17% al 46–62%
- Llama 3.2 e SmolLM2 si vedevano rifiutare il 59–76% delle risposte: copiavano l'esempio svolto nel prompt (centinaia di risposte parlano di un 'cyborg', che era nel prompt di esempio ma non nel task) e giocavano al Little Alchemy originale ('stone', 'water') invece che con il proprio inventario
- Due delle quattro impostazioni erano o vicino al 10% o al 90% (profondità 1 senza distrattori 92–100%, profondità 2 con 3 distrattori 8–13%), da allora uso solo le due intermedie
- Il 44% delle run era un duplicato esatto di altre run: il framework ora esegue una sola volta ogni configurazione distinta, ho anche corretto una metrica di fine run che premiava le squadre piccole

= Prompt v2

*Obiettivo:* eliminare problemi con la copia dell'prompt di esempio. Il prompt v2 presenta l'esempio come un gioco diverso e chiede di usare solo gli oggetti del proprio inventario, nient'altro cambia. 6 modelli sugli stessi obiettivi del primo test, confrontati run per run.

#figure(
  table(columns: (auto, 1fr, 1fr, 1fr, 1fr), align: (left, right, right, right, right),
    rule,
    [Modello], [Rifiutate v1 (%)], [Rifiutate v2 (%)], [Successo v1 (%)], [Successo v2 (%)],
    thin,
    ..for (m, v) in d.v2 { (NAME.at(m), f(v.refused_v1), f(v.refused_v2), f(v.solved_v1), f(v.solved_v2)) },
    rule),
  caption: [Prompt v1 vs Prompt v2],
) <tab-v2>

*Analisi dei risultati*
Le risposte rifiutate calano molto per Llama 3.2-3B (dal 59% al 22%) e SmolLM2-1.7B, poco per SmolLM2-360M. Llama 3.2-3B sale dal 38% al 54% di successo, vicino a Qwen3-4B (62%, invariato). Da qui in poi uso sempre il v2 e SmolLM2 resta inaffidabile quindi viene escluso dagli esperimenti successivi.

= Esperimento principale

*Goal:* misurare con dati sufficienti l'effetto della comunicazione. 

*Configurazione:* Qwen3-4B, Qwen3-8B, Gemma 3-4B, Llama 3.2-3B × completamente connesso (6 agenti) e stella (3) × 2 impostazioni (profondità 1 con 3 distrattori, profondità 2 senza) × 20 obiettivi × 5 versioni.

#figure(image("figures/main.svg", width: 100%),
  caption: [Percentuale di successo della squadra muta vs con comunicazione per ogni modello]) <fig-main>

#figure(
  table(columns: (auto, 0.9fr, 1.6fr, 0.9fr, 1.6fr, 0.9fr, 1.3fr), align: (left, right, right, right, right, right, right),
    rule,
    [Modello], [C. conn. muti], [Comunicazione − muti], [Stella muti], [Comunicazione − muti], [Agente singolo], [Ripete un fallimento (muti → com.)],
    thin,
    ..for m in (..M4, "all") { let e = d.main.at(m); (NAME.at(m), p(e.fully_connected.all_independent), ci(e.fully_connected.talk_minus_mute),
      p(e.star.all_independent), ci(e.star.talk_minus_mute), p(e.one), {let b = d2.adopt.main.fully_connected.at(if m == "all" { "pooled" } else { m }).blind_adoption; f(calc.round(b.sil)) + " → " + f(calc.round(b.talk))}) },
    rule),
  caption: [Esperimento principale: successo (%) e differenze appaiate nei vari tipi + 'Ripete un fallimento' (completamente connesso): percentuale di azioni in cui un agente gioca una coppia che un compagno ha appena provato senza successo; per la squadra muta è contata su ciò che avrebbe ricevuto (le azioni dei compagni nel turno prima, @sec-baseline). Nella v1 la colonna riportava solo il valore con la comunicazione ("Seguiti alla cieca")],
) <tab-main>

*Analisi dei risultati*
- La comunicazione con 'completamente connesso' peggiora la squadra per ogni modello, da −5 (Llama) a −12,5 punti (Qwen3-4B e Gemma), −9,4 in media. Anche i livelli in modalità singola sono molto diversi: Llama è il migliore in squadra (75% da muti) pur essendo il peggiore da solo (38%).
- Nella v1 scrivevo che Qwen3-4B e Qwen3-8B "seguono alla cieca" il 42–45% dei suggerimenti ricevuti (Gemma 15%, Llama 12%). Il confronto con la squadra muta lo ridimensiona (@sec-baseline): gli agenti Qwen muti ripetono il fallimento di un compagno già nel 31–43% delle azioni, perché giocano comunque le stesse coppie; la comunicazione aggiunge +11 punti per Qwen3-4B e +4 per Qwen3-8B, con intervalli che includono lo 0. Resta il calo dei percorsi distinti esplorati, misurato in entrambe le condizioni: Gemma da 0,72 a 0,55, i Qwen da 0,53 a 0,40–0,45, quasi niente per Llama (da 0,80 a 0,78).
- Comunicazione con 'Stella' è neutra in media (+1,2), ma con effetti opposti: Qwen3-4B +10 [+2,5 - +20], Gemma +5, Qwen3-8B 0, Llama −10 [−22,5 - 0]. 
Nota: L'hub scrive pochi messaggi (2,5 per run).
- Il single agent con il token budget della squadra batte i sei agenti che comunicano: per Gemma (+12,5), Qwen3-4B e Qwen3-8B (+7,5), non per Llama (0), e rispetto ai sei agenti muti è pari o poco sotto [-5 - 0].
Nota: il fatto che gioca più a lungo può aver influenzato (17 turni in media).
- Il costo nel completamente connesso costa dal 41% (Llama) al 65% (Qwen3-4B) di token in più per run, e quasi il doppio per obiettivo risolto.
- Sperimentando con temperature diverse (0.4–1.3): danneggiano Llama (−12,5 [−22,5 - −2,5]), per gli altri da −2,5 a +2,5.

= Follow-up: struttura, dimensione e canali

*Obiettivo:* dall'esperimento precedente, non era chiaro se i risultati fossero più dovuti alla struttura/topologia (fully-connected/stella) o la dimensione (3/6 agenti) e non diceva da quale canale venisse l'effetto gregge (tipico di Qwen).

*Configurazione:* Qwen3-4B, Gemma 3-4B, Llama 3.2-3B × 6 protocolli × le stesse impostazioni, obiettivi e versioni; temperature centrate su 1,0 (0,7, 1,0, 1,3).

#figure(image("figures/followup.svg", width: 82%),
  caption: [Comunicazione squadra muta per protocollo e modello]) <fig-followup>

- Il completamente connesso a 6 peggiora per tutti (da −10 a −12,5), a 3 agenti dipende dal modello (Llama −12,5, Gemma −7,5, Qwen3-4B −2,5). La stella è neutra per tutti, a 3 e a 6 agenti. La causa è quindi più dovuta alla struttura, non la dimensione.
- I due canali danneggiano modelli diversi: condividere solo i risultati danneggia solo Llama (−12,5 [−22,5 - −2,5]), che rifà di più quello che hanno fatto i compagni (ma anche Gemma lo fa, senza perdere: @sec-baseline), condividere solo i messaggi danneggia di più Gemma (−10) che Qwen e Llama (−5).
- Lo sweep di temperature centrate su 1.0 (invece che 0.8 come prima) non cambia nulla (da −5 a +2,5), e mostrare il budget all'agente singolo come aggiunta al prompt nemmeno.

#figure(image("figures/team_size.svg", width: 82%),
  caption: [Vantaggio di 6 agenti su 3, per modello]) <fig-size>

- Il vantaggio di una squadra più grande è quasi tutto di Llama, i cui agenti sono i più diversi (seguito con 12 agenti e la confidenza dei modelli nella @sec-conf): da muti 6 agenti battono 3 di 15 punti [+5 - +27,5] nel completamente connesso e di 10 nella stella. Per Qwen3-4B 6 e 3 agenti muti hanno lo stesso esito su ogni obiettivo, per Gemma +2,5. Con la comunicazione il vantaggio sparisce per Qwen e Gemma, si riduce per Llama nella stella (+5) e resta nel completamente connesso (+17,5).

= Confronto con agenti casuali

*Obiettivo:* tarare i risultati dei modelli rispetto a un puro random agent. 

*Configurazione:* agenti che scelgono una coppia del proprio inventario a caso (e una variante che non ripete coppie già provate né segnalate come fallite dai compagni) × 5 protocolli × le stesse impostazioni × 200 obiettivi.

#figure(image("figures/random.svg", width: 100%),
  caption: [Squadre LLM di 6 agenti (mute e con comunicazione) e agente singolo, per modello, contro 6 agenti casuali e un agente casuale]) <fig-random>

- A profondità 1, 6 agenti casuali risolvono l'85%: come le squadre LLM mute (75–100% secondo il modello). La conoscenza dei modelli paga per un agente singolo: 60–70% contro il 25% di un agente casuale.
- A profondità 2 i casuali risolvono il 67%. Le squadre LLM mute vanno dal 60% (Gemma) al 50% (Llama) fino al 30% e 25% (Qwen3-8B e Qwen3-4B), e con la comunicazione scendono ancora (dal 15% al 50%).
- I modelli esplorano male: a profondità 2 un agente singolo ripete una coppia già provata nel 46–49% dei turni con Qwen e Llama, nel 21% con Gemma, contro le istruzioni.
- Per gli agenti casuali (che ignorano ripetizioni e fallimenti degli altri) condividere i fallimenti aiuta molto (80,5% contro 64% a profondità 2), per gli LLM no.

*NOTA:* tutti gli agenti vedono lo stesso inventario e lo stesso obiettivo, quindi la comunicazione non ha nulla da trasmettere oltre a chi prova cosa. Ha quindi senso provare a far comunicare degli indizi 'pre-made' che diano sempre un informazione utile aggiunta, per vedere se gli altri agenti riescono a trarne beneficio.

= Scambio di Note Private Custom

*Obiettivo:* dare alla comunicazione qualcosa da trasmettere di utile e nuovo. 

*Configurazione:* ogni agente riceve 2 note private, cioè ricette vere visibili solo a lui. Con le note divise le due ricette del percorso verso l'obiettivo vanno a due agenti diversi e le altre note sono ricette fuori percorso (esche), nelle altre condizioni tutti hanno entrambe le ricette, oppure nessuno ha note. Un agente singolo riceve sempre entrambe. Siccome la task usata fino ad ora sarebbe stata troppo semplice con questo setting, viene resa più difficile impostando depth=2 e distractors=6, e mi assicuro non ci siano "shortcut" ovvero oggetti di stage 2 ottenibili con solo oggetti di stage 0.
Qwen3-4B, Gemma 3-4B, Llama 3.2-3B e agenti casuali × 5 protocolli × profondità 2 con 6 distrattori (9 oggetti, 45 coppie) × 20 obiettivi.

#figure(
  table(columns: (auto, auto, 1fr, 1fr, 1fr, 1fr, 1fr), align: (left, left, right, right, right, right, right),
    rule,
    [Modello], [Note], [Agente singolo], [C. conn. muti], [C. conn. comun.], [Stella comun.], [Solo fallimenti],
    thin,
    ..for m in (..M3, "mock_norepeat") { for h in ("none", "split", "all") { let v = d.hints.at(m).at(h)
      (NAME.at(m), ("none": "nessuna", "split": "divise", "all": "tutti").at(h), p(v.one), p(v.fc_mute), p(v.fc_talk), p(v.st_talk), p(v.fail_talk)) } },
    rule),
  caption: [Note private: successo (%) per modello],
) <tab-hints>

*Analisi dei risultati*
- Senza note quasi nessuno risolve (0–19%). Con le note divise le squadre risolvono circa un quarto degli obiettivi con o senza comunicazione, per ogni modello (Qwen3-4B dal 19% al 25%, Gemma dal 25% al 31%, Llama 25% e 25%).
- Un agente singolo con entrambe le ricette risolve il 50% (Qwen3-4B, Llama) o l'81% (Gemma), una squadra muta in cui tutti le hanno l'81–94%. L'informazione è nella squadra, ma non viene messa insieme.
- Dai log: chi ha la nota la menziona di rado (la ricetta dell'intermedio nel 6–11% dei suoi messaggi) e spesso non la usa nemmeno lui. Gli altri la provano raramente, e le esche assorbono il 27–40% dei turni.
- Condividere solo i fallimenti non aiuta gli LLM: il 20% delle loro azioni ripete una coppia che un compagno ha appena segnalato come fallita.

= Comunicare e usare le note

*Obiettivo:* confermare il risultato su 40 nuovi obiettivi senza scorciatoie e distinguere due fallimenti: chi ha la nota non pensa a comunicarla, oppure chi la riceve non sa usarla?

*Configurazione:* note divise con esche, divise senza esche, tutti con entrambe, completamente connesso e stella. Poi due istruzioni aggiunte al prompt per un maggior sfruttamento delle ricette:
- per i detentori: "The other players do not know your notes: use your message to tell them what your notes say.";
- per tutti: "Recipes the other players tell you from their notes are true: when one helps make the target, use it."
Infine le stesse celle con Qwen3-8B, per vedere se un modello più capace riesce dove i 4B falliscono.

#figure(image("figures/hints2.svg", width: 100%),
  caption: [Note divise, completamente connesso: successo (%) per condizione e modello. A destra, in grigio, le baselines con tutta l'informazione in una testa o in tutte.]) <fig-hints2>

#figure(
  table(columns: (auto, auto, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr), align: (left, left, right, right, right, right, right, right),
    rule,
    [Modello], [Note], [Muti], [Comun.], [\+ condividi], [\+ usa], [1 agente, entrambe], [Stella comun.],
    thin,
    ..for m in M4 { for (k, lab) in (("True", "divise + esche"), ("False", "divise")) { let v = d.hints2.at(m).at(k)
      (NAME.at(m), lab, p(v.fc_mute), p(v.fc_talk), p(v.share), p(v.use), p(v.one), p(v.st_talk)) } },
    thin,
    ..for m in M4 { let v = d.hints2.at(m).all
      (NAME.at(m), "tutti", p(v.fc_mute), p(v.fc_talk), "–", "–", p(v.one), p(v.st_talk)) },
    rule),
  caption: [Successo (%) con note private per modello e condizione],
) <tab-hints2>

*Analisi Risultati*

- Il risultato si conferma per i 4B: Con le note divise e le esche, la comunicazione senza istruzioni cambia poco e in direzioni diverse. Un agente con entrambe le ricette risolve il 75%, 78% e 57%, tutti con entrambe il 90–92%.
- L'istruzione a condividere funziona dal lato di chi parla, non di chi ascolta: Il successo sale per tutti (Qwen3-4B +22, Gemma +12, Llama +10 punti), ma la squadra resta sotto quella in cui tutti hanno le note.

#figure(image("figures/tell_receive.svg", width: 92%),
  caption: [Chi comunica e chi usa, quota dei detentori che nominano la ricetta dell'intermedio nel primo messaggio (asse x) e quota dei riceventi che la giocano all'azione successiva (asse y), senza istruzione (vuoto) e con l'istruzione a condividere (pieno).]) <fig-tell>

- Con l'istruzione i detentori nominano la ricetta quasi sempre con Qwen (97%), spesso con Gemma (62%, e 100% senza esche), meno di una volta su due con Llama (30–47%).
- Chi la riceve la gioca all'azione successiva poco e in modo diverso per modello: Qwen3-4B 12–21%, Llama 8–27%, Gemma 4%. Gemma comunica le note ma quasi non usa quelle ricevute.
- L'istruzione a usare non migliora nessun modello (con le esche −5 per tutti, senza: Qwen +8, Gemma −12, Llama −8, nessuno significativo), e le quote di uso restano le stesse. Il problema non è di fiducia.
- Le esche costano a Gemma e Llama (da +10 a +20 punti senza esche), quasi nulla a Qwen. Con l'istruzione i detentori comunicano anche le esche (57% dei messaggi).
- Quando tutti hanno entrambe le ricette, la comunicazione peggiora la squadra per ogni modello (da −5 a −10), più agenti muti invece aiutano, soprattutto chi da solo segue peggio le note (+10 Qwen, +20 Gemma, +35 Llama sull'agente singolo).

Qwen3-8B mette insieme le note comunicando: È il primo risultato positivo della comunicazione. Con le note divise +27,5 punti [+12,5 - +45] nel completamente connesso (dal 20% al 47,5%) e +25 nella stella. Con l'istruzione a condividere risolve il 72,5%, quanto un agente con entrambe le ricette (67,5%). Già senza istruzioni i suoi detentori nominano la ricetta finale nel primo messaggio nel 57–60% dei casi e i suoi riceventi giocano la ricetta dell'intermedio nel 40–51% dei casi. Le esche non lo danneggiano. Da solo o in una squadra muta non è migliore di Qwen3-4B (−7,5 e −2,5 punti): tutto il suo vantaggio viene dalla comunicazione. È però un solo modello su 40 obiettivi. *Aggiornamento (v2):* su 80 obiettivi il risultato regge (@sec-big), ma senza istruzione il guadagno passa dai risultati condivisi e non dai messaggi (@sec-canali).

= Analisi di un Problema Ricorrente con la Reiterazione di un Oggetto Intermedio

*Obiettivo:* capire perché quando ogni agente ha già entrambe le ricette e non c'è nulla da mettere insieme, la comunicazione nel completamente connesso dovrebbe essere innocua, ed invece abbassa il successo per tutti i modelli: Qwen3-8B −25 punti (dall'87,5% al 62,5%), Gemma −10, Qwen3-4B e Llama −7,5.

*Configurazione:* lettura dei log delle run perse da Qwen3-8B, il caso più marcato, poi, per ogni modello, la quota delle azioni che rifanno l'oggetto intermedio quando l'agente lo ha già creato, nel completamente connesso e nella stella, da muti e con comunicazione.

#figure(image("figures/remake.svg", width: 100%),
  caption: [Tutti con entrambe le ricette: quota delle azioni che rifanno l'oggetto intermedio dopo averlo già creato, squadra muta (vuoto) e con comunicazione (pieno)]) <fig-remake>

- Nel caso di Qwen3-8B: Negli 11 obiettivi persi tutte le 264 azioni della squadra (6 agenti × 4 turni) sono la ricetta dell'intermedio: ogni agente lo crea al primo turno e lo rifà nei tre successivi (198 ripetizioni), anche se ce l'ha già nell'inventario. Il secondo passo non arriva mai, mentre i messaggi ripetono "Let's make explosion first!".
- Succede a tutti i modelli, già da muti: Le azioni che rifanno l'intermedio sono il 60% per Qwen3-8B, il 51% per Llama, il 29% per Qwen3-4B e il 17% per Gemma.
- Nel completamente connesso la comunicazione peggiora il problema: Le ripetizioni salgono per Gemma (dal 17% al 48%), Qwen3-8B (dal 60% all'80%) e Qwen3-4B (dal 29% al 43%), per Llama restano al 52%.
- Nella stella dipende dal modello: Per Qwen3-8B l'hub fa avanzare gli spoke: le ripetizioni scendono dal 64% al 34% e il successo sale al 95%, la cella migliore dello studio. Per gli altri no: Gemma sale dal 3% al 29%, Qwen3-4B resta al 23%, Llama scende appena (dal 51% al 44%).

Risultato: rifare l'oggetto intermedio è un modo di fallire comune a tutti i modelli testati: gli agenti perdono il filo dei propri progressi e rieseguono il primo passo del piano scritto nelle note. Nel completamente connesso i messaggi che ripetono il piano ("prima fai X") rafforzano l'errore, e questo spiega in buona parte perché la comunicazione abbassi il successo quando tutti hanno le note. Potrebbe spiegare anche perché un agente singolo con entrambe le ricette fallisca ancora dal 20% (Qwen3-4B) al 45% (Llama) dei casi, ma sull'agente singolo non è stato misurato. Il seguito è nella @sec-loop: segnare nel prompt gli oggetti creati rompe il ciclo per Qwen, cambiare l'esempio no.

= Modelli più grandi (Gemma 3-12B e Qwen3-8B) su 80 obiettivi <sec-big>

*Obiettivo:* capire se il risultato di Qwen3-8B dipende dalla dimensione o dalla famiglia, e se regge su più obiettivi (80 in totale).

*Configurazione:* le celle con note private della sezione precedente (note divise con e senza esche, tutti con entrambe, completamente connesso e stella) con e senza l'istruzione a condividere. Gemma 3-12B su 40 obiettivi, Qwen3-8B su 80; in tabella anche i due 4B sugli stessi 40 obiettivi. Da qui in poi, accanto all'intervallo al 95%, riporto in grigio gli obiettivi vinti/persi nel confronto appaiato.

#small(figure(
  table(columns: (auto, auto, 1fr, 1fr, 1fr, 1fr, auto, auto), align: (left, left, right, right, right, right, right, right),
    rule,
    [Modello], [Note], [Muti], [Comun.], [\+ condividi], [1 agente, entrambe], [Comun. − muti], [Condividi − comun.],
    thin,
    ..for m in ("qwen3-4b", "gemma3-4b", "qwen3-8b", "gemma3-12b") { for (k, lab) in (("True", "divise + esche"), ("False", "divise")) { let v = d2.big.at(m).at(k)
      (NAME2.at(m), lab, p(v.mute), p(v.talk), p(v.share), p(v.one), cs(v.talk_minus_mute), cs(v.share_minus_talk)) } },
    thin,
    ..for m in ("qwen3-4b", "gemma3-4b", "qwen3-8b", "gemma3-12b") { let v = d2.big.at(m).all
      (NAME2.at(m), "tutti", p(v.mute), p(v.talk), "–", "–", cs(v.talk_minus_mute), "–") },
    rule),
  caption: [Note private, completamente connesso: successo (%) e differenze di punti (Qwen3-8B su 80 obiettivi, gli altri su 40)],
)) <tab-big>

*Risultati.* Su 80 obiettivi il risultato di Qwen3-8B regge con intervalli più stretti, e il confronto con Gemma 3-12B mostra che dipende da due capacità distinte: comunicare di propria iniziativa è una caratteristica della famiglia Qwen (Gemma 3-12B senza istruzione non lo fa), mentre usare ciò che si riceve cresce con la dimensione, tanto che con l'istruzione Gemma 3-12B gioca quasi sempre la ricetta ricevuta e risolve quanto un agente con tutte le note. Quando invece tutti hanno le note, il ciclo dell'intermedio colpisce anche i modelli grandi, e nella stella l'esito dipende dall'hub: quello di Qwen3-8B fa avanzare gli spoke, quello di Gemma 3-12B ripete il piano e fa danno.

Resta da capire quanta parte di questi successi venga dall'indovinare le ricette grazie a dati di training relativi a Little Alchemy (@sec-review, @sec-nomi).

= Fix del loop della ricetta intermedia <sec-loop>

*Obiettivo:* gli agenti rifanno l'intermedio che hanno già. Due ipotesi: non si accorgono di cosa hanno creato (l'inventario è una lista in cui nulla lo distingue), oppure imitano l'esempio del prompt, che mostra solo il primo passo di un piano a due passi.

*Configurazione:* tutti con entrambe le ricette (con esche), gli stessi 40 obiettivi. (a) Una riga sotto l'inventario: "Items you made (already in your inventory): ...". (b) Prompt v3: il v2 più lo stesso esempio un turno dopo, con l'intermedio già nell'inventario e la risposta che gioca il secondo passo.

#small(figure(
  table(columns: (auto, auto, 1fr, 1fr, auto, 1fr), align: (left, left, right, right, right, right),
    rule,
    [Modello], [Squadra], [Senza riga], [Con riga], [Con − senza], [Ripetizioni (%)],
    thin,
    ..for m in M4 { for v in ("all_independent", "base", "one_agent") { let e = d2.made.at(m).at(v)
      (NAME2.at(m), VER.at(v), p(e.at("without")), p(e.at("with")), cs(e.diff), [#f(e.remake_without) → #f(e.remake_with)]) } },
    rule),
  caption: [(a) La riga con gli oggetti creati, completamente connesso: successo (%), differenza appaiata e quota delle azioni che rifanno l'intermedio già creato.],
)) <tab-made>

#small(figure(
  table(columns: (auto, auto, 1fr, 1fr, auto, 1fr), align: (left, left, right, right, right, right),
    rule,
    [Modello], [Squadra], [Prompt v2], [Prompt v3], [v3 − v2], [Ripetizioni (%)],
    thin,
    ..for m in ("qwen3-8b", "gemma3-12b", "gemma3-4b", "llama3.2-3b") { for v in ("all_independent", "base", "one_agent") { let e = d2.ex2.at(m).at(v)
      (NAME2.at(m), VER.at(v), p(e.v2), p(e.v3), cs(e.diff), [#f(e.remake_v2) → #f(e.remake_v3)]) } },
    rule),
  caption: [(b) L'esempio che gioca il secondo passo (prompt v3), completamente connesso: successo (%), differenza appaiata e ripetizioni dell'intermedio.],
)) <tab-ex2>

*Risultati.* Il ciclo non dipende dall'esempio, ma dal fatto che gli agenti Qwen non riconoscono di avere già l'intermedio: basta dirglielo con la riga degli oggetti creati perché Qwen3-8B passi dal 62,5% al 92,5% e le ripetizioni si dimezzino, mentre cambiare l'esempio quasi non le tocca. Per questo la riga resta negli esperimenti futuri, e con i nomi inventati diventa ancora più importante (@sec-made2).

Gemma e Llama, però, continuano a ripetere anche con la riga, quindi per loro il ciclo deve avere un'altra causa.

*Da provare.* Una versione più forte della riga per Gemma e Llama, che segni l'intermedio direttamente nell'inventario o dica esplicitamente quale passo del piano manca.

= Squadre miste

*Obiettivo:* la diversità tra famiglie di modelli aiuta come quella tra gli agenti di Llama?

*Configurazione:* squadre con Qwen3-4B, Gemma 3-4B e Llama 3.2-3B a turno (due agenti per famiglia nel completamente connesso, uno per famiglia nella stella), sulle impostazioni principali (20 obiettivi per impostazione) e sulle note private (40 obiettivi).

*Risultati.* La diversità tra famiglie non aggiunge niente a quella che Llama ha già da solo: da mute le squadre miste risolvono quanto ci si aspetta da agenti indipendenti e non più di una squadra di soli Llama. Con la comunicazione perdono meno, ma perché i loro agenti si somigliano meno già da muti, non perché si imitino meno (@sec-baseline).

Gli intervalli restano larghi, e il guadagno nella stella con le note divise (+17,5) potrebbe dipendere solo dall'hub, che è sempre Qwen.

= Revisione critica dei risultati <sec-review>

Prima dei nuovi esperimenti ho riletto log e numeri delle sezioni precedenti cercando errori e spiegazioni alternative. Sono emersi quattro problemi:
+ *Messaggi persi:* il framework scartava il messaggio di un turno se l'azione veniva rifiutata (per esempio una combinazione con un oggetto che l'agente non ha ancora). Succedeva soprattutto al detentore della ricetta finale, che prova a giocarla prima che l'intermedio esista: per Gemma 3-4B si perdeva fino al 53% dei messaggi che la nominavano. Ho aggiunto un'opzione che pubblica comunque il messaggio.
+ *Due canali:* nel completamente connesso ogni combinazione riuscita viene mostrata a tutti, quindi la ricetta dell'intermedio può arrivare con i risultati anche senza messaggi. Le analisi precedenti contavano solo i messaggi.
+ *Una fuga nelle note divise:* le squadre mute risolvono il 20–50% anche con le note divise, perché chi ha la ricetta dell'intermedio spesso indovina quella finale (i modelli conoscono Little Alchemy). Il confronto "comunicazione − muti" sottostima quindi quello che la comunicazione mette insieme, e confonde la dimensione del modello con la sua memoria del gioco.
+ *L'esempio nel prompt* mostra solo il primo passo di un piano a due passi: una possibile causa del ciclo dell'intermedio (verificata nella @sec-loop).

Sul piano statistico: alcuni intervalli bootstrap che escludono lo 0 si basano su pochissimi obiettivi discordanti (per esempio 4 vinti e 0 persi) e non passano un test del segno esatto (p = 0,13). Da qui in poi riporto anche gli obiettivi vinti/persi, e tratto come esplorativi gli effetti per singolo modello con pochi obiettivi discordanti.

= Messaggi persi: l'informazione arriva, il successo cambia poco

*Configurazione:* le squadre con l'istruzione a condividere (note divise, completamente connesso) rifatte pubblicando anche i messaggi dei turni rifiutati; stessi 40 obiettivi.

#small(figure(
  table(columns: (auto, auto, 1fr, 1fr, auto, 1fr, 1fr), align: (left, left, right, right, right, right, right),
    rule,
    [Modello], [Note], [Condividi], [\+ pubblica], [Differenza], [Riceventi informati (su 5)], [La giocano dopo (%)],
    thin,
    ..for m in ("qwen3-4b", "gemma3-4b", "qwen3-8b") { for (k, lab) in (("True", "divise + esche"), ("False", "divise")) { let e = d2.pub.at(m).at(k)
      (NAME2.at(m), lab, p(e.share), p(e.pub), cs(e.diff), [#f2(e.told_share) → #f2(e.told_pub)], [#f(e.play_share) → #f(e.play_pub)]) } },
    rule),
  caption: [Pubblicare i messaggi dei turni rifiutati: successo (%), differenza appaiata, compagni che ricevono la ricetta finale da chi la detiene, e quota di chi la gioca all'azione successiva quando può.],
)) <tab-pub>

*Risultati.* L'errore era reale ma non spiegava nulla: pubblicando i messaggi persi la ricetta raggiunge quasi tutti, eppure il successo non cambia in modo significativo. Il limite dei 4B resta quindi l'uso di ciò che ricevono, e il confronto tra dimensioni della @sec-big rimane valido.

= Quale canale porta l'informazione <sec-canali>

*Obiettivo:* capire se il guadagno di Qwen3-8B viene dai messaggi o dai risultati condivisi.

*Configurazione:* note divise con esche, Qwen3-8B e Gemma 3-12B, completamente connesso con solo i risultati oppure solo i messaggi, e solo i messaggi con l'istruzione a condividere; confronto con le squadre mute e con entrambi i canali sugli stessi 40 obiettivi.

#figure(image("figures/v2_channels.svg", width: 90%),
  caption: [Successo (%) per canale. A destra della linea tratteggiata, con l'istruzione a condividere.]) <fig-channels>

*Risultati.* Senza istruzione il guadagno di Qwen3-8B passa dai risultati condivisi e non dai messaggi: il detentore della ricetta finale vede che un compagno ha creato l'intermedio e gioca la propria nota, mentre i messaggi da soli non bastano perché la ricetta finale arriva a chi non ha ancora l'intermedio e non può usarla. Con l'istruzione a condividere il flusso si inverte, i messaggi portano quasi tutto e a risolvere è chi ha l'intermedio e riceve la ricetta finale. In entrambi i casi una ricetta serve solo a chi è nello stato giusto per giocarla, per cui contano il destinatario e il momento (come confermato nella @sec-cf).

= Oggetti con nomi inventati <sec-nomi>

*Obiettivo:* con le note divise nessun agente dovrebbe poter risolvere da solo, perché ognuno conosce solo una delle due ricette del percorso. Con i nomi veri, però, le squadre mute risolvevano comunque il 20–50% degli obiettivi: chi ha la ricetta dell'intermedio spesso indovina anche quella finale, perché i modelli conoscono le ricette di Little Alchemy (@sec-review). Questo successo non dipende dalla comunicazione, e falsa il confronto con le squadre che comunicano. Con nomi inventati nessuna ricetta si può indovinare, quindi con le note divise l'unico modo di risolvere è che gli agenti mettano insieme le proprie note.

*Configurazione:* gli stessi obiettivi e le stesse note, ma ogni oggetto ha un nome inventato ('philosophy' + 'rivulet' = 'small' diventa 'vidob' + 'defeseg' = 'zonut'), e il prompt non parla più di intuizione del mondo reale. Qwen3-4B, Qwen3-8B, Gemma 3-4B e Gemma 3-12B nelle stesse condizioni (muti, comunicazione, istruzione a condividere, agente singolo, tutti con entrambe); i messaggi dei turni rifiutati vengono pubblicati.

#figure(image("figures/v2_renamed.svg", width: 100%),
  caption: [Note divise con esche, completamente connesso: successo (%) con i nomi veri e con i nomi inventati, sugli stessi obiettivi e note.]) <fig-renamed>

#small(figure(
  table(columns: (auto, 1fr, 1fr, 1fr, 1fr), align: (left, right, right, right, right),
    rule,
    [Modello], [Comun. − muti], [Condividi − comun.], [Inventati − veri: comun.], [Inventati − veri: condividi],
    thin,
    ..for m in ("qwen3-4b", "qwen3-8b", "gemma3-4b", "gemma3-12b") { let e = d2.renamed.at(m)
      (NAME2.at(m), cs(e.talk_minus_mute), cs(e.share_minus_talk), cs(e.renamed_minus_real.talk), cs(e.renamed_minus_real.share)) },
    rule),
  caption: [Nomi inventati, note divise: differenze appaiate (punti), e confronto con gli stessi obiettivi a nomi veri.],
)) <tab-renamed>

*Risultati.* Con i nomi inventati nessun agente riesce più a indovinare la ricetta che non ha: le squadre mute con le note divise risolvono lo 0% degli obiettivi, come gli agenti casuali, e tutto quello che risolvono le squadre che comunicano viene dalle note messe insieme. Così si vede l'effetto reale della comunicazione: mette insieme le note per tutti i modelli tranne Gemma 3-4B (Qwen3-8B +45 punti, Qwen3-4B +35, senza obiettivi persi), e con l'istruzione Qwen3-8B supera sia un agente con tutte le ricette sia una squadra muta in cui tutti le hanno. Con i nomi veri una parte dei risultati era quindi memoria del gioco, che nascondeva il guadagno di Qwen3-4B e gonfiava quello di Gemma 3-12B senza istruzione. La dimensione serve soprattutto a usare le ricette ricevute più che a dirle spontaneamente, mentre Gemma 3-4B dice poco e usa poco e non mette insieme quasi nulla. Il prezzo dei nomi inventati è che il ciclo dell'intermedio peggiora per Qwen, perché con 'zonut' nell'inventario non si capisce, come invece con 'small', che il passo successivo è ora possibile; questo trascina giù l'agente singolo e la squadra in cui tutti sanno tutto.

Restano due domande, entrambe affrontate nella @sec-made2: il vantaggio sull'agente singolo regge a parità di calcolo, visto che la squadra gioca sei volte più azioni, e il crollo di Qwen è davvero il ciclo?

= Confidenza e dimensione della squadra <sec-conf>

*Obiettivo:* Ipotesi: Una squadra più grande aiuta un modello solo quando è incerto (giusto per esempio una volta su tre, così uno dei sei agenti trova la risposta), non quando sbaglia o indovina "con sicurezza".

*Configurazione:* (a) dalle squadre mute già fatte: i sei agenti ricevono lo stesso primo prompt, quindi le loro sei prime risposte sono campioni della stessa distribuzione; (b) 12 agenti muti sulle impostazioni principali (i primi sei rigiocano esattamente i sei agenti già fatti, quindi 12 − 6 misura cosa aggiungono i sei nuovi); (c) la probabilità che il modello assegna alla combinazione scelta, registrata durante le nuove run e ricalcolata per le vecchie (circa 5.900 run di quattro modelli). Ricalcolo e registrazione coincidono (correlazione 0,996).

#figure(image("figures/v2_size.svg", width: 100%),
  caption: [A sinistra, successo delle squadre mute per numero di agenti (impostazioni principali, 40 obiettivi). A destra, per ogni obiettivo, probabilità media della prima combinazione e quota dei 12 agenti che giocano la coppia più comune.]) <fig-size2>

#small(figure(
  table(columns: (auto, 1fr, 1fr, 1fr, 1fr, auto, auto, 1fr, 1fr, 1fr, 1fr), align: (left, right, right, right, right, right, right, right, right, right, right),
    rule,
    [Modello], [1], [3], [6], [12], [12 − 6], [12 − 3], [P giusta], [P errata], [AUROC], [ρ],
    thin,
    ..for m in M3 { let e = d2.size.at(m)
      (NAME2.at(m), p(e.at("1")), p(e.at("3")), p(e.at("6")), p(e.at("12")), cs(e.at("12-6")), cs(e.at("12-3")),
       f2(e.conf.p_right), f2(e.conf.p_wrong), f2(e.conf.auroc), f2(e.conf.rho_agreement)) },
    rule),
  caption: [Successo (%) con 1, 3, 6 e 12 agenti muti; probabilità media della prima combinazione quando è giusta e quando è errata; AUROC (0,5 = non distingue); ρ: correlazione per obiettivo (Spearman) tra probabilità e accordo tra agenti.],
)) <tab-size>

*Risultati.* L'ipotesi regge in una forma precisa: una squadra guadagna in proporzione a quanto i suoi agenti sono in disaccordo. Gli agenti Qwen e Gemma rispondono quasi tutti allo stesso modo, quelli di Llama no, ed è per questo che solo Llama guadagna da squadre più grandi, comunque quasi niente oltre i 6 agenti (i primi sei prevedono bene cosa faranno i sei successivi). La confidenza del modello misura proprio questo disaccordo e non la correttezza: dove il modello è incerto più agenti aiutano, mentre un modello sicuro e sbagliato non si salva aggiungendo agenti.

*Da provare.* Visto che la temperatura non crea diversità utile (esperimento principale), crearla in altro modo, con prompt o ruoli diversi per agente o con l'ordine dell'inventario mescolato, e verificare se così una squadra Qwen guadagna come una squadra Llama.

= Turni in sequenza e catena

*Obiettivo:* Ipotesi: se gli agenti giocano uno dopo l'altro e vedono le mosse di chi li precede nello stesso turno, nasce una cascata utile, in cui chi viene dopo evita gli errori di chi viene prima?

*Configurazione:* due protocolli, sulle impostazioni principali e sulle note private: _in sequenza_ (completamente connesso, ma l'agente k vede le risposte degli agenti da 0 a k−1 dello stesso turno) e _catena_ (ogni agente riceve solo risultati e messaggio del precedente). Qwen3-4B, Qwen3-8B, Gemma 3-4B e Llama 3.2-3B, confrontati con il completamente connesso in parallelo e con la squadra muta sugli stessi obiettivi.

#figure(image("figures/v2_chain.svg", width: 82%),
  caption: [Impostazioni principali: differenze appaiate (punti) della catena e dei turni in sequenza rispetto al completamente connesso in parallelo e alla squadra muta.]) <fig-chain>

*Risultati.* La catena recupera quello che il completamente connesso fa perdere, tornando al livello della squadra muta con meno token, ma senza superarla. I turni in sequenza invece non creano nessuna cascata utile: gli agenti giocano già la stessa prima coppia anche in parallelo e chi viene dopo non fa meglio di chi viene prima, e quando tutti hanno le note vedere il piano dei compagni nello stesso turno rafforza il ciclo dell'intermedio.

Non è chiaro perché la catena recuperi: non perché si copi meno, dato che contando tutti i compagni copia quanto il parallelo (@sec-baseline), ma forse perché ogni agente legge molto meno testo per turno.

*Da provare.* Separare quantità e contenuto, con un completamente connesso che riceve un solo messaggio riassunto per turno oppure una catena che riceve tanto testo quanto il parallelo.

= Una correzione: quanto gli agenti si imitano davvero <sec-baseline>

*Problema:* per capire quanto gli agenti si influenzano contavo quante volte un agente usa un oggetto appena creato da un compagno, quante volte riprova una coppia che un compagno ha appena fallito, e quante volte crea un oggetto che un compagno aveva già creato (le "copie"). Queste misure guardavano solo a ciò che l'agente aveva ricevuto, quindi nella squadra muta, dove non si riceve niente, valevano zero per forza, e la comunicazione finiva confrontata con zero. Gli agenti di uno stesso modello, però, giocano spesso le stesse coppie anche senza parlarsi (@sec-conf), e una parte di quella che sembrava imitazione può essere semplice somiglianza.

*Correzione:* calcolo le stesse misure anche per la squadra muta, come se ogni agente avesse ricevuto ciò che il completamente connesso gli avrebbe mostrato (le azioni dei compagni nel turno precedente), e conto le copie rispetto a tutti i compagni. Sulle squadre che comunicano il calcolo riproduce esattamente i valori già registrati, quindi la differenza tra la squadra che comunica e quella muta è ciò che la comunicazione aggiunge davvero. Non servono nuove run.

#let cc(c) = [#str(calc.round(c.d, digits: 2)).replace(".", ",") #text(fill: rgb("#52514e"), size: 0.9em)[[#str(calc.round(c.lo, digits: 2)).replace(".", ","); #str(calc.round(c.hi, digits: 2)).replace(".", ",")]]]
#let arrow(c) = f(c.sil) + " → " + f(c.talk)
#let arrow2(c) = f2(c.sil) + " → " + f2(c.talk)

#small(figure(
  table(columns: (auto, 0.9fr, 1.3fr, 0.9fr, 1.3fr, 0.9fr, 1.3fr), align: (left, right, right, right, right, right, right),
    rule,
    [Squadra], [Usa un oggetto dei compagni (%)], [comun. − muti], [Ripete un fallimento (%)], [comun. − muti], [Copie per run], [comun. − muti],
    thin,
    ..for (m, e) in (..M4.map(m => (m, d2.adopt.main.fully_connected.at(m))), ("all", d2.adopt.main.fully_connected.pooled), ("mix", d2.adopt.mixed.fully_connected.at("mix-qgl"))) {
      (if m == "mix" { "Mista (Q/G/L)" } else { NAME.at(m) },
       arrow(e.result_adoption), ci(e.result_adoption), arrow(e.blind_adoption), ci(e.blind_adoption), arrow2(e.copy_events), cc(e.copy_events)) },
    thin,
    ..for (k, lab) in (("fully_connected", "Entrambi i canali"), ("fully_connected_results", "Solo risultati"), ("fully_connected_messages", "Solo messaggi")) {
      let e = d2.adopt.followup.at(k).pooled
      (lab, arrow(e.result_adoption), ci(e.result_adoption), arrow(e.blind_adoption), ci(e.blind_adoption), arrow2(e.copy_events), cc(e.copy_events)) },
    rule),
  caption: [Completamente connesso, muti → con comunicazione, e differenza appaiata [intervallo bootstrap per obiettivo]. Righe in alto: esperimento principale (e la squadra mista, 40 obiettivi); in basso: follow-up per canale, media dei tre modelli da 4B. "Ripete un fallimento" era la colonna "Seguiti alla cieca".],
)) <tab-baseline>

*Risultati.* Riprovare una coppia appena fallita da un compagno non dipende dalla comunicazione: succede altrettanto spesso nella squadra muta, perché agenti dello stesso modello tendono a giocare le stesse coppie. Quello che la comunicazione aggiunge davvero è che gli agenti usano più spesso gli oggetti creati dai compagni. I due canali, però, spingono in direzioni opposte: vedere i risultati dei compagni porta a rifare ciò che hanno già fatto, ma tiene lontani dalle coppie che hanno fallito, mentre i loro messaggi portano a riprovare i suggerimenti anche quando sono già falliti. Con entrambi i canali i due effetti si compensano in parte.

*Cosa cambia nelle sezioni precedenti.* Restano valide la perdita del completamente connesso e la riduzione dei percorsi esplorati. Cadono invece tre conclusioni: che l'effetto gregge sia tipico di Qwen (i suoi agenti si somigliano, non si imitano), che le squadre miste seguano meno alla cieca i compagni (i loro agenti sono più diversi già da muti) e che nella catena gli agenti si copino meno.

= Nomi inventati con la riga degli oggetti creati, e un agente a parità di token <sec-made2>

*Obiettivo:* due domande lasciate aperte dalla @sec-nomi. (1) Il crollo di Qwen con i nomi inventati (l'agente singolo con entrambe le ricette, la squadra in cui tutti le hanno) è il ciclo dell'intermedio? (2) Il 92,5% di Qwen3-8B con l'istruzione a condividere, contro il 37,5% di un agente con entrambe le ricette, regge a parità di calcolo? La squadra gioca 24 azioni, l'agente 4.

*Configurazione:* gli stessi 40 obiettivi, note e nomi inventati della @sec-nomi (verificato run per run), con la riga "Items you made" della @sec-loop. In più un agente singolo con entrambe le ricette che gioca finché non ha speso i token della squadra (vede il budget rimasto). 1.600 run, tutte completate.

#figure(image("figures/v2_made_renamed.svg", width: 100%),
  caption: [Nomi inventati senza e con la riga degli oggetti creati, completamente connesso: successo (%) con intervallo al 95%. Le prime tre colonne hanno le note divise; in grigio i riferimenti con entrambe le ricette: un agente con 4 turni, un agente con i token della squadra che condivide (solo con la riga), una squadra in cui tutti le hanno.]) <fig-made2>

#let RC = (("one", "1 agente, note divise", "split", "one_agent"), ("all_mute", "Tutti entrambe, muti", "all", "all_independent"),
  ("all_talk", "Tutti entrambe, comun.", "all", "base"), ("talk", "Note divise, comun.", "split", "base"))
#small(figure(
  table(columns: (auto, auto, 1fr, 1fr, auto, 1fr), align: (left, left, right, right, right, right),
    rule,
    [Modello], [Squadra], [Senza riga], [Con riga], [Con − senza], [Ripetizioni (%)],
    thin,
    ..for m in ("qwen3-4b", "qwen3-8b", "gemma3-4b", "gemma3-12b") { let e = d2.rmade.at(m)
      for (k, lab, h, v) in RC { let r = e.remake.at(h).at(v)
        (NAME2.at(m), lab, p(e.renamed.at(k)), p(e.made.at(k)), cs(e.made_minus_not.at(k)), [#f(r.at(0)) → #f(r.at(1))]) }
      (NAME2.at(m), [Note divise, condividi], p(e.renamed.share), p(e.made.share), cs(e.made_minus_not.share),
       [#f(e.share_logs.remake_old) → #f(e.share_logs.remake)]) },
    rule),
  caption: [Nomi inventati, la riga degli oggetti creati: successo (%), differenza appaiata e quota delle azioni che rifanno l'intermedio già creato.],
)) <tab-made2>

#small(figure(
  table(columns: (auto, 0.6fr, 0.6fr, 0.6fr, 1.5fr, 1.5fr, 1.35fr), align: (left, right, right, right, right, right, right),
    rule,
    [Modello], [Squadra, condividi], [1 agente, 4 turni], [1 agente, token squadra], [Squadra − token], [Squadra − tutti entrambe muti], [Token − 4 turni],
    thin,
    ..for m in ("qwen3-4b", "qwen3-8b", "gemma3-4b", "gemma3-12b") { let e = d2.rmade.at(m)
      (NAME2.at(m), p(e.made.share), p(e.made.one), p(e.made.token), cs(e.share_minus_token), cs(e.share_minus_all_mute), cs(e.token_minus_one)) },
    rule),
  caption: [Nomi inventati con la riga, note divise: la squadra con l'istruzione a condividere contro un agente con entrambe le ricette, con 4 turni o con i token spesi dalla squadra, e contro la squadra muta in cui tutti hanno entrambe le ricette. Successo (%) e differenze appaiate.],
)) <tab-token>

*Risultati.* Il crollo di Qwen con i nomi inventati era il ciclo dell'intermedio: con la riga le squadre in cui tutti sanno tutto tornano al 90–100% e la perdita della comunicazione in quel caso quasi sparisce, mentre con le note divise e l'istruzione a condividere Qwen3-8B arriva al 97,5% e Qwen3-4B all'85%, perché chi riceve la ricetta la gioca molto più spesso. Il risultato principale regge anche a parità di calcolo, dato che la squadra Qwen3-8B batte nettamente un agente con tutte le note e gli stessi token (97,5% contro 55%), ma in parte per un motivo diverso dalla messa in comune: l'agente Qwen da solo resta bloccato nel ciclo anche con la riga, perché ripetendo il suo prompt non cambia, mentre in squadra i messaggi dei compagni lo cambiano a ogni turno. Per Gemma 3-12B invece un agente singolo basta, e Gemma 3-4B non cambia.

Resta da capire quanta parte del vantaggio della squadra venga dalle note messe insieme e quanta dal prompt che cambia, e perché con le note divise e senza istruzione la riga faccia scendere Qwen3-4B (dal 35% al 17,5%): il detentore non crea mai l'intermedio, ma su una ventina di confronti può essere un caso.

*Da provare.* Un agente singolo con il budget della squadra e un prompt che cambia a ogni turno (ordine dell'inventario mescolato, o i propri tentativi falliti in evidenza), per separare il vantaggio delle note messe insieme da quello di avere un prompt che cambia (fatto: @sec-shuffle).

= L'effetto dei singoli messaggi: ripunteggio dei turni registrati <sec-cf>

*Metodo:* ogni turno registrato dopo il primo viene ripunteggiato dal suo modello, senza nuove run: la probabilità di rispondere "Combination: 'a' and 'b'" per alcune coppie (quella giocata, le ricette del percorso, quelle nominate nei messaggi, quelle giocate dai compagni nel turno prima), con il prompt originale e con prompt modificati: senza un messaggio (uno alla volta), senza tutti i messaggi, con i messaggi presi dallo stesso turno di un altro obiettivo, senza i risultati condivisi. Nomi inventati con e senza istruzione e l'esperimento principale, completamente connesso.

*Verifica:* per Gemma 3-4B e Qwen3-4B la probabilità della coppia giocata coincide con il ricalcolo della @sec-conf (differenza mediana 0,00 nat, metà centrale entro ±0,1). Per Llama è 6,6 nat più bassa, per Qwen3-8B in un quarto dei turni oltre 1,5 nat. Il motivo è il token finale: Llama scrive sempre l'apice di chiusura e l'a capo come un solo token, Qwen3-8B in metà dei casi, Qwen3-4B quasi mai (scrive l'apice, due spazi, l'a capo). Llama e Qwen3-8B sono stati ripunteggiati con la risposta corretta (sommando le due chiusure possibili): ora la differenza mediana è +0,19 e +0,20 nat. Una seconda verifica: con l'istruzione, Gemma 3-12B dà in media l'83% alla ricetta ricevuta e la gioca nell'81% di quei turni.

#figure(image("figures/v2_counterfactual.svg", width: 100%),
  caption: [Probabilità media (%) di giocare una coppia, con il prompt registrato e con i prompt modificati. A sinistra: esperimento principale, coppie giocate dai compagni nel turno precedente. A destra: nomi inventati con l'istruzione a condividere, la ricetta dell'obiettivo nominata in un messaggio a un agente che ha già l'intermedio.]) <fig-cf>

*Risultati.* La messa in comune funziona in una direzione sola: una ricetta ricevuta sposta solo chi può giocarla subito, cioè chi ha già l'intermedio (Gemma 3-12B dal 28% all'83%), mentre a chi servirebbero ancora due passi la ricetta dell'intermedio non cambia nulla, per nessun modello. Gemma 3-4B legge i messaggi come Qwen3-4B, quindi il suo problema è a monte, nel dire la ricetta. Nel completamente connesso conta poi il contenuto dei messaggi e non la loro presenza, perché messaggi presi da un altro obiettivo non riproducono l'attrazione verso le coppie dei compagni (per questo i messaggi placebo non servono), mentre i risultati condivisi fanno l'opposto e tengono lontani dalle coppie già provate.

Con il ripunteggio corretto Qwen3-8B si comporta allo stesso modo: la ricetta dell'obiettivo detta a chi ha l'intermedio passa dal 43,0% senza messaggi al 64,9% con (+16,5 [+10,3; +23,4] contro il solo messaggio tolto), mentre la ricetta dell'intermedio detta al detentore dell'altra ricetta non sposta nulla (−1,9). Nell'esperimento principale invece i messaggi spostano poco sia Qwen3-8B, quasi deterministico (dà il 99,7% alla coppia che gioca, 94,9% senza messaggi), sia Llama (coppie dei compagni 34,2% con i messaggi, 32,4% con quelli di un altro obiettivo, 37,4% senza), che si muove di più togliendo i risultati condivisi. L'attrazione dei messaggi veri è quindi di Qwen3-4B (e meno di Gemma 3-4B), non generale.

Resta aperto come far partire chi deve fare due passi.

*Da provare.* Far comunicare il piano intero ("prima crea X con queste due, poi combinalo con Y") invece della sola ricetta, e misurare con il ripunteggio se sposta chi non ha ancora l'intermedio (preparato: @sec-steer).

= Diversità indotta: prompt diversi per ogni agente <sec-div>

*Obiettivo:* il controllo proposto dal tutor. Se una squadra muta guadagna su un agente solo in proporzione a quanto i suoi agenti sono in disaccordo (@sec-conf), rendere gli agenti diversi apposta dovrebbe far guadagnare anche i modelli i cui agenti rispondono tutti uguale (Qwen, Gemma). E se la comunicazione fa convergere gli agenti, dovrebbe cancellare anche la diversità indotta.

*Configurazione:* i 40 obiettivi dell'esperimento principale, Qwen3-4B, Gemma 3-4B e Llama 3.2-3B, quattro modi di rendere diversi gli agenti: la temperatura (da 0,7 a 2,0), l'inventario mostrato in un ordine diverso a ogni agente ("mescolato"), una persona di strategia diversa per agente (sei testi: provare prima gli oggetti nuovi, ragionare a ritroso dall'obiettivo, ...), e gli ultimi due insieme. Prima uno screening (solo la prima azione di 12 agenti muti, 960 run), poi squadre di 6 agenti per 4 turni, mute e con comunicazione (960 run).

#small(figure(
  table(columns: (auto, 1.4fr, 1.4fr, 1.5fr, 0.8fr, 0.8fr), align: (left, right, right, right, right, right),
    rule,
    [Variante], [Muti: variante − normale], [Comun.: variante − normale], [Comun. − muti], [Llama: muti, var. − norm.], [Llama: comun. − muti],
    thin,
    [Normale], [–], [–], [−11,2 #text(fill: rgb("#52514e"), size: 0.9em)[[−20,0; −3,8]] #text(fill: rgb("#52514e"), size: 0.85em)[2/11]], [–], [−5,0],
    [Temperatura 1,5], [+6,2 #text(fill: rgb("#52514e"), size: 0.9em)[[+1,2; +11,2]] #text(fill: rgb("#52514e"), size: 0.85em)[5/0]], [+2,5], [−15,0 #text(fill: rgb("#52514e"), size: 0.9em)[[−22,5; −8,8]] #text(fill: rgb("#52514e"), size: 0.85em)[0/12]], [−2,5], [−12,5],
    [Inventario mescolato], [+8,8 #text(fill: rgb("#52514e"), size: 0.9em)[[+3,8; +15,0]] #text(fill: rgb("#52514e"), size: 0.85em)[7/0]], [+15,0 #text(fill: rgb("#52514e"), size: 0.9em)[[+5,0; +25,0]] #text(fill: rgb("#52514e"), size: 0.85em)[15/3]], [−5,0 #text(fill: rgb("#52514e"), size: 0.9em)[[−12,5; +1,2]] #text(fill: rgb("#52514e"), size: 0.85em)[2/6]], [−2,5], [+5,0],
    [Personas], [+11,2 #text(fill: rgb("#52514e"), size: 0.9em)[[+5,0; +18,8]] #text(fill: rgb("#52514e"), size: 0.85em)[9/0]], [+12,5 #text(fill: rgb("#52514e"), size: 0.9em)[[+3,8; +22,5]] #text(fill: rgb("#52514e"), size: 0.85em)[12/2]], [−10,0 #text(fill: rgb("#52514e"), size: 0.9em)[[−18,8; −1,2]] #text(fill: rgb("#52514e"), size: 0.85em)[2/10]], [−5,0], [0,0],
    rule),
  caption: [Squadre di 6 agenti, 4 turni: differenze appaiate di successo (punti) per Qwen3-4B e Gemma 3-4B insieme (le due profondità), con intervallo e obiettivi vinti/persi; a destra Llama 3.2-3B. Su tutte le 480 coppie, comunicazione − muti −7,9 [−11,7; −4,4] (14/52).],
)) <tab-div>

*Risultati.* Nello screening alzare la temperatura riduce poco la quota di agenti sulla coppia più scelta e non cambia quanti indovinano (Qwen3-4B a profondità 1: dal 93% all'83% sulla stessa coppia tra 0,7 e 2,0), mentre l'inventario mescolato o le personas la riducono di più e alzano anche la quota di agenti corretti (Qwen3-4B mescolato: 78% sulla stessa coppia, 57% corretti contro 45%; Gemma 3-4B mescolato: 61% sulla stessa coppia). Il guadagno di 6 agenti che il modello della @sec-conf prevede da queste risposte passa per Qwen3-4B da +12 a +22–26 punti, per Gemma 3-4B da +9,5 a +33.

Nelle squadre la previsione regge: le squadre mute di Qwen e Gemma guadagnano con l'inventario mescolato (+8,8) e con le personas (+11,2), senza perdere nessun obiettivo che la versione normale risolveva, e il guadagno osservato segue quello previsto (per esempio Gemma 3-4B mescolato, profondità 1: dal 75% al 95%, +38 sulla media degli agenti contro +30 previsti). Llama, i cui agenti sono già in disaccordo, non guadagna nulla, e ad alta temperatura smette di rispondere nel formato giusto (35% delle risposte valide a 1,6, nessuna a 2,0). La comunicazione invece continua a costare in ogni variante (−7,9 su tutte le coppie) e riporta gli agenti sulla stessa coppia dopo il primo turno: per Qwen3-4B normale la quota sulla coppia più scelta va da 0,88 a 1,00 con la comunicazione, mentre da muti scende a 0,79. La diversità indotta alza anche le squadre che comunicano (mescolato +15), ma non oltre la squadra muta della stessa variante.

*Da provare.* Lo stesso controllo sul secondo compito (@sec-puzzle), e la diversità indotta da un vettore casuale per agente invece che dal prompt (@sec-steer).

= L'agente singolo con l'inventario mescolato <sec-shuffle>

*Obiettivo:* la domanda lasciata aperta dalla @sec-made2. L'agente singolo con i token della squadra resta bloccato nel ciclo perché il suo prompt non cambia quando ripete una coppia; se il prompt cambia a ogni turno, esce dal ciclo? E il vantaggio della squadra che condivide le note regge contro un agente così?

*Configurazione:* le squadre con nomi inventati, la riga degli oggetti creati e l'istruzione a condividere (@sec-made2), con l'inventario mostrato in un ordine nuovo a ogni turno, per tutti; lo stesso per l'agente singolo con 4 turni e per quello con i token della squadra. Qwen3-4B e Qwen3-8B, 40 obiettivi, 240 run.

#small(figure(
  table(columns: (auto, 1fr, 1fr, 1fr, 1.6fr), align: (left, right, right, right, right),
    rule,
    [Modello], [Squadra, condividi], [1 agente, 4 turni], [1 agente, token squadra], [Squadra − token (entrambi mescolati)],
    thin,
    [Qwen3-4B], [85,0 → 70,0], [65,0 → 77,5], [60,0 → *87,5*], [−17,5 #text(fill: rgb("#52514e"), size: 0.9em)[[−35,0; 0,0]] #text(fill: rgb("#52514e"), size: 0.85em)[3/10]],
    [Qwen3-8B], [97,5 → 92,5], [52,5 → 55,0], [55,0 → 65,0], [+27,5 #text(fill: rgb("#52514e"), size: 0.9em)[[+10,0; +45,0]] #text(fill: rgb("#52514e"), size: 0.85em)[13/2]],
    rule),
  caption: [Successo (%) senza → con l'inventario mescolato a ogni turno (stessi obiettivi, note e nomi), e la squadra che condivide contro l'agente con i token della squadra, entrambi mescolati: differenza appaiata.],
)) <tab-shuffle>

*Risultati.* Mescolare l'inventario libera dal ciclo l'agente Qwen3-4B con i token della squadra (dal 60% all'87,5%, +27,5 [+15,0; +42,5], 11/0), molto meno quello di Qwen3-8B (+10). Il ciclo però si indebolisce, non sparisce: le run che restano irrisolte giocano ancora circa una sola coppia per tutto il budget, e la maggior parte delle soluzioni arriva entro il quarto passo. Contro l'agente mescolato, la squadra Qwen3-8B che condivide le note vince ancora di 27,5 punti, quindi il suo vantaggio è davvero la messa in comune delle note; per Qwen3-4B no: la sua squadra pareggia l'agente mescolato, e il vantaggio della @sec-made2 era quasi tutto il ciclo dell'agente singolo. La squadra Qwen3-4B mescolata perde 15 punti (2/8, p = 0,11), ma nei log nessun passaggio cambia (chi ha la nota la dice in 39 run contro 40, l'intermedio viene creato in 37 contro 35, chi lo ha gioca la ricetta ricevuta nel 59% contro 57% delle azioni successive): probabilmente un caso.

= Un secondo compito: puzzle logici <sec-puzzle>

*Obiettivo:* verificare se le conclusioni valgono fuori da WordCraft, come chiesto dal tutor. Ho scritto prima le ipotesi da verificare: (1) il guadagno di una squadra muta è disaccordo per accuratezza; (2) quando tutti sanno tutto la comunicazione toglie diversità e successo; (3) quando l'informazione è divisa la comunicazione la mette insieme, se chi la ha la dice e chi la riceve la può usare; (4) con puzzle generati a caso non c'è niente da ricordare, quindi le squadre mute con indizi divisi non possono indovinare.

*Configurazione:* puzzle logici generati a caso: 2–4 persone, 1–3 categorie (colore della casa, animale, bevanda), una soluzione casuale e un insieme minimo di indizi (togliendone uno qualsiasi la soluzione non è più unica), quindi con gli indizi divisi tra gli agenti nessuno può risolvere da solo. Ogni turno ogni agente ragiona e scrive la sua soluzione completa; nessuno sa se è giusta, e i compagni vedono le ultime soluzioni degli altri. Prima una calibrazione: primo turno di 6 agenti muti con tutti gli indizi, 20 puzzle per dimensione, 4 modelli, risposta fino a 768 token (320 run).

#small(figure(
  table(columns: (auto, 1fr, 1fr, 1fr, 1fr), align: (left, right, right, right, right),
    rule,
    [Modello], [3 persone × 2 cat.], [3 × 3], [4 × 2], [4 × 3],
    thin,
    [Qwen3-4B], [99 / 99], [69 / 91], [95 / 95], [24 / 61],
    [Qwen3-8B], [97 / 97], [72 / 89], [82 / 82], [18 / 51],
    [Gemma 3-4B], [39 / 39], [17 / 29], [20 / 24], [2 / 8],
    [Llama 3.2-3B], [18 / 20], [1 / 3], [5 / 5], [0 / 0],
    thin,
    [A caso], [2,8], [0,5], [0,2], [0,01],
    rule),
  caption: [Calibrazione dei puzzle: agenti corretti (%) su tutti / su quelli che hanno risposto, prima risposta, tutti gli indizi.],
)) <tab-puzzle>

*Risultati.* Con 768 token le risposte a 3 categorie vengono spesso tagliate prima della soluzione (17–30% a 3 × 3, 34–85% a 4 × 3, i due Qwen oltre l'80%), quindi quelle due dimensioni vanno rimisurate. Qwen risolve quasi sempre i puzzle a 2 categorie; Gemma 3-4B e Llama restano bassi ovunque tranne a 3 × 2, e Llama spesso non scrive la soluzione nel formato. L'accordo tra agenti è quello di WordCraft: Qwen quasi sempre sulla stessa risposta (84–99%), Gemma circa a metà, Llama poco. Nessuna dimensione mette tutti i modelli tra il 30% e il 60%.

*In corso.* Due griglie separate, perché le ipotesi chiedono dimensioni diverse. Per la messa in comune (3 e 4) serve un puzzle che chi ha tutti gli indizi risolve quasi sempre, così che il limite sia la comunicazione: 4 persone × 2 categorie (5–7 indizi, circa uno per agente), con indizi tutti / divisi, squadra che comunica, muta e agente singolo con tutti gli indizi, più le squadre divise con l'istruzione a dire i propri indizi; Qwen3-4B, Qwen3-8B, Gemma 3-4B, Gemma 3-12B, 40 puzzle, risposte fino a 1536 token. Per diversità e gregge (1 e 2) serve un puzzle risolto al 30–60%: le dimensioni a 3 categorie, rimisurate con 1536 token sugli stessi quattro modelli (Llama escluso) prima di scegliere.

= Comunicare con vettori di attivazione <sec-steer>

*Obiettivo:* invece di un messaggio di testo, un agente passa al compagno un vettore che viene sommato al flusso residuo del compagno a uno strato intermedio, così che il compagno non possa "decidere di non leggerlo". Tre domande: un vettore sposta chi il testo non sposta (chi deve fare due passi, @sec-cf)? Lo stato interno di un agente porta le sue note anche se non le dice? Un vettore che allontana dalle coppie già giocate dai compagni toglie l'effetto gregge?

*Metodo:* prima senza nuove run, ripunteggiando i turni registrati (come nella @sec-cf) con un vettore al posto dei messaggi. Il vettore di una coppia è l'attivazione media della risposta "Combination: 'a' and 'b'" meno la media su tutte le coppie dell'inventario, calcolata dal modello dell'agente nel suo stesso prompt; la sua norma è alpha volte quella del flusso residuo. Controlli: il vettore di un'altra coppia, una direzione casuale della stessa norma, il testo originale, nessun messaggio. Strati a 1/3, 1/2, 2/3 della profondità, alpha da 0,125 a 1; la forza viene scelta sulle repliche pari e riportata sulle dispari. Poi uno screening con un vettore casuale fisso per agente come fonte di diversità (480 run).

#small(figure(
  table(columns: (auto, auto, 1fr, 1fr, 1fr), align: (left, left, right, right, right),
    rule,
    [Caso], [Modello], [Senza messaggi], [Testo], [Vettore],
    thin,
    [Coppia ricevuta (tutte)], [Qwen3-4B], [8,4], [15,2], [35,7],
    [], [Qwen3-8B], [17,1], [25,8], [36,0],
    [Due passi: ricetta dell'intermedio a chi ha l'altra], [Qwen3-4B], [1,4], [8,5], [45,4],
    [], [Qwen3-8B], [8,7], [18,7], [49,7],
    [Un passo: ricetta dell'obiettivo a chi ha l'intermedio], [Qwen3-4B], [4,2], [30,6], [6,3],
    [], [Qwen3-8B], [29,6], [54,1], [27,4],
    [Esche ricevute], [Qwen3-4B], [7,8], [–], [29,4],
    [], [Qwen3-8B], [7,7], [–], [36,0],
    rule),
  caption: [Probabilità media (%) di giocare la coppia ricevuta, nomi inventati e esperimento principale, strato 2/3, alpha 0,5 (turni di test). Una direzione casuale della stessa norma lascia la coppia dov'era (8,0% e 16,3%).],
)) <tab-steer>

*Risultati.* (1) Un vettore è un comando, non un messaggio. Sposta molto verso la coppia che codifica (Qwen3-4B dall'8% al 36%, il testo al 15%) e sposta anche chi deve fare due passi, che il testo lascia fermo (dall'1,4% al 45%). Però il vettore di una coppia qualsiasi dell'inventario alza la sua coppia quanto quello di una ricetta vera, e le esche ricevute salgono come le ricette del percorso: il vettore scavalca la scelta di chi riceve, compresa quella di ignorare le esche. Il caso a un passo, che il testo sposta e il vettore no, si spiega guardando le probabilità in scala logaritmica: il vettore aggiunge circa la stessa quantità ovunque (+9–15 nat), il testo poco (+1–7), tranne a chi può giocare subito la coppia (+18–25). In quel caso la ricetta dell'obiettivo parte bassissima (−26/−34 nat): contiene l'intermedio, che con i nomi inventati Qwen non riconosce di avere, e la spinta fissa del vettore non basta, mentre il messaggio che la nomina sì.

(2) Lo stato interno di un compagno non porta niente: sommato o messo al posto dell'ultimo token del prompt, quello di chi ha la nota fa quanto quello di un compagno senza note o di un'altra partita, per tutti i modelli, come nelle verifiche recenti dei canali latenti.

(3) Il vettore che allontana dalle coppie giocate dai compagni nel turno prima funziona per Qwen e Llama: la probabilità su quelle coppie scende di 24–33 punti più che con una direzione casuale, quasi senza costo sulle ricette del percorso per Qwen. Una riga di testo che elenca quelle coppie e chiede di provarne un'altra fa però lo stesso per Qwen e Gemma (−32/−38 punti); solo Llama la ignora (come ignora i fallimenti dei compagni, @sec-canali) e si muove solo con il vettore.

(4) Un vettore casuale per agente diversifica le prime risposte di Qwen3-4B (−23 punti sulla coppia più scelta ad alpha 0,8) ma costa accuratezza (−9, non significativo), mentre l'inventario mescolato alza entrambe: il guadagno previsto per 6 agenti a profondità 1 è 72% contro 79% (temperatura 1,0: 59%), a profondità 2 il vettore è la variante migliore (50% contro 40%).

Tutti i numeri di Gemma sono da rifare: la norma di riferimento è quella dell'ultimo token del prompt, che in Gemma ha attivazioni enormi (norma 19.000–67.000 contro 7–155 di Llama e Qwen), quindi anche alpha 0,1 rompe le sue risposte.

*In corso.* Gemma ripunteggiato con alpha 50–100 volte più piccoli; un ripunteggio che sostituisce i messaggi con la sola ricetta scritta in modo pulito o con il piano intero ("prima crea X con a e b, poi combina X e Y"), per vedere se il testo giusto sposta chi deve fare due passi quanto il vettore; e quattro griglie dal vivo con Qwen (strato 2/3, alpha 0,5), ognuna con un gemello di testo che scrive nel prompt le stesse coppie negli stessi turni, così che un guadagno si possa attribuire al vettore solo se batte quella riga. Squadre mute più un vettore che allontana dalle coppie dei compagni (e Llama a parte, strato 1/2, alpha 1); le squadre con l'istruzione a condividere più il vettore delle coppie ricevute; squadre mute che ricevono come vettore le ricette nelle note dei compagni, con e senza esche; e il vettore casuale per agente nelle squadre di 4 turni.

= Conclusioni Importanti Attuali

+ La squadra vale per i tentativi diversi, e la diversità si può misurare: il guadagno di agenti in più dipende da quanto i campioni del modello sono in disaccordo (Llama molto, Qwen quasi nulla), e la confidenza del modello sulle proprie risposte misura proprio questo disaccordo, non la correttezza. Gli agenti casuali restano una baseline forte: con pochi oggetti nell'inventario le coppie possibili sono poche, e sei agenti che ne provano una a caso per turno ne coprono gran parte in quattro turni, mentre gli agenti LLM ripetono coppie già provate e tendono a provare tutti le stesse. Il disaccordo si può anche indurre: mostrare a ogni agente l'inventario in un ordine diverso, o dargli una strategia diversa, fa guadagnare le squadre mute di Qwen e Gemma (+9 e +11 punti) come previsto, la temperatura molto meno (@sec-div).
+ Il completamente connesso è dannoso quando non c'è niente da trasmettere, per un effetto gregge: i risultati condivisi fanno rifare quello che hanno fatto i compagni, i messaggi fanno riprovare i loro suggerimenti anche quando falliscono, e i percorsi esplorati calano. Inoltre, queste misure di "similarità tra risposte dopo la comunuicazione" vanno sempre confrontate con la squadra muta, i cui agenti giocano già spesso le stesse coppie (@sec-baseline). Strutture con meno contatti (stella, catena) recuperano la perdita ma non battono gli agenti muti, e i turni in sequenza non aiutano. La comunicazione costa anche quando gli agenti sono resi diversi apposta (−7,9 punti) e li riporta sulla stessa coppia (@sec-div).
+ Quando l'informazione è davvero divisa, la comunicazione la mette insieme: Con i nomi inventati le squadre mute risolvono lo 0% e quelle che comunicano fino al 45% senza istruzioni, fino al 97,5% con l'istruzione a condividere e la riga degli oggetti creati. Regge a parità di calcolo: un agente Qwen3-8B con tutte le note e i token della squadra risolve il 55% (@sec-made2). Con i nomi veri questo era nascosto dagli agenti che indovinavano utilizzando informazioni interne ai modelli stessi.
+ La ricetta ricevuta sposta la scelta di chi la può usare subito: chi ha già l'intermedio gioca la ricetta dell'obiettivo che gli viene detta (Gemma 3-12B dal 28% all'83%), chi dovrebbe prima creare l'intermedio no (per mancanza di planning interno). Messaggi di un altro obiettivo non riproducono l'effetto dei messaggi veri (@sec-cf). Un vettore di attivazione sposta anche chi deve fare due passi, ma verso qualunque coppia, esche comprese: è un comando che scavalca la scelta di chi riceve, non un messaggio, e non porta ciò che il modello esclude del tutto (@sec-steer).
+ Comunicare spontaneamente informazioni è una caratteristica di Qwen, usare quello che si riceve cresce con la dimensione del modello. Senza istruzione il guadagno passa soprattutto dai risultati condivisi (si vede che un compagno ha creato l'intermedio), non dai messaggi. Gemma 3-4B non usa quasi nulla di quello che riceve.
+ Molti fallimenti non dipendono dalla comunicazione ma dal fatto che gli agenti perdono il conto dei propri progressi: creano l'oggetto intermedio e poi continuano a ricrearlo, invece di combinarlo con il resto per arrivare all'obiettivo. Succede soprattutto con Qwen, e nel completamente connesso i messaggi che ripetono "prima crea X" peggiorano il problema. Aggiungere al prompt una riga con gli oggetti già creati riduce molto queste ripetizioni, mentre cambiare l'esempio nel prompt non serve. Un agente Qwen da solo, però, resta bloccato anche con questa riga: se rigioca la stessa coppia il suo prompt resta identico al turno prima, e quindi ripete la stessa scelta, mentre in squadra i messaggi dei compagni cambiano il prompt a ogni turno e lo aiutano a uscire dal ciclo (@sec-made2). Mescolare l'inventario a ogni turno libera l'agente Qwen3-4B (dal 60% all'87,5%), e contro questo agente la squadra Qwen3-4B non vince più, mentre quella di Qwen3-8B sì (+27,5): per Qwen3-8B il vantaggio è davvero la messa in comune (@sec-shuffle).
+ Molti effetti dei singoli modelli si basano su pochi obiettivi, e vanno letti con il test del segno. Per ogni confronto si contano gli obiettivi risolti solo in una delle due condizioni e quelli risolti solo nell'altra (i numeri vinti/persi in grigio nelle tabelle), ignorando quelli con lo stesso esito, e si calcola quanto sarebbe probabile uno squilibrio così se le due condizioni fossero equivalenti (testa o croce per ogni obiettivo). Con 4 vinti e 0 persi, per esempio, p = 0,13: troppo poco per parlare di un effetto.
+ Lo stato interno di un agente non porta informazione ai compagni (@sec-steer), e dove un vettore riduce l'effetto gregge una riga di testo fa lo stesso per Qwen e Gemma: il vantaggio dei vettori su testo resta da dimostrare dal vivo, tranne per Llama, che ignora il testo.

#v(1em)
