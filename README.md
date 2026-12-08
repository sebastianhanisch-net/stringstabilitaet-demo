# Stau ohne Engpass: IDM und Stringstabilität – Streamlit-Demo

Die App ist noch nicht deployt; ihre Adresse wird `sebastianhanisch-stringstabilitaet-demo` sein, der Quelltext liegt in `github.com/sebastianhanisch-net/stringstabilitaet-demo`.

Stück der Linie **Verkehrsfluss** in der „Konzepte“-Reihe der Website „Sebastian Hanisch – Operations Research und Machine Learning“. **Alle Daten sind erfunden, alle Parameter Annahmen; die Befunde sind Modellbefunde und sagen nichts über echte Straßen.**
Vehikel ist ein Ring aus 40 gleichen Fahrern nach dem Intelligent-Driver-Modell (IDM, Treiber, Hennecke, Helbing 2000, Parameter der Tabelle I): ab welcher Nettolücke entsteht ohne Engpass von selbst eine **Stau-Welle**?
Nachbarn: [`bunching-demo`](https://sebastianhanisch-bunching-demo.streamlit.app/) stellt dieselbe Frage mit einem anderen Modell (Kontrast), [`verzoegerung-hopf-demo`](https://sebastianhanisch-verzoegerung-hopf-demo.streamlit.app/) zeigt Instabilität **ohne** Verzug aus der Kopplung von Lücke und Geschwindigkeit.

## Kernfrage

Wann kippt der Ring, wie sagt es die Rechnung (Eigenwerte am Gleichgewicht), wie die Simulation, und wo gehen beide auseinander? **Stau-Welle** heißt hier: Spanne max − min der Geschwindigkeit über alle Fahrzeuge in einem 300-s-Fenster über 2 m/s;
**Einsatzzeit** ist die erste Sekunde mit Momentaufnahme-Spanne über 2 m/s (alle Fahrzeuge zu einem Zeitpunkt). Die Schwelle ist klein: sie sagt, dass die Welle beginnt, nicht wie stark sie wird (die Spanne am Ende ist in der App je Lauf zu sehen); ein Stillstand wird nicht verlangt, anders als beim Wort „Stau“ im Alltag. Das Urteil der App kommt aus dem **Ring-Eigenwert**; die Strang-Rechnung (unendlich lange Kolonne) ist die Zweitzeile.

## Modell

IDM mit v0 = 120 km/h, T = 1,6 s, s0 = 2 m, a = 0,73 m/s², b = 1,67 m/s², δ = 4, Fahrzeuglänge 5 m (Tabelle I; die Literatur nennt auch andere Sätze, die Parameter sind Annahmen). Start im Gleichgewicht plus 0,2 m Positionsrauschen als Anfangsstörung (je Fahrzeug normalverteilt, Standardabweichung 0,2 m),
ballistisches Zeitschrittverfahren, Zeitschritt 0,1 s live und 0,05 s in der eingefrorenen Grenzreihe (der Zeitschritt je Reihe steht in der Tabelle unter „Methodik“). Formeln, Symbole und Lesehilfe stehen im 📐-Expander der App. Rate des Rings: größter Realteil der Eigenwerte der 2×2-Matrizen je Ringmode;
Strangrand f_v²/2 + f_v f_Δv − f_s ≥ 0 (eigene Umformung der allgemeinen linearen Bedingung β² − γ² > 2α aus arXiv 1911.11805, Gl. 7, dort mit a, b, c, mit α = f_s, β = f_v + f_Δv, γ = −f_Δv; nicht aus dem IDM-Aufsatz).

* **Rechenschritt** (`sst_ring.simulate`): Beschleunigung aus dem Zustand zu Beginn des Schritts; v_neu = v + a dt, danach das Geschwindigkeitsrauschen addiert, danach v_neu = max(v_neu, 0); x_neu = x + ½ (v + v_neu) dt. Aufgezeichnet wird jede Sekunde (Spanne, Std, kleinste Lücke); die Simulation bricht bei Auffahren nicht ab.
* **Geschwindigkeitsrauschen:** Wiener-Rauschen, je Schritt dv = σ_a √dt · N(0, 1) auf die Geschwindigkeit, σ_a in m/s^1,5.
* **Verschiedene Fahrer:** T und v0 je Fahrzeug unabhängig normalverteilt, beide mit derselben relativen Standardabweichung (0, 10 oder 20 % des Mittelwerts, je Reihe eine Stufe), nach unten bei 20 % des Mittelwerts abgeschnitten (`sst_ring.heterogeneous_draws`); jeder Fahrer startet im Gleichgewicht seiner Parameter bei gleicher mittlerer Lücke, die Anfangsgeschwindigkeiten unterscheiden sich damit.
* **ACC-Gesetz (Experiment 6):** a = k_s (s − s0a − h v) + k_v (v_vor − v) mit k_s = 0,1 1/s², k_v = 0,4 1/s, s0a = 2 m; alle drei Eingaben (s, v, v_vor) kommen um τ = 0,3 s verzögert an (Ringpuffer von τ/dt Schritten, solange keine Vorgeschichte da ist, gelten die aktuellen Eingaben); a liegt in [−4, 2] m/s²; bei Annäherung (v > v_vor) deckelt eine Notbremsschicht mit den aktuellen Eingaben a ≤ max(−Δv²/(2 (s − 2 m)), −9 m/s²) (s − 2 m nach unten bei 0,3 m abgeschnitten). Das ACC hat sein eigenes Gleichgewicht s = s0a + h v; **h ist die Reglersteigung** (Lückenzuwachs je m/s), nicht die Zeitlücke, deren tatsächlicher Wert (s0a + h v)/v ist. Die K ACC-Fahrzeuge sitzen gleichmäßig verteilt auf dem Ring (Plätze round(i · N/K)). Im gemischten Gleichgewicht mit mittlerer Lücke s̄ gilt (N − K) s_IDM(v) + K (s0a + h v) = N s̄.
* **Strangstabilität des ACC allein:** ohne Verzug ½ k_s h² + k_v h − 1 ≥ 0, also h ≥ 2,0 s (f_s = k_s, f_v = −k_s h, f_Δv = −k_v). Mit Verzug (`sst_acc.frequency_gain`): |G(iω)| = |D (f_s − f_Δv iω) / (−ω² + D (f_s − (f_v + f_Δv) iω))| mit D = e^(−iωτ); Maximum über 4000 Frequenzen von 0,001 bis 20 rad/s: bei h = 2,4 s höchstens 1 (0,99999752, der Grenzwert 1 liegt bei ω → 0) für τ = 0, 0,3 und 0,8 s; bei h = 1,0 s 1,098 (τ = 0), 1,123 (τ = 0,3 s) und 1,212 (τ = 0,8 s). Für den gemischten Ring aus IDM- und ACC-Fahrzeugen gibt es keine solche Rechnung.

## Methodik

* **Rechnung:** Eigenwerte je Ringmode (geschlossen), Strangrand, Bisektion für die kritischen Lücken.
* **Simulation:** viele Ringe parallel (numpy), zählerbasiertes Rauschen (SplitMix64, je Ring, Schritt und Fahrzeug reproduzierbar), 24 **gepaarte** Läufe je Zelle (dieselben 24 Anfangsstörungen für jede Lücke; eine Zelle ist eine Kombination der Einstellungen einer Messreihe), Anteile mit Standardfehler √(p (1 − p)/n); bei 0 und 24 von 24 ist der Standardfehler null und sagt nichts über die Unsicherheit.
* **Rate der Simulation:** Steigung von ln(Std) im Fenster Std 0,05 bis 2 m/s (wenn dort in mindestens der Hälfte der Läufe Messpunkte liegen), sonst im Zeitfenster 1800 bis 7200 s; Std ist die Standardabweichung der Geschwindigkeiten über die Fahrzeuge, im Std-Fenster zählen nur Sekunden nach den ersten 30 s, auf der ersten zusammenhängenden Strecke mit mindestens 10 Punkten; das Zeitfenster gilt nur, wenn Std dort unter 1 m/s bleibt.
  Je Zelle gilt der Median der Einzelraten der Läufe mit gültiger Anpassung (Läufe ohne gültige Anpassung zählen nicht). Beispiel: bei 40 m hat das Std-Fenster in 24 von 24 Läufen eine gültige Anpassung, bei 41 m nur in 3 von 24; deshalb gilt bei 41 m das Zeitfenster (24 von 24 Läufen), und die +12 % bei 41 m stammen aus einem anderen Fenster als die −4 % bei 40 m.
* **Wellengeschwindigkeit:** drei Wege aus Aufzeichnungen der Simulation (je Lauf alle 0,5 s in den letzten 1800 s): **A** Kreuzkorrelation der Geschwindigkeitsreihen benachbarter Fahrzeuge; **B** Front-Verfolgung (Zeit und Ort, an denen ein Fahrzeug aufwärts durch die mittlere Geschwindigkeit fährt; Geschwindigkeit der Front = Ortsdifferenz durch Zeitdifferenz zwischen einem Fahrzeug und seinem Folger, Median); **C** Rankine-Hugoniot aus gemessenen Zuständen, c = (Q_aus − Q_Stau)/(ρ_aus − ρ_Stau), Stau = langsamste 20 %, Ausfluss = schnellste 20 % der Fahrzeuge je Momentaufnahme. Negativ heißt: entgegen der Fahrtrichtung.
* **Messreihen** (Erzeuger `tools/sst_make_tables.py`; eine Zelle der Zeitschritt-Reihe hat 12 Läufe mit eigenem Zufalls-Seed, sie sind **keine Teilmenge** der 24 Läufe der übrigen Reihen):

| Reihe | Zeitschritt | Horizont | Läufe je Zelle | Zufalls-Seed der Anfangsstörung |
|---|---|---|---|---|
| Grenze (25 Lücken, Experiment 2) | 0,05 s | 10 800 s | 24 | 21461211 |
| Zeitschritt (40 und 41 m, dt 0,2 / 0,1 / 0,05 s) | 0,2 / 0,1 / 0,05 s | 10 800 s | 12 | 21461215 |
| Zeitlücke (30 und 35 m) | 0,1 s | 7200 s | 24 | 21461216 |
| Rauschen und verschiedene Fahrer (Experiment 3 und 5) | 0,1 s | 7200 s | 24 | 21461211 (Rauschen: 21461213, Fahrer: 21461212) |
| ACC (30,8 m, 40 m) | 0,1 s | 7200 s bei 30,8 m, 10 800 s bei 40 m | 24 | 21461211 |
| Wellengeschwindigkeit | 0,1 s | 7200 s | 1 | 21461214 + N |
* **Eingefrorene Reihen:** `data/sst_*.json`, Erzeuger `tools/sst_make_tables.py` (`--check` rechnet Stichproben neu); die App rechnet sie nicht neu.

## Befunde (gemessen, keine Behauptungen)

Jede Zahl der Messzeilen wird in `tests/test_claims.py` aus der Rechnung bzw. den eingefrorenen Reihen neu bestimmt (`tests/test_tables.py` prüft deren Aufbau). **Nicht nachgemessen** sind die Zitate aus dem Plan (0,46 ± 0,10; 7308 s; 8 von 24 mit Einsatz, 6536 s; 3443 und 1969 s: sie stehen dort als Literale), der Kontrolllauf zu ACC (Messung dieser README, der Test prüft ein Band, nicht die Zahl) und die Rechnungen zur Zeitlücke bei fester Geschwindigkeit (Band). Zeitschritt, Horizont und Läufe je Zelle stehen in der Tabelle der Messreihen unter „Methodik“.

| Frage | Befund |
|---|---|
| Grenze des Rings mit 40 Fahrzeugen, des Rings mit 100 und des Strangs | 41,45 m, 43,58 m und 43,98 m; bei 42,5 m ist der Ring mit 40 Fahrzeugen stabil und der Strang instabil |
| Wachstumsrate des Rings (Eigenwert) | 0,00572 je s bei 30,8 m, 0,00240 bei 37 m, 0,00076 bei 40 m, 0,00023 bei 41 m |
| Läufe mit Stau-Welle bei 40 m (Zeitschritt 0,05 s) | 6 von 24 nach 7200 s, 24 von 24 nach 10 800 s; bei 41 m 0 von 24 auch nach 10 800 s, obwohl die Rate dort noch positiv ist: **die Simulation trifft die Grenze nur bei gegebenem Horizont** |
| Gemessene Rate gegen Eigenwert (13 Lücken von 28 bis 41 m) | −5 bis 12 % Abweichung bei dt 0,05 s; bei 40 m −4 %, bei 41 m 12 % (die Abweichung bei 41 m schrumpft mit dem Zeitschritt, siehe Korrekturen) |
| Zeitschritt bei 40 m, Läufe mit Stau-Welle nach 7200 s (Zeitschritt-Reihe, 12 gepaarte Läufe je Zeitschritt) | 10 von 12 bei dt 0,2 s, 4 von 12 bei 0,1 s, 2 von 12 bei 0,05 s; dieselbe Einstellung (40 m, dt 0,1 s, ohne Rauschen und Streuung) zeigt in der Streuungsreihe 9 von 24 (4 von 12 sind 33 %, 9 von 24 sind 38 %; Standardfehler 0,14 bzw. 0,10): die 12 Läufe haben einen eigenen Zufalls-Seed und sind keine Teilmenge der 24 |
| Einsatzzeit bei 37 m ohne Rauschen und mit σ_a = 0,02 und 0,05 m/s^1,5 (Median; Streuungsreihe, dt 0,1 s, Horizont 7200 s) | 2 460 s, 1 292 s, 878 s (je 24 von 24 Läufen mit Einsatz); in der Grenzreihe (dt 0,05 s, Horizont 10 800 s) ohne Rauschen 2 500,5 s (24 von 24 Läufen mit Einsatz) |
| Einsatzzeit bei 40 m (Streuungsreihe, dt 0,1 s, Horizont 7200 s; Läufe mit Einsatz bis 7200 s) | ohne Rauschen 9 von 24 Läufen mit Einsatz, Median dieser 9: 6 840 s (die übrigen 15 haben bis 7200 s keinen Einsatz, der Median ist nicht mit den beiden anderen vergleichbar); mit σ_a = 0,02: 3 292 s, mit 0,05: 1 906 s (je 24 von 24 Läufen mit Einsatz). Die Grenzreihe (dt 0,05 s, Horizont 10 800 s) hat bei 40 m den Median 7 824 s bei 24 von 24 Läufen mit Einsatz: anderer Zeitschritt, anderer Horizont, nicht mit den 6 840 s vergleichbar |
| Zeitlücke bei fester Lücke 30 m (Zeitlücken-Reihe, dt 0,1 s, Horizont 7200 s) | stabil bis T = 1,0 s, ab T = 1,2 s Stau-Welle in 24 von 24 Läufen; Simulation und Ring-Theorie stimmen in 12 von 12 Zellen überein (Zelle = Lücke und Zeitlücke; „Simulation instabil“ heißt Stau-Welle nach 7200 s in mehr als der Hälfte der 24 Läufe, „Theorie instabil“ heißt Ring-Rate über null); die Grenze liegt bei T = 1,096 s (Ring) bzw. 1,000 s (Strang). Die Rate wächst bei fester Lücke 30 m mit T bis 0,00623 je s bei T = 1,7 s und liegt bei T = 2,4 s bei 0,00522 (nicht streng monoton: 0,00574 bei 2,0 s, 0,00581 bei 2,1 s). Die 30 m dieser Reihe sind nicht die 30,8 m des Standardfalls |
| Zeitlücke bei fester Geschwindigkeit (Rechnung, keine Simulation) | Strangrand für T = 1,0 bis 2,0 s bei 10, 15 und 20 m/s negativ (stringinstabil) und mit größerem T weniger negativ (geprüft bei T = 1,0, 1,3, 1,6 und 2,0 s); die größte Rate des Rings über Lücken von 8 bis 60 m sinkt mit T (0,0349 je s bei 0,8 s, 0,0142 bei 1,6 s, 0,0085 bei 2,0 s). Die Richtung hängt also an dem, was man festhält: bei fester Lücke 30 m macht größeres T den Ring instabiler (stabil bis T = 1,0 s, instabil ab 1,2 s), bei fester Geschwindigkeit ist der Strang mit größerem T weniger instabil |
| Verschiedene Fahrer (T und v0, beide mit derselben Streuung von 0, 10 und 20 %) bei 40 m (Streuungsreihe, dt 0,1 s, Horizont 7200 s) | Läufe mit Stau-Welle nach 7200 s: 9, 5 und 0 von 24 bei 0, 10 und 20 % Streuung; bei 37 m 24, 24 und 2 von 24; gemessen ist die Stau-Welle bis zum Horizont, nicht die Stabilität der Kette |
| Rauschen über der Grenze (Streuungsreihe, dt 0,1 s, nach 7200 s, 24 Läufe je Zelle) | bis σ_a = 0,05 steigt die Fensterspanne bei 44 und 52 m höchstens auf 1,5 m/s; bei σ_a = 0,2 überschreitet das Rauschen allein 2 m/s (48 von 48 Läufen), über 5 m/s in 4 von 24 Läufen bei 44 m und 0 von 24 bei 52 m |
| ACC-Gesetz (K ACC-Fahrzeuge von 40, gleichmäßig verteilt; Reglersteigung h = 2,4 s) bei 40 m, Läufe mit Stau-Welle nach 7200 s (ACC-Reihe, dt 0,1 s) | 9 von 24 ohne ACC, 21 von 24 mit K = 1, 24 von 24 mit K = 4: **mehr Läufe mit Stau-Welle nach 7200 s als ohne ACC**; die Einsatzzeit ist nicht getrennt untersucht. **Vermutung (nicht gezeigt):** die IDM-Fahrer haben im gemischten Gleichgewicht engere Lücken, 39,7 m bei K = 1 und 38,6 m bei K = 4 statt 40 m. Kontrolllauf (reiner IDM-Ring N = 40, alle Lücken gleich 39,66 bzw. 38,64 m, dt 0,1 s, 24 Läufe mit denselben Anfangsstörungen, 7200 s): 23 bzw. 24 von 24 mit Stau-Welle, gegen 9 von 24 bei 40 m (Messung dieser README, nicht in den eingefrorenen Reihen). Der Anteil ändert sich in diesem Bereich also steil mit der Lücke; das macht die Vermutung plausibel, ersetzt aber keinen Lauf des gemischten Rings |
| ACC mit Reglersteigung h = 1,0 s und K = 4 bei 40 m (ACC-Reihe, dt 0,1 s) | 0 von 24 nach 10 800 s; die IDM-Lücke verschiebt sich auf 41,8 m, über die Grenze 41,45 m: ein Dämpfungsbeitrag des Reglers ist damit nicht gezeigt |
| Wellengeschwindigkeit (Front-Verfolgung, Ring mit 40 Fahrzeugen; Wellenreihe, dt 0,1 s) | −12,9 bis −9,9 km/h bei Lücken von 10 bis 30 m und −6,8 bis −3,6 km/h bei 35 bis 37,5 m; die Stau-Welle läuft in diesen Zellen entgegen der Fahrtrichtung, **Ausnahme** Ring mit 100 Fahrzeugen bei 40 m: die noch kleine Welle läuft mit der Fahrtrichtung (siehe Korrekturen); Staudichte-Ast des IDM −15,75 km/h: die gemessene Front liegt betragsmäßig darunter, ebenso unter dem Wert des Originals (etwa −15 km/h), der Grund ist nicht untersucht; je Zelle ein Lauf, kein Streuungsmaß |

## Ehrliche Grenzen

* Die Grenze 41,45 m gilt für unendlich lange Zeit; die Simulation zeigt sie nur bei gegebenem Horizont. Der Anteil nahe der Grenze hängt vom Zeitschritt ab und schwankt zwischen Messreihen mit anderen Seeds mehr, als der Standardfehler erwarten lässt: Zahlen nahe der Grenze nicht als Punktwerte lesen.
* Die Anteile „von 24 Läufen“ sind Anteile gepaarter Läufe eines Modells, keine Wahrscheinlichkeiten einer echten Stau-Welle.
* Ring, gleiche Fahrer, Tabelle I: eine echte Straße ist kein Ring; die Parameter sind nicht kalibriert.
* **ACC:** ein selbst gewähltes Gesetz, kein Serienfahrzeug; h ist die Reglersteigung, nicht die Zeitlücke. Die Aussagen gelten nur für dieses Gesetz, bei 30,8 und 40 m, mit K ACC-Fahrzeugen von 40 (K = 0, 1 und 4 in der eingefrorenen Reihe, K = 0, 1, 2 und 4 im Live-Regler). Die Zeilen mit h = 1,0 bei 30,8 m haben Auffahren und sind nicht auswertbar.
* Verschiedene Fahrer: in diesem Aufbau (jeder startet im Gleichgewicht seiner Parameter, mittlere Lücke fest) treten bis 7200 s seltener Stau-Wellen auf; ob die Kette dadurch stabiler wird, und der Mechanismus sind nicht untersucht (eine lineare Stabilitätsrechnung der gemischten Kette gibt es hier nicht).
* Die Stringstabilitätsbedingung ist eine eigene Umformung. Die Parameter der Tabelle I sind nur über eine Zusammenfassung der Seite gelesen (Lesestufe T, Teile), nicht im Volltext des Originals; die Grenzwerte (41,45 m, 43,58 m, 43,98 m) sind an keiner Quelle geprüft, nur gegen Eigenwerte und die volle Jacobi-Matrix (Orakel). Das Original nennt für die Front etwa −15 km/h; am Original zu prüfen.
* Nur mit dem Testwerkzeug von Streamlit (AppTest) geprüft, nicht mit Mausklicks im Browser, nicht unter Linux/Docker.

## Befunde und Korrekturen gegenüber dem Plan

Geänderte Aussagen zuerst; die Messung wurde mit dem Erzeuger dieser Demo neu erhoben, nicht die Aussage der Messung angepasst.

* **Anteil bei 40 m nach 7200 s:** der Plan nannte 0,46 ± 0,10; hier 6 von 24 (0,25) bei dt 0,05 s (Grenzreihe) und 9 von 24 bei dt 0,1 s (Streuungsreihe). Die Abhängigkeit vom Zeitschritt (10, 4 und 2 von 12 bei dt 0,2, 0,1 und 0,05 s) ist ein Grund für die Abweichung zum Plan; wie viel der Streuung sie erklärt, ist nicht bestimmt, denn die Zeitschritte der älteren Reihen sind nicht dokumentiert.
* **Einsatzzeit bei 40 m:** Median 7 824 s (Plan: 7308 s; Grenzreihe, dt 0,05 s, Horizont 10 800 s, 24 von 24 Läufen mit Einsatz); bei 40,5 m zeigen nur 3 von 24 Läufen bis 10 800 s eine Stau-Welle.
* **Rate bei 41 m:** 12 % über dem Eigenwert (dt 0,05 s), also abhängig vom Zeitschritt (dt 0,2 s: 0,00034, 0,1 s: 0,00029, 0,05 s: 0,00026 je s gegen 0,00023); bei dt 0,2 s gilt das Std-Fenster, bei 0,1 und 0,05 s das Zeitfenster.
* **Rauschen:** bei σ_a = 0,2 m/s^1,5 überschreitet das Rauschen allein die 2-m/s-Schwelle (48 von 48 Läufen bei 44 und 52 m); die Einsatzzeiten dieser Spalte stehen deshalb nicht in der Grafik. Der Plan sagte „oberhalb keine Stau-Welle (> 5 m/s)“: das gilt bei 52 m (0 von 24), bei 44 m nicht (4 von 24 über 5 m/s).
* **Neu gegenüber dem Plan:** mit verschiedenen Fahrern treten in diesem Aufbau bis 7200 s seltener Stau-Wellen auf (Tabelle oben); ob der Ring dadurch stabiler wird, ist nicht untersucht.
* **Wellengeschwindigkeit:** nicht monoton in der Lücke (Front-Verfolgung −12,6 km/h bei 10 m, −10,0 bei 15 m, −12,9 bei 20 m); je Zelle ein Lauf, die Ursache ist nicht untersucht; die drei Messwege stimmen innerhalb 3,1 % (Rankine-Hugoniot gegen Front-Verfolgung) und 0,3 % (Kreuzkorrelation gegen Front-Verfolgung) überein (größte relative Abweichung über alle Zellen mit negativer Front-Geschwindigkeit, N = 40 und N = 100). Bei N = 100 und 40 m läuft die noch kleine Stau-Welle mit der Fahrtrichtung (16,1 km/h).
* **Rauschen-Nachmessung (Plan B9a):** 40 m: 8 von 24 mit Einsatz, Median 6536 s; hier 9 von 24, 6 840 s (Streuungsreihe, dt 0,1 s, Horizont 7200 s); mit σ_a = 0,02 und 0,05: 3443 und 1969 s im Plan, hier 3 292 und 1 906 s.
* **Preset „Kleine Zeitlücke“:** T = 0,9 s statt 1,0 s: bei 30 m und T = 1,0 s liegt der Strang mit einem Rand von 0,0000018 genau auf der Grenze, das Urteil „stringstabil“ wäre eine Rundungsfrage.

## Literatur

Alle Angaben vor Veröffentlichung am Original zu prüfen; kein Aufsatz wurde im Volltext gelesen. Lesestufen: T Teile (über die Zusammenfassung der Seite), K Kurzfassung.

* Treiber, Hennecke, Helbing (2000), *Congested traffic states in empirical observations and microscopic simulations*, Phys. Rev. E 62, 1805 (arXiv cond-mat/0002177): IDM und Tabelle I (Lesestufe T).
* arXiv 1911.11805, *Robustness analysis of car-following models for full speed range ACC systems*: allgemeine lineare Stringstabilitätsbedingung, Gl. 7 (Lesestufe T).
* Gunter u. a. (2019), arXiv 1905.02108, und Stern u. a. (2018), arXiv 1705.01693: Zusammenfassungen gelesen (Lesestufe K); beides ist keine Aussage über das ACC-Gesetz dieser Demo.

## Tests

220 Tests (Laufzeit 144 Sekunden in einem Lauf mit dem Test-venv und `OMP_NUM_THREADS=1`; frühere Läufe brauchten je nach Last des Rechners bis rund 190 Sekunden): Handrechnungen zum IDM (Beschleunigung, Gleichgewicht, Staudichte, Ableitungen gegen Complex-Step und finite Differenzen), Stringstabilität (Strangrand gegen Frequenzgang, Ring gegen die volle Jacobi-Matrix, kritische Lücken je Zeitlücke),
Ringsimulation (Gleichgewicht bleibt, Lückensumme, Zählerrauschen reproduzierbar, Einsatz und Rate), ACC (Gesetz von Hand, Reglersteigung, gemischtes Gleichgewicht), Wellenmessung (Impulse mit bekannter Geschwindigkeit, Rankine-Hugoniot von Hand),
Verdikte an von Hand gesetzten Werten, Presets samt ihrer Behauptungen, Aufbau der eingefrorenen Reihen, Eckfall-Matrix über alle Regler, Kopien (modul_frisch, sst_rng), AppTest-Rauchtest, Layout, Footer, Laufzeit-Importe, **Orakel gegen die Definition** (`tests/test_oracle_stringstabilitaet.py`: eigenes IDM; eigenes Runge-Kutta vierter Ordnung gegen den Eigenwert, **nur** für einen Ring mit N = 22 bei 30 und 33 m (Rate innerhalb 5 %) und das Vorzeichen bei 40 m; Frequenzgang-Scan gegen den Strangrand bei sechs Lücken und die Strang-Grenze) und `tests/test_claims.py` (jede Zahl der Messzeilen dieser README, nicht die Plan-Zitate und nicht die Zahl des Kontrolllaufs).
Die Prüfung gegen die volle Jacobi-Matrix steht in `tests/test_stability.py` (N = 10 bei 30,8, 41 und 43 m, N = 12 bei 33 m und T = 1,3 s); die Grenzen 41,45 m und 43,58 m sind nicht gegen Runge-Kutta geprüft.
Testzusammensetzung und Zahlen gelten für diese README; die eingefrorenen Reihen prüft `python tools/sst_make_tables.py --check`.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (Port 11309, keine Nutzungsstatistik) |
| `app.py` | Streamlit-App (Experimente 1 bis 7, Annahmen, 📐-Expander) |
| `modul_frisch.py` | Neu laden der Hilfsmodule nach einem Update (Kopie aus dem Portfolio) |
| `requirements.txt`, `requirements-dev.txt` | Laufzeit-Bibliotheken (ungepinnt), dazu pytest |
| `sst_idm.py` | IDM, Gleichgewicht, Staudichte, Ableitungen |
| `sst_stability.py` | Strangrand, Ring-Eigenwerte, kritische Lücken, Frequenzgang |
| `sst_acc.py` | ACC-Gesetz, Reglersteigung, gemischtes Gleichgewicht |
| `sst_ring.py` | Ringsimulation (vektorisiert), Rauschen, Einsatz, Raten, Anteile |
| `sst_waves.py` | Wellengeschwindigkeit auf drei Wegen |
| `sst_rng.py` | SplitMix64 (Kopie der Vorlage) |
| `sst_tables.py` | Leser der eingefrorenen Reihen |
| `sst_constants.py`, `sst_presets.py`, `sst_layout.py` | Regler-Grenzen und Presets, Permalink, fester Kopf |
| `sst_evaluation.py` | Live-Analyse und alle Verdikte (reine Funktionen) |
| `sst_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `data/sst_*.json` | eingefrorene Messreihen (Grenze, Zeitlücke, Streuung, ACC, Wellen) |
| `tools/sst_make_tables.py` | Erzeuger der Reihen, `--check` rechnet Stichproben neu |
| `tests/` | siehe Abschnitt Tests |

## Bewusst nicht umgesetzt

Nagel-Schreckenberg und Regel 184 (anderer Weg zum Stau), offene Strecke mit Zu- und Abfahrten, andere Folgemodelle, Kalibrierung an Messdaten, handelsübliche ACC-Systeme, ein Zeitschrittverfahren höherer Ordnung als Vergleich (das Original legt keines fest).

## Lokal ausführen

```
pip install -r requirements.txt
streamlit run app.py
```

Tests: `pip install -r requirements-dev.txt`, dann `python -m pytest tests`.

Gebaut mit Streamlit, Plotly und numpy.

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
