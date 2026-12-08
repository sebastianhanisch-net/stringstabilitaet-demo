"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets.

Komplexität am Slider-Maximum (Rechenbudget, DEMO-PLAYBOOK 1c): ein Lauf braucht Schritte = Horizont/dt mit dt = 0,1 s, je Schritt O(N) numpy-Operationen auf einem Ring
(Maximum: 7200 s → 72 000 Schritte, N = 100). Mehrere Läufe zugleich (Experiment „Wie lange dauert es?“: 12 Ringe, Horizont höchstens 7200 s) kosten nur wenig mehr, weil sie
vektorisiert laufen. Alles Längere (Raster der Grenze, 24 Läufe je Zelle, 10 800 s, dt 0,05 s) steht eingefroren in data/*.json (Erzeuger tools/sst_make_tables.py)."""

from sst_idm import TABLE_I, VARIANT_V1

GAP_MIN, GAP_MAX, DEFAULT_GAP = 15.0, 60.0, 30.8
N_MIN, N_MAX, DEFAULT_N = 10, 100, 40
T_MIN, T_MAX, DEFAULT_T = 0.8, 2.4, TABLE_I.T
A_MIN, A_MAX, DEFAULT_A = 0.3, 2.0, TABLE_I.a
B_MIN, B_MAX, DEFAULT_B = 1.0, 3.0, TABLE_I.b
HORIZONS = (1800, 3600, 7200)
DEFAULT_HORIZON = 3600
SEED_MAX, DEFAULT_SEED = 999999, 4201
LIVE_DT = 0.1            # s: Zeitschritt der Live-Läufe (die eingefrorene Reihe der Grenze rechnet mit 0,05 s)
LIVE_RUNS = 12           # Ringe im Experiment „Wie lange dauert es?“
PRESET_SEED_BASE = 4201

# Anzeige
COLOR_STD = "#4c78a8"
COLOR_THEORY = "#e45756"
COLOR_RING = "#2F6B65"
COLOR_STRING = "#b279a2"
COLOR_GREY = "rgba(150,150,150,0.55)"
HORIZON_COLORS = {1800: "#9ecae9", 3600: "#6baed6", 7200: "#3182bd", 10800: "#08519c"}

PRESETS = {
    "Standardfall: dichter Ring (30,8 m)": {"gap": DEFAULT_GAP, "N": DEFAULT_N, "T": DEFAULT_T, "a": DEFAULT_A, "b": DEFAULT_B, "horizon": DEFAULT_HORIZON, "seed": DEFAULT_SEED},
    "Nahe der Grenze: 40 m, 7200 s": {"gap": 40.0, "N": DEFAULT_N, "T": DEFAULT_T, "a": DEFAULT_A, "b": DEFAULT_B, "horizon": 7200, "seed": DEFAULT_SEED},
    "Über der Grenze: 44 m (kein Effekt)": {"gap": 44.0, "N": DEFAULT_N, "T": DEFAULT_T, "a": DEFAULT_A, "b": DEFAULT_B, "horizon": DEFAULT_HORIZON, "seed": DEFAULT_SEED},
    "Ring stabil, Strang instabil: 42,5 m": {"gap": 42.5, "N": DEFAULT_N, "T": DEFAULT_T, "a": DEFAULT_A, "b": DEFAULT_B, "horizon": DEFAULT_HORIZON, "seed": DEFAULT_SEED},
    "Kleine Zeitlücke: 30 m, T = 0,9 s (kein Effekt)": {"gap": 30.0, "N": DEFAULT_N, "T": 0.9, "a": DEFAULT_A, "b": DEFAULT_B, "horizon": DEFAULT_HORIZON, "seed": DEFAULT_SEED},
    "Variante: zweiter Parametersatz (V1)": {"gap": 30.0, "N": DEFAULT_N, "T": VARIANT_V1.T, "a": VARIANT_V1.a, "b": VARIANT_V1.b, "horizon": DEFAULT_HORIZON, "seed": DEFAULT_SEED},
}
PRESET_HELP = {
    "Standardfall: dichter Ring (30,8 m)": "40 gleiche Fahrer mit den Parametern der Tabelle I auf einem Ring, Nettolücke 30,8 m: weit unter der Grenze, die Stau-Welle entsteht von selbst aus 0,2 m Positionsrauschen.",
    "Nahe der Grenze: 40 m, 7200 s": "Nettolücke 40 m, knapp unter der Ringgrenze: die Anfangsstörung wächst so langsam, dass die Stau-Welle bei 7200 s je nach Zufalls-Seed gerade einsetzt oder noch nicht.",
    "Über der Grenze: 44 m (kein Effekt)": "Nettolücke 44 m, über der Grenze des Rings und des Strangs: die Störung klingt ab, es entsteht keine Stau-Welle.",
    "Ring stabil, Strang instabil: 42,5 m": "Der Ring mit 40 Fahrzeugen ist bei 42,5 m stabil, der unendlich lange Strang nicht: nur bestimmte Wellenlängen passen auf den Ring. Mit N = 100 wäre der Ring instabil.",
    "Kleine Zeitlücke: 30 m, T = 0,9 s (kein Effekt)": "Bei fester Lücke 30 m und kleiner Zeitlücke T bleiben Ring und Strang stabil; mit T = 1,2 s oder größer entsteht eine Stau-Welle (Experiment 4).",
    "Variante: zweiter Parametersatz (V1)": "Anderer in der Literatur genannter Parametersatz (T 1,5 s, a 1,4 m/s², b 2,0 m/s²): die Grenze verschiebt sich zu kleineren Lücken, bei 30 m bleibt der Ring stabil. Die Parameter des IDM sind in den Quellen nicht eindeutig.",
}
