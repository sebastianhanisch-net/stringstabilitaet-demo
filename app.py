"""Stau ohne Engpass: IDM und Stringstabilität - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Ein Ring aus gleichen Fahrern nach dem Intelligent-Driver-Modell (IDM): ab welcher Nettolücke entsteht ohne Engpass von selbst eine Stau-Welle,
was sagt die Rechnung (Eigenwert), was die Simulation (Horizont, Zeitschritt, Rauschen, verschiedene Fahrer), und was ändert ein ACC-Gesetz?
Alle Daten sind erfunden, alle Parameter Annahmen; die Befunde sind Modellbefunde, nichts über echte Straßen.

Lauffähig mit: streamlit run app.py
"""
# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import numpy as np
import streamlit as st

import sst_acc
import sst_constants as C
import sst_evaluation as ev
import sst_ring as R
import sst_stability as S
import sst_tables as TB
import sst_visualization as V
from sst_idm import TABLE_I, density_per_km, jam_branch_speed_kmh, jam_density_per_km
from sst_layout import dunkles_design, kopf_css
from sst_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Stau ohne Engpass – Sebastian Hanisch", layout="wide")

DE = ev.fmt


@st.cache_data(show_spinner=False)
def _analysis(settings):
    return ev.analyse(settings)


@st.cache_data(show_spinner=False)
def _theory_tables():
    """Billige Theorie-Größen für die Texte: kritische Lücken des Rings N = 40 und des Strangs."""
    return S.ring_critical_gap(40), S.string_critical_gap()


@st.cache_data(show_spinner=False)
def _ring_rate_curve(T_values, gap, N):
    return [S.ring_growth(N, gap, TABLE_I, T) for T in T_values]


@st.cache_data(show_spinner=False)
def _fixed_speed_curves(T_values, speeds):
    return {v: [S.string_margin_at_speed(v, T) for T in T_values] for v in speeds}


@st.cache_data(show_spinner=False)
def _max_rates(T_values):
    return [S.max_ring_rate(40, T) for T in T_values]


@st.cache_data(show_spinner=False)
def _t_krit(gaps):
    return [(g, S.critical_time_gap(g, None), S.critical_time_gap(g, 40)) for g in gaps]


@st.cache_data(show_spinner=False)
def _onset_batch(gap, sigma_a, scale, horizon):
    return ev.run_onset_batch(gap, sigma_a, scale, horizon)


RING_CRIT, STRING_CRIT = _theory_tables()

# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in sst_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🚗 Stau ohne Engpass: IDM und Stringstabilität")
st.markdown(
    f"""
Auf einem **Ring aus 40 gleichen Fahrern** (Intelligent-Driver-Modell, IDM) entsteht ohne Baustelle, Unfall oder Zufallsbremsung von selbst eine **Stau-Welle**, wenn die **Nettolücke** zwischen den Fahrzeugen
klein genug ist: die Fahrzeugkette ist dann **stringinstabil** (englisch String Instability). Die Demo vergleicht die **Rechnung** (Eigenwerte am Gleichgewicht: für N = 40 Grenze bei
{DE(RING_CRIT, 2)} m, für die unendlich lange Kolonne bei {DE(STRING_CRIT, 2)} m) mit der **Simulation** und zeigt, wo beide auseinandergehen: beim Horizont, beim Zeitschritt, beim Rauschen und bei verschiedenen Fahrern.
Zum Schluss steht ein **ACC-Gesetz** (adaptive Abstandsregelung, englisch Adaptive Cruise Control), das für h = 2,4 s (lineare Rechnung mit Verzug) stringstabil ist, im gemischten Ring bei 40 m nach 7200 s aber in mehr Läufen eine Stau-Welle zeigt als ohne ACC (9, 21 und 24 von 24 Läufen bei K = 0, 1 und 4).

**Alle Daten sind erfunden, alle Parameter Annahmen; die Befunde sind Modellbefunde und sagen nichts über echte Straßen.** Weiter unten: die **Experimente 2 bis 7**, **🚧 Wo die Annahmen enden**, **⚠️ Annahmen, Grenzen und bekannte Probleme** und
der Expander **📐 Mathematische Formulierung**. Eine Fassung ohne Formeln öffnet **💬 In einfachen Worten**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/stau-aus-dem-nichts-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Auf einer freien Strecke kann der Verkehr plötzlich stocken, ohne dass ein Unfall oder eine Baustelle der Grund ist. Die Demo baut das nach: 40 gleiche Fahrer fahren im Kreis hintereinander, und jeder reagiert nur auf den Wagen vor sich. Ist die Lücke zwischen den Wagen klein genug, wächst eine winzige Störung von Wagen zu Wagen, und es entsteht von selbst eine **Stau-Welle**, die in den gezeigten Läufen entgegen der Fahrtrichtung zurückläuft. Die Rechnung nennt dafür eine Grenze der Lücke. Die Simulation zeigt dieselbe Grenze erst nach langer Laufzeit, deshalb gehört zu jedem Urteil die Beobachtungsdauer. Alle Daten sind erfunden; die Befunde sind Modellbefunde und sagen nichts über echte Straßen.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/stau-aus-dem-nichts-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert das IDM auf dem Ring", expanded=True):
    st.markdown(
        """
1. **Fahrzeugfolgen (englisch Car-Following):** Jedes Fahrzeug beschleunigt oder bremst nach dem **Intelligent-Driver-Modell** (Treiber, Hennecke und Helbing 2000) aus drei Größen: der eigenen Geschwindigkeit *v*,
   der **Nettolücke** *s* zum Vordermann (Stoßstange bis Stoßstange ohne Fahrzeuglänge) und der Annäherungsgeschwindigkeit Δv. Die Parameter (Wunschgeschwindigkeit 120 km/h, **Zeitlücke** T = 1,6 s, Mindestlücke 2 m, Beschleunigung a = 0,73 m/s², Wunschverzögerung b = 1,67 m/s²) stammen aus Tabelle I des Aufsatzes; sie sind in der Literatur nicht eindeutig.
2. **Ring:** 40 Fahrzeuge (einstellbar: 10 bis 100) fahren im Kreis, jedes folgt dem nächsten. Alle starten im **Gleichgewicht** (gleiche Lücke, gleiche Geschwindigkeit) plus 0,2 m Positionsrauschen als Anfangsstörung. Es gibt keinen Engpass.
3. **Stringstabilität (Stabilität der Fahrzeugkette):** Wächst die Störung, wenn sie von Fahrzeug zu Fahrzeug weitergereicht wird? Die Rechnung linearisiert das IDM am Gleichgewicht und bestimmt den größten **Eigenwert** (Wachstumsrate je Sekunde) der Ringmoden; die Simulation zählt, wann die Geschwindigkeiten um mehr als 2 m/s auseinanderlaufen (**Stau-Welle**).
4. **Ring und Strang:** Auf dem Ring passen nur bestimmte Wellenlängen; der **Strang** (unendlich lange Kolonne, N → ∞) ist die strengere Rechnung. Das Verdikt der Demo kommt aus dem **Ring**, der Strang steht als Zweitzeile.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Ring und Lücke**")
    gap = st.slider("Nettolücke s [m]", *bounds("gap_slider"), step=0.1, key="gap_slider",
                    help=f"Mittlere Nettolücke im Gleichgewicht (Fahrzeuglänge 5 m kommt dazu). Grenze des Rings mit 40 Fahrzeugen bei Tabelle I: {DE(RING_CRIT, 2)} m.")
    n = st.slider("Fahrzeuge im Ring N", *bounds("n_slider"), key="n_slider", help="Je kleiner der Ring, desto weniger Wellenlängen passen hinein: die Grenze rückt zu kleineren Lücken.")
    horizon = st.select_slider("Horizont [s]", options=list(C.HORIZONS), key="horizon_slider", help="Simulierte Zeit des Laufs; längere Horizonte rechnen länger.")
    st.markdown("**IDM-Parameter** (Annahmen, Tabelle I voreingestellt)")
    T_in = st.slider("Zeitlücke T [s]", *bounds("t_slider"), step=0.1, key="t_slider", help="Wunsch-Zeitlücke zum Vordermann.")
    a_in = st.slider("Beschleunigung a [m/s²]", *bounds("a_slider"), step=0.01, key="a_slider")
    b_in = st.slider("Wunschverzögerung b [m/s²]", *bounds("b_slider"), step=0.01, key="b_slider")
    st.markdown("**Zufall**")
    seed = st.number_input("Zufalls-Seed der Anfangsstörung", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neue Anfangsstörung generieren", width="stretch", on_click=randomize_seed)

sync_query_params({"gap_slider": float(gap), "n_slider": int(n), "t_slider": float(T_in), "a_slider": float(a_in), "b_slider": float(b_in), "horizon_slider": int(horizon), "seed_input": int(seed)})

settings = ev.Settings(float(gap), int(n), float(T_in), float(a_in), float(b_in), int(horizon), int(seed))
with st.spinner(f"Simuliere {horizon} s auf dem Ring mit {n} Fahrzeugen …"):
    a = _analysis(settings)

# --- Experiment 1: Ergebnis des Laufs --------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Experiment 1: Wann kippt der Ring?")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Kritische Lücke, Ring N = " + str(settings.N), f"{DE(a.ring_crit, 2)} m", delta=f"{DE(settings.gap - a.ring_crit, 2)} m gegen die Lücke", delta_color="off")
m2.metric("Kritische Lücke, Strang (N → ∞)", f"{DE(a.string_crit, 2)} m", delta="Zweitzeile", delta_color="off")
m3.metric("Wachstumsrate des Rings", f"{DE(a.ring_rate, 5)} je s", delta=("wächst" if a.ring_rate > 0 else "klingt ab"), delta_color="off")
m4.metric("Dichte · Fluss im Gleichgewicht", f"{DE(a.density, 1)} Fz/km · {ev.fmt_int(a.flow)} Fz/h", delta="Staudichte " + DE(jam_density_per_km(), 1) + " Fz/km", delta_color="off")

c1, c2 = st.columns(2)
with c1:
    st.markdown("**Geschwindigkeit je Fahrzeug über der Zeit** (Fahrzeug *i* folgt *i* + 1; rot langsam, grün schnell): Stau-Wellen laufen als schräge Streifen.")
    st.plotly_chart(V.fig_spacetime(a.sim["coarse_v"], float(settings.horizon)), width="stretch", key="spacetime_chart")
with c2:
    st.markdown("**Standardabweichung der Geschwindigkeiten** (logarithmisch) gegen die Gerade des Eigenwerts.")
    st.plotly_chart(V.fig_std(a.sim["std"][0], a.ring_rate, a.measured_rate), width="stretch", key="std_chart")
st.caption(f"Ein Lauf, {settings.N} Fahrzeuge, Zeitschritt {DE(C.LIVE_DT, 1)} s, Zufalls-Seed {settings.seed}. Kleinste Nettolücke zu den Aufzeichnungszeitpunkten: {DE(float(a.sim['min_gap'][0]), 2)} m. "
           "Stau-Welle := Spanne der Geschwindigkeiten über alle Fahrzeuge im 300-s-Fenster über 2 m/s. Die Schwelle ist klein: sie sagt, dass die Welle beginnt, nicht wie stark sie wird, und verlangt keinen Stillstand.")

st.markdown("## ❓ Kernfrage: Entsteht bei dieser Lücke ohne Engpass eine Stau-Welle?")
kind, text = ev.verdict_ring(a)
getattr(st, kind)(text)
kind, text = ev.verdict_wave_speed(a)
getattr(st, kind)(text)
if settings.params() != TABLE_I:
    st.caption("Hinweis: Die IDM-Parameter sind in den Quellen nicht eindeutig (die Literatur nennt mehrere Sätze); die Grenze verschiebt sich mit T, a und b.")

st.markdown("---")

# --- Experiment 2: Grenze --------------------------------------------------------------------------------------------------------------------

grenze = TB.load("grenze")
st.subheader("🔬 Experiment 2: Grenze – Rechnung gegen Simulation")
st.caption("Eingefroren: 25 Lücken × 24 gepaarte Läufe (dieselben 24 Anfangsstörungen für jede Lücke), Ring N = 40, Tabelle I, bis 10 800 s, Zeitschritt 0,05 s "
           "(Erzeuger `tools/sst_make_tables.py`). Stau-Welle = Spanne über 2 m/s im 300-s-Fenster vor dem Zeitpunkt.")
st.plotly_chart(V.fig_grenze(grenze["rows"], RING_CRIT, STRING_CRIT), width="stretch", key="grenze_chart")
ring_rate_fn = lambda g: S.ring_growth(40, g)
st.plotly_chart(V.fig_rates(grenze["rows"], ring_rate_fn), width="stretch", key="rate_chart")
tab_rows = []
for r in grenze["rows"]:
    rate, window = ev.preferred_rate(r)
    tab_rows.append({
        "Nettolücke [m]": DE(r["gap"], 2), "Dichte [Fz/km]": DE(float(density_per_km(r["gap"])), 1), "Eigenwert Ring [1/s]": DE(S.ring_growth(40, r["gap"]), 5),
        "gemessene Rate [1/s]": "–" if window == "" else f"{DE(rate, 5)} ({window})",
        "Stau-Welle nach 7200 s": f"{TB.share_count(r, 7200)} von {r['n']}", "Stau-Welle nach 10 800 s": f"{TB.share_count(r, 10800)} von {r['n']}",
        "Einsatz Median [s]": "–" if r["onset_median"] is None else f"{ev.fmt_int(r['onset_median'])} ({r['onset_n']} von {r['n']} Läufen)",
    })
st.dataframe(tab_rows, hide_index=True, width="stretch")
with st.expander("Zeitschritt: Rate und Anteil nahe der Grenze hängen von dt ab"):
    dt_tab = []
    for r in grenze["dt_rows"]:
        rate, window = ev.preferred_rate(r)
        dt_tab.append({"Nettolücke [m]": DE(r["gap"], 1), "dt [s]": DE(r["dt"], 2), "gemessene Rate [1/s]": DE(rate, 5), "Eigenwert Ring [1/s]": DE(S.ring_growth(40, r["gap"]), 5),
                       "Abweichung": f"{DE((rate / S.ring_growth(40, r['gap']) - 1) * 100, 0)} %", "Fenster der Rate": window, "Stau-Welle nach 7200 s": f"{TB.share_count(r, 7200)} von {r['n']}", "Läufe": r["n"]})
    st.dataframe(dt_tab, hide_index=True, width="stretch")
    st.caption("12 gepaarte Läufe je Zelle, bis 10 800 s, mit eigenem Zufalls-Seed (nicht die ersten 12 der 24 Läufe der anderen Reihen); Rate nach der Regel von Experiment 2 (Std-Fenster, wenn dort mindestens die Hälfte der Läufe Messpunkte hat, sonst Zeitfenster 1800 bis 7200 s); "
               "das Zeitschrittverfahren ist ballistisch, das Original legt keines fest (am Original zu prüfen).")
kind, text = ev.verdict_grenze(grenze["rows"], grenze["dt_rows"], RING_CRIT, STRING_CRIT)
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 3: Einsatzzeit ---------------------------------------------------------------------------------------------------------------

streuung = TB.load("streuung")
st.subheader("🔬 Experiment 3: Wie lange dauert es?")
st.caption("Einsatzzeit = erste Sekunde mit Geschwindigkeitsspanne über 2 m/s; nur Läufe mit Einsatz bis 7200 s gehen in Median und Quartile ein (abgeschnittene Läufe sind nicht mitgezählt). "
           "Geschwindigkeitsrauschen σ_a in m/s^1,5: je Schritt dv = σ_a √dt · N(0, 1). Eingefroren: 24 gepaarte Läufe je Zelle, 7200 s, dt 0,1 s. "
           "Die Grafik zeigt σ_a bis 0,05; bei σ_a = 0,2 überschreitet das Rauschen allein die 2-m/s-Schwelle (Experiment 5).")
noise_rows = [r for r in streuung["noise_rows"] if r["gap"] <= 40.0 and r["sigma_a"] <= 0.05]
st.plotly_chart(V.fig_onset(noise_rows, "gap", "Nettolücke [m]", "sigma_a", lambda s: f"σ_a = {DE(s, 2)}"), width="stretch", key="onset_chart")
st.markdown("**Eigener Lauf (12 Ringe):**")
l1, l2, l3 = st.columns(3)
exp3_gap = l1.selectbox("Nettolücke [m]", [30.0, 34.0, 37.0, 39.0, 40.0], index=2, key="exp3_gap")
exp3_sigma = l2.select_slider("Rauschen σ_a [m/s^1,5]", options=[0.0, 0.02, 0.05], value=0.05, key="exp3_sigma")
exp3_scale = l3.select_slider("Anfangsstörung (Positionsrauschen) [m]", options=[0.02, 0.2, 2.0], value=0.2, key="exp3_scale")
exp3_horizon = st.select_slider("Horizont [s]", options=list(C.HORIZONS), value=3600, key="exp3_horizon")
if st.button(f"▶ {C.LIVE_RUNS} Läufe rechnen", key="exp3_run"):
    with st.spinner(f"Rechne {C.LIVE_RUNS} Ringe mit {exp3_horizon} s …"):
        st.session_state["exp3_result"] = ((exp3_gap, exp3_sigma, exp3_scale, exp3_horizon), _onset_batch(exp3_gap, exp3_sigma, exp3_scale, exp3_horizon))
res3 = st.session_state.get("exp3_result")
if res3 is not None and res3[0] == (exp3_gap, exp3_sigma, exp3_scale, exp3_horizon):
    kind, text = ev.verdict_live_onset(res3[1], exp3_gap, exp3_sigma, exp3_scale, exp3_horizon)
    getattr(st, kind)(text)
elif res3 is not None:
    st.caption("Die Regler haben sich seit dem letzten Lauf geändert: Läufe neu starten.")
kind, text = ev.verdict_onset(streuung["noise_rows"], 40.0)
getattr(st, kind)(text)
kind, text = ev.verdict_onset(streuung["noise_rows"], 37.0)
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 4: Zeitlücke -----------------------------------------------------------------------------------------------------------------

zl = TB.load("zeitluecke")
st.subheader("🔬 Experiment 4: Zeitlücke T – größer heißt nicht immer instabiler")
st.caption("Zwei Wege, T zu verändern: bei **fester Nettolücke** (mehr T heißt: der Fahrer will mehr Abstand, als da ist) oder bei **fester Geschwindigkeit** (die Gleichgewichtslücke wächst mit T mit). Ring N = 40.")
mode = st.radio("Was bleibt fest?", ["Nettolücke", "Geschwindigkeit"], horizontal=True, key="exp4_mode")
Ts = tuple(round(0.8 + 0.1 * i, 1) for i in range(0, 17))
if mode == "Nettolücke":
    g4 = st.slider("Feste Nettolücke [m]", 20.0, 44.0, 30.0, step=1.0, key="exp4_gap")
    rates = _ring_rate_curve(Ts, g4, 40)
    st.plotly_chart(V.fig_t_dependence(Ts, [(f"Ring N = 40, Lücke {DE(g4, 0)} m", rates, C.COLOR_RING)], "größte Wachstumsrate [1/s] (positiv: instabil)"), width="stretch", key="t_chart_gap")
    tk_ring, tk_string = S.critical_time_gap(g4, 40), S.critical_time_gap(g4, None)
    st.caption(f"Bei {DE(g4, 0)} m bleibt der Ring N = 40 bis T = {DE(tk_ring, 3)} s stabil (Strang: bis {DE(tk_string, 3)} s); darüber wächst die Störung.")
else:
    v4 = st.select_slider("Feste Geschwindigkeit [m/s]", options=[10.0, 15.0, 20.0], value=15.0, key="exp4_speed")
    curves = _fixed_speed_curves(Ts, (v4,))
    st.plotly_chart(V.fig_t_dependence(Ts, [(f"Strang-Rand bei {DE(v4, 0)} m/s", curves[v4], C.COLOR_STRING)], "Rand f_v²/2 + f_v f_Δv − f_s (≥ 0: stringstabil)"), width="stretch", key="t_chart_speed")
    mr = _max_rates((0.8, 1.2, 1.6, 2.0))
    st.caption("Größte Wachstumsrate des Rings N = 40 über Lücken von 8 bis 60 m: " + ", ".join(f"T = {DE(t, 1)} s: {DE(m, 4)} je s" for t, m in zip((0.8, 1.2, 1.6, 2.0), mr)) + ".")
tk = _t_krit((20.0, 25.0, 30.0, 35.0, 40.0))
st.dataframe([{"feste Lücke [m]": DE(g, 0), "T_krit Ring N = 40 [s]": DE(r, 3), "T_krit Strang [s]": DE(s_, 3)} for g, s_, r in tk], hide_index=True, width="stretch")
sim_rows = []
for T in sorted({r["T"] for r in zl["rows"]}):
    row = {"T [s]": DE(T, 1)}
    for g in (30.0, 35.0):
        r = TB.find(zl["rows"], gap=g, T=T)
        theory = "instabil" if ev.ring_theory_unstable(g, T) else "stabil"
        row[f"{DE(g, 0)} m: Simulation (Stau-Welle nach 7200 s)"] = f"{TB.share_count(r, 7200)} von {r['n']}"
        row[f"{DE(g, 0)} m: Ring-Theorie"] = theory
    sim_rows.append(row)
st.dataframe(sim_rows, hide_index=True, width="stretch")
kind, text = ev.verdict_zeitluecke(zl["rows"])
getattr(st, kind)(text)
st.caption("Die T_krit-Liste gilt für die angegebene feste Lücke; der Strang (N → ∞) ist strenger als der Ring N = 40, deshalb liegt sein T_krit darunter.")

st.markdown("---")

# --- Experiment 5: Fahrer und Rauschen -------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 5: Verschiedene Fahrer und Rauschen")
st.caption("Eingefroren, 24 gepaarte Läufe je Zelle, 7200 s. **Verschiedene Fahrer:** T und v0 je Fahrzeug unabhängig normalverteilt, beide mit derselben Streuung (0, 10 oder 20 % des Mittelwerts, nach unten bei 20 % des Mittelwerts abgeschnitten); Zeitschritt 0,1 s."
           "**Rauschen:** Geschwindigkeitsrauschen σ_a in m/s^1,5. Zahlen: Läufe von 24 mit Fensterspanne über 2 m/s nach 7200 s, dahinter die Läufe mit Spanne über 5 m/s und die größte Spanne.")
tab_noise = []
for g in sorted({r["gap"] for r in streuung["noise_rows"]}):
    row = {"Nettolücke [m]": DE(g, 0)}
    for sig in (0.0, 0.02, 0.05, 0.2):
        r = TB.find(streuung["noise_rows"], gap=g, sigma_a=sig)
        row[f"σ_a = {DE(sig, 2)}"] = f"{TB.share_count(r, 7200)} von 24 (über 5 m/s: {round(r['share5']['7200'] * 24)}; größte Spanne {DE(r['range_max']['7200'], 1)} m/s)"
    tab_noise.append(row)
st.dataframe(tab_noise, hide_index=True, width="stretch")
tab_het = []
for g in sorted({r["gap"] for r in streuung["het_rows"]}):
    row = {"Nettolücke [m]": DE(g, 0)}
    for h in (0.0, 0.1, 0.2):
        r = TB.find(streuung["het_rows"], gap=g, het=h)
        row[f"Streuung {DE(h * 100, 0)} %"] = f"{TB.share_count(r, 7200)} von 24"
    tab_het.append(row)
st.dataframe(tab_het, hide_index=True, width="stretch")
kind, text = ev.verdict_streuung(streuung["noise_rows"], streuung["het_rows"])
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 6: ACC -----------------------------------------------------------------------------------------------------------------------

acc = TB.load("acc")
st.subheader("🔬 Experiment 6: Reiter ACC – ein stringstabiles Gesetz, eine Frage")
st.markdown(
    """
**Das Gesetz (vollständig):** a = k_s (s − s0a − h v) + k_v (v_vor − v) mit k_s = 0,1 1/s², k_v = 0,4 1/s, s0a = 2 m; die Eingaben s, v, v_vor kommen um τ = 0,3 s verzögert an, a liegt in [−4, 2] m/s²; bei Annäherung
begrenzt eine Notbremsschicht a auf höchstens −Δv²/(2 (s − 2 m)), nie unter −9 m/s². Das ACC hat sein **eigenes Gleichgewicht** s = s0a + h v. **h ist die Reglersteigung** (Lückenzuwachs je m/s), **nicht die Zeitlücke**:
die tatsächliche Zeitlücke ist (s0a + h v)/v. Das ist **ein selbst gewähltes Gesetz, kein Serienfahrzeug**; die Zeile gilt nur für dieses Gesetz.
    """
)
e1, e2, e3, e4 = st.columns(4)
h6 = e1.slider("Reglersteigung h [s]", 0.5, 3.5, sst_acc.H_STABLE, step=0.1, key="exp6_h")
tau6 = e2.slider("Verzug τ [s]", 0.0, 0.8, sst_acc.TAU, step=0.1, key="exp6_tau")
K6 = e3.select_slider("ACC-Fahrzeuge K von 40", options=[0, 1, 2, 4], value=4, key="exp6_k")
g6 = e4.selectbox("mittlere Nettolücke [m]", [30.8, 40.0], index=1, key="exp6_gap")
w6, gacc = sst_acc.frequency_gain(h6, tau6)
w_idm, gidm = S.idm_frequency_gain(g6)
st.plotly_chart(V.fig_gain([(f"ACC allein (h = {DE(h6, 1)} s, τ = {DE(tau6, 1)} s)", w6, gacc, C.COLOR_RING), (f"IDM bei {DE(g6, 1)} m", w_idm, gidm, C.COLOR_THEORY)]), width="stretch", key="gain_chart")
mix = sst_acc.mixed_gaps(g6, 40, K6, h6)
st.markdown(
    f"**Gemischtes Gleichgewicht** ({K6} von 40 ACC bei mittlerer Lücke {DE(g6, 1)} m): Geschwindigkeit {DE(mix['v'], 2)} m/s, **Lücke der IDM-Fahrer {DE(mix['gap_idm'], 1)} m** (Ring-Grenze {DE(RING_CRIT, 2)} m)"
    + ("" if K6 == 0 else f", Lücke der ACC-Fahrzeuge {DE(mix['gap_acc'], 1)} m, ihre tatsächliche Zeitlücke {DE(mix['headway_acc'], 2)} s")
    + f". Kleinsignal-Rand des ACC ohne Verzug: stringstabil ab h = {DE(sst_acc.min_slope(), 1)} s; hier {'stabil' if sst_acc.slope_margin(h6) >= 0 else 'instabil'} (Rand {DE(sst_acc.slope_margin(h6), 3)})."
)
acc_tab = []
for r in acc["rows"]:
    t_last = 7200 if r["gap"] == 30.8 else 10800
    acc_tab.append({
        "mittlere Lücke [m]": DE(r["gap"], 1), "K": r["K"], "h [s]": "–" if r["K"] == 0 else DE(r["h"], 1),
        "Lücke IDM-Fahrer [m]": DE(r["gap_idm"], 1), "tats. Zeitlücke ACC [s]": "–" if r["headway_acc"] is None else DE(r["headway_acc"], 2),
        "Stau-Welle nach 7200 s": f"{TB.share_count(r, 7200)} von {r['n']}", f"Stau-Welle nach {ev.fmt_int(t_last)} s": f"{TB.share_count(r, t_last)} von {r['n']}",
        "Einsatz Median [s]": "–" if r["onset_median"] is None else ev.fmt_int(r["onset_median"]),
        "Hinweis": "nicht auswertbar: Auffahren" if not ev.acc_usable(r) else "",
    })
st.dataframe(acc_tab, hide_index=True, width="stretch")
kind, text = ev.verdict_acc(acc["rows"], RING_CRIT)
getattr(st, kind)(text)
st.caption("Eingefroren: 24 gepaarte Läufe je Zeile, dt 0,1 s, Seeds der Anfangsstörung wie in Experiment 2. Kriterium „dämpft“ vorab festgelegt: Anteil am Ende um mindestens 0,25 kleiner als ohne ACC oder Einsatzzeit mindestens verdoppelt. "
           "Literatur: Gunter u. a. 2019 (Zusammenfassung gelesen) fanden sieben handelsübliche ACC-Systeme stringinstabil, Stern u. a. (Zusammenfassung gelesen) dämpfen Wellen mit der Regelung eines einzelnen Fahrzeugs; beides ist keine Aussage über dieses Gesetz.")

st.markdown("---")

# --- Experiment 7: Wellengeschwindigkeit -----------------------------------------------------------------------------------------------------

wellen = TB.load("wellen")
st.subheader("🔬 Experiment 7: Wie schnell läuft die Stau-Welle zurück?")
st.caption("Eingefroren: je ein Lauf, 7200 s, letzte 1800 s aufgezeichnet (alle 0,5 s). **A** Kreuzkorrelation der Geschwindigkeitsreihen benachbarter Fahrzeuge, **B** Front-Verfolgung, "
           "**C** Rankine-Hugoniot aus den gemessenen Zuständen (Stau = langsamste 20 %, Ausfluss = schnellste 20 % der Fahrzeuge je Momentaufnahme). Negativ: entgegen der Fahrtrichtung.")
st.plotly_chart(V.fig_waves(wellen["rows"], jam_branch_speed_kmh()), width="stretch", key="wave_chart")
wave_tab = []
for r in wellen["rows"]:
    wave_tab.append({"N": r["N"], "Lücke [m]": DE(r["gap"], 1), "A Kreuzkorrelation [km/h]": DE(r["A1_kmh"], 1), "B Front [km/h]": DE(r["B_kmh"], 1), "C Rankine-Hugoniot [km/h]": DE(r["C_kmh"], 1),
                     "v_min [m/s]": DE(r["v_min"], 2), "v_max [m/s]": DE(r["v_max"], 2)})
st.dataframe(wave_tab, hide_index=True, width="stretch")
kind, text = ev.verdict_wave_table(wellen["rows"], jam_branch_speed_kmh())
getattr(st, kind)(text)

st.markdown("---")

# --- Grenzen ---------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Hinweis |
|---|---|---|
| **Gleiche Fahrer, Parameter der Tabelle I** | Die Grenze wandert mit T, a, b (Seitenleiste) und mit verschiedenen Fahrern (Experiment 5); die Literatur nennt mehrere Parametersätze. | Die Parameter sind Annahmen, nicht kalibriert. |
| **Ring mit N Fahrzeugen** | Der Strang (N → ∞) ist strenger: zwischen den Grenzen von Ring und Strang urteilen beide verschieden (Preset „Ring stabil, Strang instabil“). Eine echte Straße ist kein Ring. | Offene Strecke, Zu- und Abfahrten: nicht gerechnet. |
| **Unendlich lange Zeit** | Die Grenze gilt für t → ∞; die Simulation zeigt sie nur bei gegebenem Horizont (Experiment 2). | Der Horizont gehört in jedes Urteil. |
| **Lineare Rechnung** | Der Eigenwert sagt nur den Beginn der Stau-Welle, nicht ihre Form oder Amplitude. | Die Wellen im Lauf sind nichtlinear. |
| **Zeitschritt 0,05 bis 0,1 s, ballistisches Update** | Die Rate nahe der Grenze hängt vom Zeitschritt ab (Experiment 2); das Original legt kein Verfahren fest. | Kein Zeitschritt über 0,1 s nahe der Grenze. |
| **Ein ACC-Gesetz** | Die Aussagen zu ACC gelten nur für dieses Gesetz, nur bei 30,8 und 40 m, mit K ACC-Fahrzeugen von 40. | Kein Satz über handelsübliche Systeme. |
| **Modellbefunde** | Alle Zahlen kommen aus dem Modell dieser Demo; Messdaten echter Straßen gibt es hier nicht. | Erfundene Daten, keine Beratung. |
    """
)

with st.expander("⚠️ Annahmen, Grenzen und bekannte Probleme"):
    st.markdown(
        f"""
**Annahmen.** IDM mit den Parametern der Tabelle I (Treiber, Hennecke, Helbing 2000, am Original zu prüfen); gleiche Fahrer außer in Experiment 5; Fahrzeuglänge 5 m; ballistisches Update; Anfangsstörung 0,2 m Positionsrauschen;
Geschwindigkeitsrauschen als Wiener-Rauschen auf der Geschwindigkeit (σ_a in m/s^1,5); ACC-Gesetz wie in Experiment 6 angegeben. Alle Daten sind erfunden.

**Grenzen.** Die Stringstabilitätsbedingung ist die Umformung der allgemeinen linearen Bedingung β² − γ² > 2α (arXiv 1911.11805, Gl. 7, dort mit a, b, c; Zusammenfassung und Teile gelesen) mit α = f_s, β = f_v + f_Δv und γ = −f_Δv: eine eigene Handrechnung,
keine Formel des IDM-Aufsatzes. Die Grenzwerte {DE(RING_CRIT, 2)} m und {DE(STRING_CRIT, 2)} m sind an keiner Quelle geprüft, nur gegen Eigenwerte und die volle Jacobi-Matrix. Das Original nennt für die Staufront etwa −15 km/h; unser Staudichte-Ast
ist {DE(jam_branch_speed_kmh(), 2)} km/h, die gemessenen Wellen auf dem kleinen Ring liegen anders (Experiment 7). Nagel-Schreckenberg und Regel 184 (Zellularautomaten) sind ein anderer Weg zum Stau und hier nicht gerechnet.

**Bekannte Probleme und Unsicherheiten.** Die Anteile „von 24 Läufen“ sind Anteile gepaarter Läufe eines Modells (Standardfehler √(p (1 − p)/24)), keine Wahrscheinlichkeiten einer echten Stau-Welle. Der Anteil nach 7200 s bei 40 m schwankte
zwischen Messreihen mit anderen Seeds sichtbar mehr, als der Standardfehler erwarten lässt: Zahlen nahe der Grenze nicht als Punktwerte lesen. Die Oberfläche ist nur mit dem Testwerkzeug von Streamlit geprüft, nicht mit Mausklicks im Browser.
        """
    )

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/stau-aus-dem-nichts-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind die Parameter des IDM, die Zahl $N$ der Fahrzeuge und die mittlere Nettolücke $s$. Gesucht ist die Wachstumsrate der kleinsten Störung am Gleichgewicht und ob eine Stau-Welle entsteht.

| Symbol | Bedeutung |
|---|---|
| $s$, $v$, $\Delta v$ | Nettolücke, eigene Geschwindigkeit, Annäherungsgeschwindigkeit $v - v_{\text{vor}}$ |
| $s^*$ | gewünschte Lücke des IDM (in der Demo nach unten durch $s_0$ begrenzt) |
| $v_0$, $T$, $s_0$, $a$, $b$, $\delta$ | Wunschgeschwindigkeit, Zeitlücke, Mindestlücke, Beschleunigung, Wunschverzögerung, Exponent (4) |
| $f_s$, $f_v$, $f_{\Delta v}$ | Ableitungen der Beschleunigung nach $s$, $v$, $\Delta v$ am Gleichgewicht |
| $N$, $m$ | Zahl der Fahrzeuge, Wellenzahl der Ringmode ($m = 1, \dots, \lfloor N/2 \rfloor$) |
| $z$ | Phasenfaktor der Ringmode, $z = e^{-2\pi i m/N}$ |
| $\hat\sigma$, $\hat w$ | Störung von Lücke und Geschwindigkeit in der Ringmode (nicht die Rauschstärke $\sigma_a$) |
| $G(i\omega)$, $\omega$ | Frequenzgang der Fahrzeugkette (Übertragungsfunktion) und Kreisfrequenz |
| $k_s$, $k_v$, $h$ | Regelparameter des ACC-Gesetzes (Lücke, Relativgeschwindigkeit) und Reglersteigung |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/stau-aus-dem-nichts-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        "**Modell.** Jedes Fahrzeug folgt dem nächsten (Fahrzeug $i$ dem Fahrzeug $i+1$, zyklisch):"
    )
    st.latex(r"\dot v_i = a\left[1 - \left(\frac{v_i}{v_0}\right)^{\delta} - \left(\frac{s^*(v_i, \Delta v_i)}{s_i}\right)^{2}\right], \qquad s^*(v, \Delta v) = s_0 + vT + \frac{v\,\Delta v}{2\sqrt{ab}}")
    st.markdown("Die gewünschte Lücke $s^*$ (kein Parameter, sie hängt von $v$ und $\\Delta v$ ab) wird in der Demo nach unten durch $s_0$ begrenzt: gerechnet wird mit $\\max(s^*, s_0)$, die Formel zeigt das Maximum nicht. **Gleichgewicht** (alle gleich schnell, gleiche Lücke $s$):")
    st.latex(r"\frac{s_0 + vT}{s} = \sqrt{1 - \left(\frac{v}{v_0}\right)^{\delta}}")
    st.markdown("**Linearisierung.** Mit den Ableitungen am Gleichgewicht und der Störung $(\\hat\\sigma, \\hat w)$ von Lücke und Geschwindigkeit in der Ringmode (nicht die Rauschstärke $\\sigma_a$) gilt für die Ringmode $m$ mit $z = e^{-2\\pi i m/N}$:")
    st.latex(r"\frac{d}{dt}\begin{pmatrix}\hat\sigma\\ \hat w\end{pmatrix} = \begin{pmatrix} 0 & z - 1\\ f_s & f_v + f_{\Delta v} - f_{\Delta v} z \end{pmatrix}\begin{pmatrix}\hat\sigma\\ \hat w\end{pmatrix}")
    st.markdown("Der größte Realteil der Eigenwerte über $m = 1, \\dots, \\lfloor N/2 \\rfloor$ ist die **Wachstumsrate** des Rings; die kritische Lücke ist der Wert, bei dem sie null wird (Bisektion). **Strang** ($N \\to \\infty$):")
    st.latex(r"|G(i\omega)| = \left|\frac{f_s - f_{\Delta v}\, i\omega}{f_s - \omega^2 - (f_v + f_{\Delta v})\, i\omega}\right| \le 1 \ \ \forall \omega \iff \tfrac{1}{2} f_v^2 + f_v f_{\Delta v} - f_s \ge 0")
    st.markdown(
        "Die rechte Seite ist die Umformung der allgemeinen linearen Stringstabilitätsbedingung $\\beta^2 - \\gamma^2 > 2\\alpha$ (arXiv 1911.11805, Gl. 7, dort mit $a$, $b$, $c$; hier umbenannt, weil $a$ und $b$ im IDM andere Parameter sind) mit $\\alpha = f_s$, $\\beta = f_v + f_{\\Delta v}$ und $\\gamma = -f_{\\Delta v}$; eigene Herleitung, nicht aus dem IDM-Aufsatz. "
        "**Staudichte-Ast:** nahe $v = 0$ gilt $dQ/d\\rho = -(l + s_0)/T$ (hier $-15{,}75$ km/h)."
    )
    st.markdown("**ACC (Experiment 6).** Das Gesetz oben; Kleinsignalrand ohne Verzug mit $f_s = k_s$, $f_v = -k_s h$, $f_{\\Delta v} = -k_v$:")
    st.latex(r"\tfrac{1}{2} k_s h^2 + k_v h - 1 \ge 0 \iff h \ge h_{\min} = \frac{\sqrt{k_v^2 + 2 k_s} - k_v}{k_s}")
    st.markdown(
        "**Gemischtes Gleichgewicht** mit $K$ ACC-Fahrzeugen: $(N - K)\\, s_{\\text{IDM}}(v) + K\\,(s_{0a} + h v) = N \\bar s$ mit mittlerer Lücke $\\bar s$. "
        "**Literatur (Zusammenfassungen und Teile gelesen, vor Veröffentlichung am Original zu prüfen):** Treiber, Hennecke, Helbing (2000), *Congested traffic states in empirical observations and microscopic simulations*, Phys. Rev. E 62, 1805 (arXiv cond-mat/0002177); "
        "arXiv 1911.11805, *Robustness analysis of car-following models for full speed range ACC systems*; Gunter u. a. (2019), arXiv 1905.02108; Stern u. a. (2018), arXiv 1705.01693."
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
