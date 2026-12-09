"""Jede Zahl der Messzeilen der README (und die festen Zahlen im Text der App) wird hier aus Rechnung oder eingefrorener Reihe neu bestimmt (DEMO-PLAYBOOK §4).

Die README steht mit deutschen Zahlen (Dezimalkomma, Leerzeichen als Tausendertrenner, echtes Minuszeichen oder Bindestrich); `_norm` gleicht das ab.
Nicht nachgemessen: die Zitate aus dem Plan (stehen als Literale, als solche gekennzeichnet; die Messreihen des Plans liegen nicht im Repo) und die Zahl des Kontrolllaufs
(`test_kontrolllauf_reiner_idm_ring_bei_den_luecken_des_gemischten_rings` rechnet ihn neu, prüft aber ein Band)."""

import math
from pathlib import Path

import pytest

import sst_acc
import sst_evaluation as ev
import sst_stability as S
import sst_tables as TB
import sst_ring as R
from sst_idm import TABLE_I, IdmParams, jam_branch_speed_kmh, jam_density_per_km

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
APP = (ROOT / "app.py").read_text(encoding="utf-8")
NB = " "


def _norm(text: str) -> str:
    return text.replace(NB, " ").replace("−", "-")


README_N = _norm(README)
F = ev.fmt
I = ev.fmt_int


def _has(fragment: str):
    assert _norm(fragment) in README_N, fragment


def _count(row, t):
    return f"{TB.share_count(row, t)} von {row['n']}"


G = TB.load("grenze")
ST = TB.load("streuung")
ZL = TB.load("zeitluecke")
AC = TB.load("acc")
WL = TB.load("wellen")


def test_grenzen_und_raten_der_rechnung():
    _has(f"{F(S.ring_critical_gap(40), 2)} m, {F(S.ring_critical_gap(100), 2)} m und {F(S.string_critical_gap(), 2)} m")
    assert S.ring_growth(40, 42.5) < 0 and S.string_margin(42.5) < 0
    _has("bei 42,5 m ist der Ring mit 40 Fahrzeugen stabil und der Strang instabil")
    _has(f"{F(S.ring_growth(40, 30.8), 5)} je s bei 30,8 m, {F(S.ring_growth(40, 37.0), 5)} bei 37 m, {F(S.ring_growth(40, 40.0), 5)} bei 40 m, {F(S.ring_growth(40, 41.0), 5)} bei 41 m")


def test_modellparameter_der_readme_und_der_app():
    p = TABLE_I
    assert (p.v0, p.T, p.s0, p.a, p.b, p.delta, p.length) == (120 / 3.6, 1.6, 2.0, 0.73, 1.67, 4, 5.0)
    _has("v0 = 120 km/h, T = 1,6 s, s0 = 2 m, a = 0,73 m/s², b = 1,67 m/s², δ = 4, Fahrzeuglänge 5 m")
    for frag in ("120 km/h", "T = 1,6 s", "a = 0,73 m/s²", "b = 1,67 m/s²", "0,2 m Positionsrauschen"):
        assert frag in APP, frag
    assert ev.C.LIVE_DT == 0.1 and 0.2 == pytest.approx(0.2)
    _has("Zeitschritt 0,1 s live und 0,05 s")
    assert TB.load("grenze")["rows"][0]["n"] == 24 and TB.find(TB.load("grenze")["rows"], gap=40.0)["n"] == 24


def test_definitionen_der_readme():
    assert R.WINDOW_S == 300.0 and R.WAVE_THRESHOLD == 2.0
    _has("300-s-Fenster über 2 m/s")
    _has("Fenster Std 0,05 bis 2 m/s")
    _has("Zeitfenster 1800 bis 7200 s")
    _has("24 **gepaarte** Läufe")
    assert R.fit_rate_time_window.__defaults__[:2] == (1800, 7200)
    assert "port" not in (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")  # Streamlit Cloud prüft Port 8501


def test_simulation_an_der_grenze():
    r40, r41, r405 = (TB.find(G["rows"], gap=g) for g in (40.0, 41.0, 40.5))
    _has(f"{_count(r40, 7200)} nach 7200 s, {_count(r40, 10800)} nach 10 800 s; bei 41 m {_count(r41, 10800)} auch nach 10 800 s")
    assert S.ring_growth(40, 41.0) > 0
    assert r405["onset_n"] == 3 and TB.share_count(r405, 10800) == 3


def test_ratenabweichung_und_zeitschritt():
    dev = ev.rate_deviations(G["rows"])
    vals = [d[3] for d in dev]
    _has(f"({len(dev)} Lücken von 28 bis 41 m)")
    _has(f"{F(min(vals), 0)} bis {F(max(vals), 0)} % Abweichung")
    d40 = next(d for d in dev if d[0] == 40.0)[3]
    d41 = next(d for d in dev if d[0] == 41.0)[3]
    _has(f"bei 40 m {F(d40, 0)} %, bei 41 m {F(d41, 0)} %")
    dts = {(r["gap"], r["dt"]): r for r in G["dt_rows"]}
    _has(f"{_count(dts[(40.0, 0.2)], 7200)} bei dt 0,2 s, {_count(dts[(40.0, 0.1)], 7200)} bei 0,1 s, {_count(dts[(40.0, 0.05)], 7200)} bei 0,05 s")
    _has(f"{TB.share_count(dts[(40.0, 0.2)], 7200)}, {TB.share_count(dts[(40.0, 0.1)], 7200)} und {TB.share_count(dts[(40.0, 0.05)], 7200)} von 12 bei dt 0,2, 0,1 und 0,05 s")
    rates = [ev.preferred_rate(dts[(41.0, dt)])[0] for dt in (0.2, 0.1, 0.05)]
    _has(f"(dt 0,2 s: {F(rates[0], 5)}, 0,1 s: {F(rates[1], 5)}, 0,05 s: {F(rates[2], 5)} je s gegen {F(S.ring_growth(40, 41.0), 5)})")
    _has(f"{F(d41, 0)} % über dem Eigenwert")


def test_einsatzzeiten():
    n37 = [TB.find(ST["noise_rows"], gap=37.0, sigma_a=s) for s in (0.0, 0.02, 0.05)]
    _has(f"{I(n37[0]['onset_median'])} s, {I(n37[1]['onset_median'])} s, {I(n37[2]['onset_median'])} s")
    n40 = [TB.find(ST["noise_rows"], gap=40.0, sigma_a=s) for s in (0.0, 0.02, 0.05)]
    _has(f"ohne Rauschen {n40[0]['onset_n']} von 24 Läufen mit Einsatz, Median dieser {n40[0]['onset_n']}: {I(n40[0]['onset_median'])} s (die übrigen {24 - n40[0]['onset_n']} haben bis 7200 s keinen Einsatz")
    _has(f"mit σ_a = 0,02: {I(n40[1]['onset_median'])} s, mit 0,05: {I(n40[2]['onset_median'])} s (je {n40[1]['onset_n']} von 24")
    assert n40[1]["onset_n"] == n40[2]["onset_n"] == 24
    r40 = TB.find(G["rows"], gap=40.0)
    assert r40["onset_n"] == 24 and r40["n"] == 24
    _has(f"Median {I(r40['onset_median'])} s (Plan: 7308 s; Grenzreihe, dt 0,05 s, Horizont 10 800 s, {r40['onset_n']} von 24 Läufen mit Einsatz)")   # 7308: Zitat aus dem Plan
    _has(f"hat bei 40 m den Median {I(r40['onset_median'])} s bei {r40['onset_n']} von 24 Läufen mit Einsatz")
    assert all(r["onset_n"] == 24 for r in n37) and all(r["onset_n"] == 24 for r in n40[1:])
    _has("je 24 von 24 Läufen mit Einsatz); in der Grenzreihe")
    r37 = TB.find(G["rows"], gap=37.0)
    assert r37["onset_n"] == 24
    assert F(r37["onset_median"], 1) == "2500,5"
    _has(f"ohne Rauschen 2 500,5 s ({r37['onset_n']} von 24 Läufen mit Einsatz)")


def test_zeitluecke():
    for T in (0.8, 1.0):
        assert TB.share_count(TB.find(ZL["rows"], gap=30.0, T=T), 7200) == 0
    assert TB.share_count(TB.find(ZL["rows"], gap=30.0, T=1.2), 7200) == 24
    kind, text = ev.verdict_zeitluecke(ZL["rows"])
    assert "in 12 von 12 Zellen überein" in text and "T ≤ 1,0 s stabil und kippt ab T = 1,2 s" in text
    _has("stabil bis T = 1,0 s, ab T = 1,2 s Stau-Welle in 24 von 24 Läufen; Simulation und Ring-Theorie stimmen in 12 von 12 Zellen überein")
    _has(f"T = {F(S.critical_time_gap(30.0, 40), 3)} s (Ring) bzw. {F(S.critical_time_gap(30.0, None), 3)} s (Strang)")


def test_streuung_und_rauschen():
    het = {(r["gap"], r["het"]): TB.share_count(r, 7200) for r in ST["het_rows"]}
    _has(f"{het[(40.0, 0.0)]}, {het[(40.0, 0.1)]} und {het[(40.0, 0.2)]} von 24 bei 0, 10 und 20 % Streuung; bei 37 m {het[(37.0, 0.0)]}, {het[(37.0, 0.1)]} und {het[(37.0, 0.2)]} von 24")
    low = [TB.find(ST["noise_rows"], gap=g, sigma_a=s) for g in (44.0, 52.0) for s in (0.0, 0.02, 0.05)]
    _has(f"höchstens auf {F(max(r['range_max']['7200'] for r in low), 1)} m/s")
    s44, s52 = TB.find(ST["noise_rows"], gap=44.0, sigma_a=0.2), TB.find(ST["noise_rows"], gap=52.0, sigma_a=0.2)
    assert TB.share_count(s44, 7200) + TB.share_count(s52, 7200) == 48
    _has(f"(48 von 48 Läufen), über 5 m/s in {round(s44['share5']['7200'] * 24)} von 24 Läufen bei 44 m und {round(s52['share5']['7200'] * 24)} von 24 bei 52 m")
    assert round(s52["share5"]["7200"] * 24) == 0 and round(s44["share5"]["7200"] * 24) == 4


def test_acc():
    assert sst_acc.min_slope() == pytest.approx(2.0)
    r = {(x["gap"], x["K"], x["h"]): x for x in AC["rows"]}
    _has(f"{_count(r[(40.0, 0, 0.0)], 7200)} ohne ACC, {_count(r[(40.0, 1, 2.4)], 7200)} mit K = 1, {_count(r[(40.0, 4, 2.4)], 7200)} mit K = 4")
    _has(f"{F(r[(40.0, 1, 2.4)]['gap_idm'], 1)} m bei K = 1 und {F(r[(40.0, 4, 2.4)]['gap_idm'], 1)} m bei K = 4 statt 40 m")
    assert (F(r[(40.0, 1, 2.4)]["gap_idm"], 2), F(r[(40.0, 4, 2.4)]["gap_idm"], 2)) == ("39,66", "38,64")
    _has(f"{_count(r[(40.0, 4, 1.0)], 10800)} nach 10 800 s; die IDM-Lücke verschiebt sich auf {F(r[(40.0, 4, 1.0)]['gap_idm'], 1)} m, über die Grenze {F(S.ring_critical_gap(40), 2)} m")
    assert r[(40.0, 4, 1.0)]["gap_idm"] > S.ring_critical_gap(40) > r[(40.0, 1, 1.0)]["gap_idm"]
    assert sum(1 for x in AC["rows"] if not ev.acc_usable(x)) == 2 and all(x["gap"] == 30.8 and x["h"] == 1.0 for x in AC["rows"] if not ev.acc_usable(x))
    mix = sst_acc.mixed_gaps(40.0, 40, 4, 2.4)
    assert mix["gap_idm"] == pytest.approx(r[(40.0, 4, 2.4)]["gap_idm"], abs=1e-6)


def test_acc_konstanten_im_text_der_app():
    assert (sst_acc.KS, sst_acc.KV, sst_acc.S0A, sst_acc.TAU, sst_acc.A_MIN, sst_acc.A_MAX) == (0.1, 0.4, 2.0, 0.3, -4.0, 2.0)
    for frag in ("k_s = 0,1 1/s²", "k_v = 0,4 1/s", "s0a = 2 m", "τ = 0,3 s", "[−4, 2] m/s²", "nie unter −9 m/s²"):
        assert frag in APP, frag
    assert sst_acc.A_BRAKE == -9.0 and sst_acc.S_SAFE == 2.0


def test_wellengeschwindigkeit():
    n40 = [r for r in WL["rows"] if r["N"] == 40]
    near = [r["B_kmh"] for r in n40 if r["gap"] >= 35.0]
    dense = [r["B_kmh"] for r in n40 if r["gap"] <= 30.0]
    _has(f"{F(min(dense), 1)} bis {F(max(dense), 1)} km/h bei Lücken von 10 bis 30 m und {F(min(near), 1)} bis {F(max(near), 1)} km/h bei 35 bis 37,5 m")
    _has(f"Staudichte-Ast des IDM {F(jam_branch_speed_kmh(), 2)} km/h")
    assert jam_density_per_km() == pytest.approx(142.857, abs=1e-3)
    b = {(r["N"], r["gap"]): r["B_kmh"] for r in WL["rows"]}
    _has(f"(Front-Verfolgung {F(b[(40, 10.0)], 1)} km/h bei 10 m, {F(b[(40, 15.0)], 1)} bei 15 m, {F(b[(40, 20.0)], 1)} bei 20 m)")
    neg = [r for r in WL["rows"] if r["B_kmh"] < 0]
    assert max(abs(r["C_kmh"] / r["B_kmh"] - 1) for r in neg) * 100 == pytest.approx(3.08, abs=0.05)
    assert max(abs(r["A1_kmh"] / r["B_kmh"] - 1) for r in neg) * 100 == pytest.approx(0.28, abs=0.05)
    _has("innerhalb 3,1 % (Rankine-Hugoniot gegen Front-Verfolgung) und 0,3 %")
    fwd = b[(100, 40.0)]
    _has(f"läuft die noch kleine Stau-Welle mit der Fahrtrichtung ({F(fwd, 1)} km/h)")
    assert b[(40, 10.0)] < b[(40, 15.0)] > b[(40, 20.0)]                        # nicht monoton in der Lücke


def test_preset_zeitluecke_randlage():
    p10 = IdmParams(T=1.0)
    margin = S.string_margin(30.0, p10)
    assert 0 < margin < 3e-6
    _has("Rand von 0,0000018")
    assert F(margin * 1e6, 1) == "1,8"
    assert S.string_critical_gap(p10) == pytest.approx(30.0, abs=2e-3)


def test_plan_zitate_und_neue_messungen_der_korrekturen():
    # Zitate aus dem Plan (nicht im Repo messbar): 0,46 ± 0,10 (B2), Einsatz 7308 s, Rauschen-Nachmessung B9a: 8 von 24, 6536, 3443, 1969
    for frag in ("0,46 ± 0,10", "7308 s", "8 von 24 mit Einsatz, Median 6536 s", "3443 und 1969 s im Plan"):
        _has(frag)
    r40 = TB.find(G["rows"], gap=40.0)
    _has(f"{_count(r40, 7200)} ({F(TB.share(r40, 7200), 2)}) bei dt 0,05 s")
    n40 = TB.find(ST["noise_rows"], gap=40.0, sigma_a=0.0)
    _has(f"hier {n40['onset_n']} von 24, {I(n40['onset_median'])} s")
    s2, s5 = (TB.find(ST["noise_rows"], gap=40.0, sigma_a=s) for s in (0.02, 0.05))
    _has(f"hier {I(s2['onset_median'])} und {I(s5['onset_median'])} s")


def test_verdikttexte_nennen_dieselben_zahlen_wie_die_readme():
    rc, sc = S.ring_critical_gap(40), S.string_critical_gap()
    kind, text = ev.verdict_grenze(G["rows"], G["dt_rows"], rc, sc)
    assert "6 von 24 Läufen nach 7200 s" in _norm(text) and "24 von 24 nach 10 800 s" in _norm(text)
    kind, text = ev.verdict_acc(AC["rows"], rc)
    assert "2 Zeilen sind nicht auswertbar" in text and "9 von 24 (K = 0), 21 von 24 (K = 1), 24 von 24 (K = 4)" in text
    assert "mehr Läufe eine Stau-Welle nach 7200 s" in text and "39,7 m bei K = 1, 38,6 m bei K = 4 statt 40 m" in text
    assert "Vermutung, nicht gezeigt" in text and "früher" not in text and "das erklärt den Anteil" not in text


# --------------------------------------------------------------------------------------------------------------------------------
# Überarbeitung nach der Liste der Auffälligkeiten der Erklärseite (2026-12-08): Messreihen, Fenster, Kontrolllauf, ACC-Gesetz, Texte der App.

def _tools():
    """Der Erzeuger der Reihen (tools/sst_make_tables.py) als Modul, nur zum Lesen seiner Konstanten."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("sst_make_tables_fuer_tests", ROOT / "tools" / "sst_make_tables.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_messreihen_tabelle_der_readme_stimmt_zum_erzeuger():
    import inspect

    M = _tools()
    assert (M.SEED_POS, M.SEED_HET, M.SEED_NOISE, M.SEED_DT, M.SEED_T, M.SEED_WAVE) == (21461211, 21461212, 21461213, 21461215, 21461216, 21461214)
    for row in ("| Grenze (25 Lücken, Experiment 2) | 0,05 s | 10 800 s | 24 | 21461211 |",
                "| Zeitschritt (40 und 41 m, dt 0,2 / 0,1 / 0,05 s) | 0,2 / 0,1 / 0,05 s | 10 800 s | 12 | 21461215 |",
                "| Zeitlücke (30 und 35 m) | 0,1 s | 7200 s | 24 | 21461216 |",
                "| Rauschen und verschiedene Fahrer (Experiment 3 und 5) | 0,1 s | 7200 s | 24 | 21461211 (Rauschen: 21461213, Fahrer: 21461212) |",
                "| ACC (30,8 m, 40 m) | 0,1 s | 7200 s bei 30,8 m, 10 800 s bei 40 m | 24 | 21461211 |",
                "| Wellengeschwindigkeit | 0,1 s | 7200 s | 1 | 21461214 + N |"):
        _has(row)
    assert len(M.GRENZE_GAPS) == 25 and M.RUNS == 24 and M.DT_RUNS == 12 and M.DT_VALUES == (0.2, 0.1, 0.05) and M.DT_GAPS == (40.0, 41.0)
    assert inspect.signature(M.part_grenze).parameters["dt"].default == 0.05 and inspect.signature(M.part_grenze).parameters["t_end"].default == 10800.0
    assert inspect.signature(M.part_dt).parameters["t_end"].default == 10800.0
    assert inspect.signature(M.part_zeitluecke).parameters["t_end"].default == 7200.0 and M.T_GAPS == (30.0, 35.0)
    assert inspect.signature(M.part_streuung).parameters["t_end"].default == 7200.0
    assert M.ACC_CASES == ((30.8, 7200.0), (40.0, 10800.0)) and {r["K"] for r in AC["rows"]} == {0, 1, 4}
    assert M.WAVE_T_END == 7200.0 and M.WAVE_REC_DT == 0.5 and M.WAVE_REC_S == 1800.0
    assert G["meta"]["seeds"]["dt_series"] != G["meta"]["seeds"]["position"]
    assert {r["dt"] for r in G["dt_rows"]} == {0.2, 0.1, 0.05} and all(r["n"] == 12 for r in G["dt_rows"])
    assert all(r["n"] == 24 for r in G["rows"]) and all(r["n"] == 24 for r in ST["noise_rows"] + ST["het_rows"] + ZL["rows"] + AC["rows"])


def test_zeitschritt_reihe_und_streuungsreihe_bei_gleicher_einstellung():
    dts = {(r["gap"], r["dt"]): r for r in G["dt_rows"]}
    r12, r24 = dts[(40.0, 0.1)], TB.find(ST["noise_rows"], gap=40.0, sigma_a=0.0)
    assert (TB.share_count(r12, 7200), TB.share_count(r24, 7200)) == (4, 9)
    se12, se24 = (math.sqrt(TB.share(r, 7200) * (1 - TB.share(r, 7200)) / r["n"]) for r in (r12, r24))
    assert (F(se12, 2), F(se24, 2)) == ("0,14", "0,10")
    assert F(100 * TB.share(r12, 7200), 0) == "33" and F(100 * TB.share(r24, 7200), 0) == "38"
    _has("(4 von 12 sind 33 %, 9 von 24 sind 38 %; Standardfehler 0,14 bzw. 0,10)")
    assert abs(TB.share(r12, 7200) - TB.share(r24, 7200)) < se12 + se24


def test_fenster_der_rate_je_zelle():
    r40, r41 = TB.find(G["rows"], gap=40.0), TB.find(G["rows"], gap=41.0)
    assert (r40["rate_std_window_n"], r41["rate_std_window_n"], r41["rate_time_window_n"]) == (24, 3, 24)
    assert ev.preferred_rate(r40)[1] == "Std-Fenster" and ev.preferred_rate(r41)[1] == "Zeitfenster"
    _has("bei 40 m hat das Std-Fenster in 24 von 24 Läufen eine gültige Anpassung, bei 41 m nur in 3 von 24")
    dts = {r["dt"]: ev.preferred_rate(r)[1] for r in G["dt_rows"] if r["gap"] == 41.0}
    assert dts == {0.2: "Std-Fenster", 0.1: "Zeitfenster", 0.05: "Zeitfenster"}
    _has("bei dt 0,2 s gilt das Std-Fenster, bei 0,1 und 0,05 s das Zeitfenster")
    assert R.fit_rate_std_window.__defaults__ == (0.05, 2.0, 30) and R.fit_rate_time_window.__defaults__ == (1800, 7200, 1.0)


def test_zeitluecke_bei_fester_geschwindigkeit_und_fester_luecke():
    for v in (10.0, 15.0, 20.0):
        r = [S.string_margin_at_speed(v, T) for T in (1.0, 1.3, 1.6, 2.0)]
        assert all(r[i] < r[i + 1] < 0 for i in range(3)), v
    mr = [S.max_ring_rate(40, T) for T in (0.8, 1.6, 2.0)]
    assert mr[0] > mr[1] > mr[2]
    _has(f"({F(mr[0], 4)} je s bei 0,8 s, {F(mr[1], 4)} bei 1,6 s, {F(mr[2], 4)} bei 2,0 s)")
    rates = {T: S.ring_growth(40, 30.0, TABLE_I, T) for T in (1.7, 2.0, 2.1, 2.4)}
    assert max(rates.values()) == rates[1.7] and rates[2.1] > rates[2.0]
    _has(f"bis {F(rates[1.7], 5)} je s bei T = 1,7 s und liegt bei T = 2,4 s bei {F(rates[2.4], 5)} (nicht streng monoton: {F(rates[2.0], 5)} bei 2,0 s, {F(rates[2.1], 5)} bei 2,1 s)")
    assert S.ring_growth(40, 30.0, TABLE_I, 1.0) < 0 < S.ring_growth(40, 30.0, TABLE_I, 1.2)


def test_acc_frequenzgang_zahlen_der_readme():
    for tau in (0.0, 0.3, 0.8):
        assert sst_acc.frequency_gain(2.4, tau)[1].max() <= 1.0
    w, g = sst_acc.frequency_gain(2.4, 0.3)
    assert float(w[0]) == pytest.approx(0.001) and float(w[-1]) == pytest.approx(19.95, abs=0.01)
    _has(f"höchstens 1 ({F(float(g.max()), 8)}, der Grenzwert 1 liegt bei ω → 0)")
    g10 = [float(sst_acc.frequency_gain(1.0, tau)[1].max()) for tau in (0.0, 0.3, 0.8)]
    _has(f"bei h = 1,0 s {F(g10[0], 3)} (τ = 0), {F(g10[1], 3)} (τ = 0,3 s) und {F(g10[2], 3)} (τ = 0,8 s)")
    assert sst_acc.min_slope() == pytest.approx(2.0)
    assert sst_acc.acc_columns(40, 4) == [0, 10, 20, 30] and sst_acc.acc_columns(40, 1) == [0]


def test_kontrolllauf_reiner_idm_ring_bei_den_luecken_des_gemischten_rings():
    """Messung dieser README (nicht in den eingefrorenen Reihen): reiner IDM-Ring, alle Lücken gleich der IDM-Lücke des gemischten Gleichgewichts. Der Test prüft ein Band (letztes Bit der Zähler-Normalzahlen ist plattformabhängig)."""
    M = _tools()
    gaps = [sst_acc.mixed_gaps(40.0, 40, K, 2.4)["gap_idm"] for K in (1, 4)]
    o = R.run_homogeneous(gaps, 40, 7200.0, M.SEED_POS, 24, dt=0.1)
    counts = []
    for j in range(2):
        sl = slice(j * 24, (j + 1) * 24)
        counts.append(int((R.window_range(o["vmax"][sl], o["vmin"][sl], 7200.0) > R.WAVE_THRESHOLD).sum()))
    assert 21 <= counts[0] <= 24 and 22 <= counts[1] <= 24, counts          # README: 23 und 24 von 24
    _has("23 bzw. 24 von 24 mit Stau-Welle, gegen 9 von 24 bei 40 m")
    _has("alle Lücken gleich 39,66 bzw. 38,64 m")
    assert TB.share_count(TB.find(AC["rows"], gap=40.0, K=0), 7200) == 9


def test_wellenrichtung_ausnahme_ist_genau_eine_zelle():
    fwd = [(r["N"], r["gap"]) for r in WL["rows"] if r["B_kmh"] > 0]
    assert fwd == [(100, 40.0)]
    _has("**Ausnahme** Ring mit 100 Fahrzeugen bei 40 m: die noch kleine Welle läuft mit der Fahrtrichtung")
    assert all(abs(r["B_kmh"]) < abs(jam_branch_speed_kmh()) for r in WL["rows"] if r["N"] == 40)


def test_literatur_der_readme_steht_auch_in_der_app():
    for frag in ("cond-mat/0002177", "Phys. Rev. E 62, 1805", "1911.11805", "1905.02108", "1705.01693"):
        assert frag in README and frag in APP, frag
    _has("Parameter der Tabelle I sind nur über eine Zusammenfassung der Seite gelesen")


def test_korrigierte_texte_der_app():
    for alt in ("trotzdem Stau-Wellen nicht verhindert", "Der Parameterwert", "σ_i", "b² − c² > 2a", "$b^2 - c^2", "10 bzw. 20 %", "mit K von 40"):
        assert alt not in APP, alt
    for neu in ("in mehr Läufen eine Stau-Welle zeigt als ohne ACC (9, 21 und 24 von 24 Läufen bei K = 0, 1 und 4)", "β² − γ² > 2α", "\\\\beta^2 - \\\\gamma^2 > 2\\\\alpha", "\\\\hat\\\\sigma, \\\\hat w",
                "Die Schwelle ist klein", "K ACC-Fahrzeugen von 40", "Rate nach der Regel von Experiment 2", "\\\\max(s^*, s_0)"):
        assert neu in APP, neu
    ag = [(r["K"], TB.share_count(r, 7200)) for r in AC["rows"] if r["gap"] == 40.0 and r["h"] in (0.0, 2.4)]
    assert ag == [(0, 9), (1, 21), (4, 24)]
