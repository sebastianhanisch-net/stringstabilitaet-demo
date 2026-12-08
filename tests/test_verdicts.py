"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Schwelle und jede Zahl im Text steht hier.

Ein Verdikt ist eine reine Funktion (Art, Text); die Analysen unten sind von Hand gebaut, nicht gerechnet."""

import math

import numpy as np
import pytest

NB = " "          # fmt_int trennt Tausender mit einem schmalen geschützten Leerzeichen

import sst_evaluation as ev


def _analysis(rate, onset=float("nan"), end_range=0.0, margin=-0.0099, gap=30.8, N=40, measured=float("nan"), waves=None, horizon=3600, seed=4201):
    s = ev.Settings(gap, N, 1.6, 0.73, 1.67, horizon, seed)
    return ev.Analysis(settings=s, v_eq=17.29, flow=1700.0, density=25.0, ring_rate=rate, ring_mode=1, ring_crit=41.45, string_crit=43.98, string_margin=margin,
                       sim={}, onset=onset, end_range=end_range, measured_rate=measured, waves=waves)


def test_instabil_mit_einsatz_nennt_rate_zeiten_und_seed():
    kind, text = ev.verdict_ring(_analysis(0.00572, onset=970.0, end_range=22.9, measured=0.0058))
    assert kind == "warning"
    assert "Ring N = 40, Nettolücke 30,8 m: Stau-Welle ohne Engpass" in text
    assert "+0,00572 je s" in text and "Verdopplung nach 121 s" in text and "Faktor 10 nach 403 s" in text   # ln 2/0,00572 = 121,2; ln 10/0,00572 = 402,6
    assert "ab 970 s" in text and "Spanne der Geschwindigkeiten am Ende 22,9 m/s" in text and "Zufalls-Seed 4201" in text
    assert "Gemessene Rate im Fenster Std 0,05 bis 2 m/s: 0,00580 je s" in text
    assert "stringinstabil" in text and "Grenze 43,98 m" in text


def test_instabil_ohne_einsatz_ist_info_und_nennt_den_horizont():
    kind, text = ev.verdict_ring(_analysis(0.00076, end_range=0.05, gap=40.0, margin=-0.0025))
    assert kind == "info"
    assert "Nach 3" + NB + "600 s ist in diesem Lauf noch keine Stau-Welle zu sehen" in text and "Spanne 0,05 m/s" in text and "für unendlich lange Zeit" in text


def test_stabil_klingt_ab_und_strang_kann_stabil_sein():
    kind, text = ev.verdict_ring(_analysis(-0.00125, end_range=0.0, margin=0.0003, gap=44.0))
    assert kind == "success" and "Die Störung klingt ab" in text and "-0,00125 je s" in text and "keine Stau-Welle, Spanne am Ende 0,000 m/s" in text
    assert "bei 44,0 m stringstabil" in text


def test_stabil_aber_spanne_ueber_2_ist_eine_warnung():
    kind, text = ev.verdict_ring(_analysis(-0.001, end_range=3.0))
    assert kind == "warning" and "bei 3,00 m/s, die lineare Rechnung" in text
    assert ev.verdict_ring(_analysis(-0.001, end_range=2.0))[0] == "success"          # genau 2 m/s ist keine Stau-Welle (Schwelle ist >)


def test_rate_null_ist_nicht_instabil():
    assert ev.verdict_ring(_analysis(0.0))[0] == "success"
    assert ev.verdict_ring(_analysis(1e-12))[0] == "success"                              # Schwelle liegt bei 1e-12 (strikt größer)
    assert ev.verdict_ring(_analysis(2e-12))[0] == "info"


def test_wellengeschwindigkeit_ohne_welle_und_mit_welle():
    kind, text = ev.verdict_wave_speed(_analysis(0.001))
    assert kind == "info" and "nicht bestimmbar" in text
    waves = {"A1_kmh": -12.5, "B_kmh": -12.6, "C_kmh": -12.7}
    kind, text = ev.verdict_wave_speed(_analysis(0.005, waves=waves))
    assert "-12,5 km/h" in text and "-12,6 km/h" in text and "-12,7 km/h" in text and "-15,75 km/h" in text and "etwa −15 km/h" in text


def test_wellenrichtung_im_verdikt_folgt_dem_vorzeichen():
    back = {"A1_kmh": -12.5, "B_kmh": -12.6, "C_kmh": -12.7}
    fwd = {"A1_kmh": 15.0, "B_kmh": 16.1, "C_kmh": 15.8}
    _, text = ev.verdict_wave_speed(_analysis(0.005, waves=back))
    assert "läuft die Stau-Welle entgegen der Fahrtrichtung" in text and "mit der Fahrtrichtung" not in text
    _, text = ev.verdict_wave_speed(_analysis(0.005, waves=fwd))
    assert "läuft die Stau-Welle mit der Fahrtrichtung" in text and "16,1 km/h" in text and "entgegen der Fahrtrichtung" not in text.replace("Rückwärtsrichtung", "")


def test_verdikt_nennt_die_schwelle_als_klein():
    _, text = ev.verdict_ring(_analysis(0.00572, onset=970.0, end_range=22.9, measured=0.0058))
    assert "Die Schwelle von 2 m/s ist klein" in text and "verlangt keinen Stillstand" in text


def test_wachstumszeiten_von_hand():
    assert ev.growth_times(math.log(2.0)) == pytest.approx((1.0, math.log(10.0) / math.log(2.0)))
    assert all(math.isnan(x) for x in ev.growth_times(0.0)) and all(math.isnan(x) for x in ev.growth_times(-0.1))


def test_live_verdikt_zaehlt_ringe_und_nennt_quartile():
    onsets = np.array([100.0, 200.0, 300.0, 400.0] + [float("nan")] * 8)
    kind, text = ev.verdict_live_onset({"onsets": onsets}, 37.0, 0.02, 0.2, 3600)
    assert kind == "warning"
    assert "**4 von 12 Ringen**" in text and "37,0 m" in text and "σ_a = 0,02" in text and "3" + NB + "600 s" in text
    assert "Median 250 s (Quartile 175 bis 325 s" in text and "14 Prozentpunkte" in text        # √(0,25/12) = 0,144
    kind, text = ev.verdict_live_onset({"onsets": np.full(12, float("nan"))}, 40.0, 0.0, 0.2, 1800)
    assert kind == "info" and "0 von 12 Ringen" in text and "nicht, dass keine käme" in text


def test_live_lauf_ist_bei_gleicher_eingabe_gleich():
    a = ev.run_onset_batch(30.0, 0.0, 0.2, 1800, runs=3)
    b = ev.run_onset_batch(30.0, 0.0, 0.2, 1800, runs=3)
    assert np.array_equal(a["onsets"], b["onsets"], equal_nan=True) and not np.isnan(a["onsets"]).any()
    stable = ev.run_onset_batch(44.0, 0.0, 0.2, 1800, runs=3)
    assert np.isnan(stable["onsets"]).all() and stable["min_gap"] > 40.0


def test_fmt_und_fmt_int():
    assert ev.fmt(3.14159, 2) == "3,14" and ev.fmt(-0.5) == "-0,5"
    assert ev.fmt_int(10800) == "10" + NB + "800" and ev.fmt_int(7823.5) == "7" + NB + "824" and ev.fmt_int(999.4) == "999"
