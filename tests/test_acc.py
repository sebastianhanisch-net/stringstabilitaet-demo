"""ACC-Gesetz, gemischtes Gleichgewicht und Frequenzgang: Handbeispiele und zweite Wege."""

import math
from fractions import Fraction as F

import numpy as np
import pytest

import sst_acc as A
import sst_ring as R
import sst_stability as S
from sst_idm import TABLE_I, equilibrium_gap, equilibrium_speed


def test_kleinsignalrand_ks_01_kv_04_ist_bei_h_2_exakt_null():
    ks, kv = F(1, 10), F(2, 5)
    rand = lambda h: ks * h**2 / 2 + kv * h - 1
    assert rand(F(2)) == 0                                   # 0,2 + 0,8 − 1
    assert rand(F(12, 5)) == F(62, 250) and rand(F(1)) == F(-11, 20)
    assert A.min_slope() == pytest.approx(2.0, abs=1e-12)
    assert A.slope_margin(2.0) == pytest.approx(0.0, abs=1e-12)
    assert A.slope_margin(2.4) > 0 > A.slope_margin(1.0)


@pytest.mark.parametrize("tau", [0.0, 0.3, 0.8])
def test_frequenzgang_stabile_steigung_bleibt_unter_1_instabile_nicht(tau):
    assert A.frequency_gain(2.4, tau)[1].max() <= 1 + 1e-9
    assert A.frequency_gain(1.0, tau)[1].max() > 1.05


def test_frequenzgang_maximum_bei_h_1():
    assert A.frequency_gain(1.0, 0.0)[1].max() == pytest.approx(1.098, abs=2e-3)
    assert A.frequency_gain(1.0, 0.3)[1].max() == pytest.approx(1.123, abs=2e-3)


def test_frequenzgang_ohne_verzug_stimmt_mit_dem_rand_ueberein():
    # ohne Verzug: gleiche Formel wie der IDM-Frequenzgang mit f_s = k_s, f_v = −k_s h, f_Δv = −k_v
    w, g_acc = A.frequency_gain(1.7, 0.0)
    _, g_gen = S.frequency_gain(A.KS, -A.KS * 1.7, -A.KV, w)
    assert np.allclose(g_acc, g_gen, rtol=1e-12)


def test_befehl_von_hand():
    # s = 20, v = 10, v_vor = 11, h = 1,5: 0,1 (20 − 2 − 15) + 0,4 (11 − 10) = 0,3 + 0,4 = 0,7
    assert A.command(20.0, 10.0, 11.0, 1.5) == pytest.approx(0.7, abs=1e-12)


def test_begrenzung_und_notbremsschicht():
    cur = (np.array([20.0]), np.array([10.0]), np.array([11.0]))
    assert A.acceleration(cur, cur, 1.5)[0] == pytest.approx(0.7)                       # Entfernung wächst: kein Eingriff
    big = (np.array([100.0]), np.array([10.0]), np.array([30.0]))
    assert A.acceleration(big, big, 1.0)[0] == A.A_MAX                                  # Begrenzung auf +2 m/s²
    # Annäherung Δv = 6 m/s bei 10 m Lücke, h = 1: Befehl 0,1 (10 − 2 − 16) + 0,4 (10 − 16) = −0,8 − 2,4 = −3,2; Notbremsgrenze −36/(2 · 8) = −2,25: der Befehl ist stärker, er gilt
    close = (np.array([10.0]), np.array([16.0]), np.array([10.0]))
    assert A.command(10.0, 16.0, 10.0, 1.0) == pytest.approx(-3.2, abs=1e-12)
    assert A.acceleration(close, close, 1.0)[0] == pytest.approx(-3.2, abs=1e-12)


def test_notbremsschicht_deckelt_die_verzoegerte_eingabe():
    # verzögerte Eingaben sagen „frei“ (Lücke groß), die aktuellen „Annäherung bei kleiner Lücke“: die Schicht greift
    delayed = (np.array([60.0]), np.array([10.0]), np.array([10.0]))
    current = (np.array([6.0]), np.array([14.0]), np.array([4.0]))
    a = A.acceleration(delayed, current, 2.0)[0]
    assert a == pytest.approx(max(-(10.0**2) / (2 * (6.0 - 2.0)), A.A_BRAKE))          # −12,5 → auf −9 begrenzt
    assert a == A.A_BRAKE


def test_k_null_ist_das_idm_gleichgewicht():
    for gap in (30.8, 40.0):
        assert A.mixed_equilibrium_speed(gap, 40, 0, 2.4) == pytest.approx(float(equilibrium_speed(np.array([gap]))[0]), abs=1e-9)


def test_altes_gleichgewicht_und_zeitluecke_bei_30_8():
    v = float(equilibrium_speed(np.array([30.8]))[0])
    assert v == pytest.approx(17.29, abs=0.005) and 30.8 / v == pytest.approx(1.78, abs=0.005)       # Zeitlücke dort 1,78 s, nicht 2,4 s
    assert 30.8 - 2.4 * v == pytest.approx(-10.69, abs=0.02)        # Sollücke bei v = 0, wenn h wie „Zeitlücke“ gerechnet würde: −10,7 m


def test_gemischtes_gleichgewicht_bei_40_m_k4():
    ring = S.ring_critical_gap(40)
    a, b = A.mixed_gaps(40.0, 40, 4, 2.4), A.mixed_gaps(40.0, 40, 4, 1.0)
    assert a["v"] == pytest.approx(20.94, abs=0.02) and b["v"] == pytest.approx(22.16, abs=0.02)
    assert a["gap_idm"] < ring < b["gap_idm"]                       # 38,6 m unter, 41,8 m über der Ring-Grenze 41,45 m
    assert a["gap_idm"] == pytest.approx(38.6, abs=0.1) and b["gap_idm"] == pytest.approx(41.8, abs=0.1)
    # die Summe der Lücken ist die des Rings: (N − K) s_IDM + K (s0a + h v) = N · 40
    assert (36 * a["gap_idm"] + 4 * a["gap_acc"]) / 40 == pytest.approx(40.0, abs=1e-9)
    assert a["headway_acc"] == pytest.approx((2.0 + 2.4 * a["v"]) / a["v"])


def test_acc_plaetze_gleichmaessig():
    assert A.acc_columns(40, 4) == [0, 10, 20, 30] and A.acc_columns(40, 1) == [0] and A.acc_columns(40, 0) == []
    assert A.acc_columns(40, 3) == [0, 13, 27]


def _run(gap, K, h, t_end, rings=2):
    init_g, init_v, T, v0 = R.acc_start(gap, 40, K, h, rings)
    noise = R.initial_disturbance(4401, rings, 40)
    cfg = R.AccConfig(A.acc_columns(40, K), h) if K else None
    return R.simulate(init_g, init_v, T, v0, noise, t_end, 0.1, acc=cfg), init_g


def test_gemischter_ring_bleibt_im_gleichgewicht_ohne_stoerung():
    init_g, init_v, T, v0 = R.acc_start(40.0, 40, 4, 2.4, 1)
    o = R.simulate(init_g, init_v, T, v0, np.zeros((1, 40)), 300.0, 0.1, acc=R.AccConfig(A.acc_columns(40, 4), 2.4))
    assert o["spread"].max() < 1e-9                                  # das gemeinsame Gleichgewicht ist ein Fixpunkt (ACC-Lücke = s0a + h v*)


def test_gemischter_start_setzt_acc_und_idm_luecken_an_die_richtigen_plaetze():
    # Ein Schritt (dt = 0,1) eines Rings mit einem ACC-Fahrzeug, alle anderen im Gleichgewicht: das ACC-Fahrzeug in Spalte 0 bleibt wegen Gleichgewicht stehen
    init_g, init_v, T, v0 = R.acc_start(30.8, 40, 1, 2.4, 1)
    mixed = A.mixed_gaps(30.8, 40, 1, 2.4)
    assert abs(A.command(mixed["gap_acc"], mixed["v"], mixed["v"], 2.4)) < 1e-12
    assert init_g[0, 0] == pytest.approx(mixed["gap_acc"]) and init_g[0, 1] == pytest.approx(mixed["gap_idm"])


def test_k0_stimmt_mit_dem_reinen_idm_lauf_ueberein():
    o_acc, _ = _run(33.0, 0, 0.0, 400.0)
    init_g, init_v, T, v0 = R.homogeneous_start([33.0, 33.0], 40)
    o_idm = R.simulate(init_g, init_v, T, v0, R.initial_disturbance(4401, 2, 40), 400.0, 0.1)
    assert np.allclose(o_acc["spread"], o_idm["spread"], rtol=1e-6, atol=1e-6)   # zwei Bisektionen des Gleichgewichts: gleich bis auf Rundung


def test_acc_aendert_den_lauf_bei_mindestens_einer_instanz():
    # Zweig-Test: ein ACC-Fahrzeug verändert das Ergebnis (sonst liefe die Variante nie)
    a, _ = _run(30.8, 1, 2.4, 600.0, rings=1)
    b, _ = _run(30.8, 0, 0.0, 600.0, rings=1)
    assert not np.allclose(a["std"], b["std"])


def test_acc_gleichungen_summe_der_luecken_und_kein_auffahren():
    o, init_g = _run(40.0, 4, 2.4, 900.0)
    assert o["min_gap"].min() > 0
    assert np.allclose(o["L"], (init_g + TABLE_I.length).sum(axis=1))
    L = o["L"][:, None]
    gaps = np.mod(np.roll(o["x"], -1, axis=1) - o["x"], L) - TABLE_I.length
    assert np.allclose(gaps.sum(axis=1), init_g.sum(axis=1), atol=1e-6)


def test_ring_grenze_gegen_gemischtes_gleichgewicht_ist_eine_aussage_ueber_idm_luecken():
    assert equilibrium_gap(A.mixed_equilibrium_speed(40.0, 40, 4, 2.4)) < S.ring_critical_gap(40)
    assert float(equilibrium_gap(A.mixed_equilibrium_speed(40.0, 40, 4, 1.0))) > S.ring_critical_gap(40)
    assert math.isfinite(A.mixed_gaps(40.0, 40, 1, 1.0)["headway_acc"])
