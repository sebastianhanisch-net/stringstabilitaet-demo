"""Wellengeschwindigkeit: drei Messwege an einer synthetischen Welle mit bekannter Geschwindigkeit."""

import numpy as np
import pytest

import sst_waves as W


def _synthetic(N=40, d=35.0, tau=2.5, vbar=10.0, amp=3.0, dt=0.5, t_end=1800, t0=900.0, width=20.0):
    """Ein Geschwindigkeitsimpuls (Gauß, Breite 20 s) läuft durch die Kette: Fahrzeug i erlebt ihn um tau früher als Fahrzeug i - 1; die Welle läuft mit c = vbar - d/tau (hier -4 m/s).
    Ein Impuls statt einer Sinuswelle: eine Sinuswelle mit nicht ganzzahliger Periodenzahl im Fenster verzerrt die Kreuzkorrelation um mehrere Prozent."""
    t = np.arange(0, t_end, dt)
    rec = np.array([vbar + amp * np.exp(-0.5 * ((t + tau * i - t0) / width) ** 2) for i in range(N)]).T
    recx = np.array([i * d + vbar * t for i in range(N)]).T
    return rec, recx


def test_synthetische_welle_hat_c_gleich_minus_4():
    assert 10.0 - 35.0 / 2.5 == -4.0


def test_kreuzkorrelation_findet_tau_und_c():
    rec, _ = _synthetic()
    # Die letzte Spalte hat in der synthetischen Welle keinen echten Vordermann (der Ringschluss fehlt): ohne sie rechnen
    c, corr = W.crosscorr_speed(rec[:, :-1], 35.0, 1, 0.5)
    # Die Formel c = mittlere Geschwindigkeit - Abstand/tau nimmt die mittlere Geschwindigkeit der Aufzeichnung (10,08 m/s mit Impuls): von Hand -3,92 m/s; die Abweichung der Messung davon liegt unter 0,1 m/s
    assert c == pytest.approx(rec.mean() - 35.0 / 2.5, abs=0.1)
    assert abs(rec.mean() - 10.0836) < 1e-3
    assert corr > 0.95


def test_front_verfolgung_findet_c_im_rahmen_der_abtastung():
    rec, recx = _synthetic()
    c, iqr, pairs = W.front_speed(rec[:, :-1], recx[:, :-1], 11.5, 0.5)
    assert pairs == 38 and c == pytest.approx(-4.0, abs=0.01) and iqr < 0.01       # 39 Fahrzeuge, 38 Paare von Nachbarn, je ein Durchgang durch 11,5 m/s


def test_rankine_hugoniot_an_zwei_zustaenden_von_hand():
    # Zwei Zustände, die Hälfte der Fahrzeuge je Zustand: Stau (Lücke 5 m, v = 2 m/s), Ausfluss (Lücke 30 m, v = 20 m/s); l = 5 m
    N, T = 40, 10
    rec = np.where(np.arange(N) % 2 == 0, 2.0, 20.0) * np.ones((T, 1))
    gaps = np.where(np.arange(N) % 2 == 0, 5.0, 30.0)
    x = np.concatenate([[0.0], np.cumsum(gaps + 5.0)[:-1]])
    recx = np.tile(x, (T, 1))
    L = float((gaps + 5.0).sum())
    res = W.rankine_hugoniot(rec, recx, L, 5.0)
    rho_s, rho_o = 1000 / 10, 1000 / 35                     # Fz/km
    q_s, q_o = rho_s * 2 * 3.6, rho_o * 20 * 3.6             # Fz/h
    assert res["jam"]["rho"] == pytest.approx(rho_s) and res["out"]["rho"] == pytest.approx(rho_o)
    assert res["c_kmh"] == pytest.approx((q_o - q_s) / (rho_o - rho_s))
    # von Hand: Q_Stau = 100 · 2 · 3,6 = 720, Q_aus = 28,571 · 20 · 3,6 = 2057,14; c = (2057,14 − 720)/(28,571 − 100) = −18,72 km/h
    assert res["c_kmh"] == pytest.approx(-18.72, abs=0.01)


def test_alle_drei_wege_in_einem_aufruf():
    rec, recx = _synthetic()
    res = W.wave_speeds(rec[:, :-1], recx[:, :-1], 39 * 35.0, 5.0, 0.5)
    assert res["A1_kmh"] == pytest.approx(-14.4, abs=0.5) and res["B_kmh"] == pytest.approx(-14.4, abs=0.2)
    assert res["v_min"] < res["v_mean"] < res["v_max"]
