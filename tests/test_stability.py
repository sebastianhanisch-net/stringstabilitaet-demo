"""Stabilitätsrechnung: Rand gegen Frequenzgang (zweiter Weg), Ring-Eigenwerte gegen die volle Jacobi-Matrix, kritische Lücken, Zeitlücke."""

import math
from fractions import Fraction as F

import numpy as np
import pytest

import sst_idm as M
import sst_stability as S
from sst_idm import TABLE_I


def _bisect(f, lo, hi, n=100):
    flo = f(lo)
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        if f(mid) * flo > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _veq(s, T=TABLE_I.T):
    return float(M.equilibrium_speed(np.array([s]), TABLE_I, T)[0])


def test_optimal_velocity_sonderfall_kappa_gleich_2_vstrich():
    # v' = κ (V(s) − v): f_s = κ V′, f_v = −κ, f_Δv = 0  ->  Rand = κ²/2 − κ V′, Null genau bei κ = 2 V′ (bekannte Form, Stufe G)
    rand = lambda kappa, vp: kappa**2 / 2 - kappa * vp
    assert rand(F(1), F(1, 2)) == 0
    assert rand(F(1), F(2, 5)) > 0 > rand(F(1), F(3, 5))
    for fs, expected_stable in ((0.4, True), (0.6, False)):
        _, g = S.frequency_gain(fs, -1.0, 0.0, np.linspace(1e-4, 20, 40000))
        assert (g.max() <= 1 + 1e-9) == expected_stable
    # genau auf der Grenze: |G| → 1 für ω → 0, nie darüber
    _, g = S.frequency_gain(0.5, -1.0, 0.0, np.linspace(1e-4, 20, 40000))
    assert abs(g[:5].max() - 1) < 1e-6 and g.max() < 1 + 1e-6


@pytest.mark.parametrize("s,stabil", [(30.0, False), (40.0, False), (43.0, False), (46.0, True), (60.0, True)])
def test_rand_vorzeichen_gegen_frequenzgang(s, stabil):
    assert (S.string_margin(s) >= 0) == stabil
    _, g = S.idm_frequency_gain(s)
    if stabil:
        assert g.max() <= 1 + 1e-9
    else:
        assert g.max() > 1.0


def test_kritische_luecken_strang_und_ring():
    sc = S.string_critical_gap()
    assert sc == pytest.approx(43.9807, abs=1e-3)
    assert 1000 / (sc + 5) == pytest.approx(20.416, abs=1e-2)
    assert S.string_margin(sc - 0.5) < 0 < S.string_margin(sc + 0.5)
    for N, ref in ((22, 35.248), (30, 39.41), (40, 41.448), (60, 42.87), (100, 43.582)):
        assert S.ring_critical_gap(N) == pytest.approx(ref, abs=0.01)
    assert S.ring_critical_gap(22) < S.ring_critical_gap(40) < S.ring_critical_gap(100) < sc
    assert S.ring_critical_gap(400) == pytest.approx(43.956, abs=0.01)


def test_ring_grenze_gegen_strang_grenze_wird_mit_n_gleich():
    # aus der Gleichgewichtsgleichung neu bestimmt: für große N liegt die Ring-Grenze beliebig nahe an der Strang-Grenze
    assert abs(S.ring_critical_gap(2000) - S.string_critical_gap()) < 0.01


@pytest.mark.parametrize("gap,ref", [(30.8, 0.00572), (37.0, 0.00240), (40.0, 0.00076), (41.0, 0.00023), (43.0, -0.00078)])
def test_eigenwerte_des_rings_n40(gap, ref):
    assert S.ring_growth(40, gap) == pytest.approx(ref, abs=6e-6)


def test_41_m_liegt_unter_der_grenze_und_hat_positive_rate():
    assert S.ring_growth(40, 41.0) > 0 and 41.0 < S.ring_critical_gap(40)
    assert S.ring_growth(40, 41.0) < S.ring_growth(40, 40.0) / 3        # Horizont-Falle: Rate nur ein Drittel der Rate bei 40 m


def _jacobian_rate(N, gap, p=TABLE_I, T=None, h=1e-6):
    """Zweiter Weg: Jacobi-Matrix des ganzen Rings (Lücken und Geschwindigkeiten) per zentraler Differenz, größter Realteil aller Eigenwerte."""
    T = p.T if T is None else T
    sv = _veq(gap, T)

    def rhs(y):
        g, v = y[:N], y[N:]
        lead = np.roll(v, -1)
        ss = np.maximum(p.s0 + v * T + v * (v - lead) / (2 * math.sqrt(p.a * p.b)), p.s0)
        return np.concatenate([lead - v, p.a * (1 - (v / p.v0) ** p.delta - (ss / g) ** 2)])

    y0 = np.concatenate([np.full(N, gap), np.full(N, sv)])
    assert np.abs(rhs(y0)).max() < 1e-12                 # Ring-Gleichgewicht ist Fixpunkt der vollen Gleichung
    J = np.zeros((2 * N, 2 * N))
    for j in range(2 * N):
        y = y0.copy()
        y[j] += h
        ym = y0.copy()
        ym[j] -= h
        J[:, j] = (rhs(y) - rhs(ym)) / (2 * h)
    return float(np.linalg.eigvals(J).real.max())


@pytest.mark.parametrize("gap", [30.8, 41.0, 43.0])
def test_fourier_moden_gegen_volle_jacobi_matrix(gap):
    # die volle Matrix hat zusätzlich den Eigenwert 0 (Gesamtlänge fest, Mode m = 0): verglichen wird max(Rate, 0)
    assert max(S.ring_growth(10, gap), 0.0) == pytest.approx(max(_jacobian_rate(10, gap), 0.0), abs=1e-6)


def test_ring_gegen_volle_matrix_auch_bei_anderer_zeitluecke():
    assert max(S.ring_growth(12, 33.0, TABLE_I, 1.3), 0.0) == pytest.approx(max(_jacobian_rate(12, 33.0, TABLE_I, 1.3), 0.0), abs=1e-6)


def test_zeitluecke_bei_fester_luecke_strang_und_ring():
    for gap, strang, ring in ((20.0, 0.605, 0.687), (25.0, 0.799, 0.888), (30.0, 1.000, 1.096), (35.0, 1.208, 1.311), (40.0, 1.423, 1.534)):
        assert S.critical_time_gap(gap, None) == pytest.approx(strang, abs=1e-3)
        assert S.critical_time_gap(gap, 40) == pytest.approx(ring, abs=1e-3)
        assert S.critical_time_gap(gap, 40) > S.critical_time_gap(gap, None)      # der Ring N = 40 verträgt etwas mehr als der Strang


def test_strang_urteil_kann_fuer_den_40er_ring_falsch_sein():
    assert S.string_margin(30.0, TABLE_I, 1.05) < 0 and S.ring_growth(40, 30.0, TABLE_I, 1.05) < 0
    assert S.string_margin(42.5) < 0 and S.ring_growth(40, 42.5) < 0 < S.ring_growth(100, 42.5)


@pytest.mark.parametrize("T,ref", [(0.8, 22.83), (1.0, 27.71), (1.2, 32.44), (1.4, 37.02), (1.6, 41.45), (2.0, 49.86)])
def test_ring_grenze_je_zeitluecke(T, ref):
    assert S.ring_critical_gap(40, TABLE_I, T) == pytest.approx(ref, abs=0.01)


def test_bei_fester_geschwindigkeit_ist_groesseres_t_weniger_instabil():
    for v in (10.0, 15.0, 20.0):
        r = [S.string_margin_at_speed(v, T) for T in (1.0, 1.3, 1.6, 2.0)]
        assert all(r[i] < r[i + 1] < 0 for i in range(3)), v


def test_groesste_rate_faellt_mit_t():
    r = [S.max_ring_rate(40, T) for T in (0.8, 1.6, 2.0)]
    assert r[0] > r[1] > r[2]
    assert r[0] == pytest.approx(0.03487, abs=5e-4) and r[1] == pytest.approx(0.01423, abs=5e-4) and r[2] == pytest.approx(0.00854, abs=5e-4)


def test_schnellste_mode_liegt_zwischen_1_und_n_halbe():
    for gap in (25.0, 30.8, 40.0):
        assert 1 <= S.ring_fastest_mode(40, gap) <= 20
