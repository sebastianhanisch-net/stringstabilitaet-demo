"""IDM-Kern gegen Handrechnung (Mini-Instanz, exakte Brüche) und gegen zweite Wege (Complex-Step, finite Differenzen)."""

import math
from fractions import Fraction as F

import numpy as np
import pytest

import sst_idm as M
from sst_idm import TABLE_I, VARIANT_V1


def test_beschleunigung_von_hand_v10_s30_dv0():
    # v/v0 = 10/(100/3) = 3/10, s* = 2 + 10 · 1,6 = 18  ->  a = 0,73 (1 − 81/10000 − (18/30)²) = 0,73 · 0,6319
    exakt = F(73, 100) * (1 - F(81, 10000) - F(9, 25))
    assert abs(float(exakt) - 0.461287) < 1e-12
    assert M.accel(10.0, 30.0, 0.0) == pytest.approx(float(exakt), abs=1e-12)


def test_annaeherung_bremst_staerker_und_wunschlücke_von_hand():
    ss = 18 + 10 * 2 / (2 * math.sqrt(0.73 * 1.67))      # s* bei Δv = 2 m/s
    assert abs(ss - 27.0571) < 1e-3
    assert M.desired_gap(10.0, 2.0) == pytest.approx(ss, abs=1e-12)
    assert M.accel(10.0, 30.0, 2.0) == pytest.approx(0.73 * (1 - 0.0081 - (ss / 30) ** 2), abs=1e-12)
    assert M.accel(10.0, 30.0, 2.0) < M.accel(10.0, 30.0, 0.0)


def test_wunschluecke_ist_nach_unten_durch_s0_begrenzt():
    # Entfernt sich der Vordermann schnell (Δv sehr negativ), wäre s* < s0; die Begrenzung hält s* = s0
    assert M.desired_gap(10.0, -50.0) == 2.0


def test_stillstand_und_zu_kleine_luecke():
    assert abs(M.accel(0.0, 2.0, 0.0)) < 1e-12           # Stillstand mit Lücke s0: a = 0
    assert M.accel(0.0, 1.5, 0.0) < 0                     # kleiner als s0: bremst (s* ≥ s0 > s)


@pytest.mark.parametrize("s", [10.0, 20.0, 30.8, 44.0, 120.0])
def test_gleichgewicht_ist_fixpunkt(s):
    v = float(M.equilibrium_speed(np.array([s]))[0])
    assert abs(M.accel(v, s, 0.0)) < 1e-12


def test_gleichgewichtsluecke_bei_10_ms_von_hand():
    s_e = 18 / math.sqrt(1 - 0.3**4)                       # 18/√0,9919 = 18,0734
    assert abs(s_e - 18.0734) < 1e-3
    assert float(M.equilibrium_gap(10.0)) == pytest.approx(s_e, rel=1e-12)
    assert float(M.equilibrium_speed(np.array([s_e]))[0]) == pytest.approx(10.0, abs=1e-9)


def test_staudichte_und_staudichte_ast():
    assert M.jam_density_per_km() == pytest.approx(1000 / 7, rel=1e-12)           # 1/(l + s0) = 142,9 Fz/km
    assert M.jam_branch_speed_kmh() == pytest.approx(-15.75, abs=1e-12)           # −(5 + 2)/1,6 m/s = −4,375 m/s
    assert F(7, 1) / F(8, 5) == F(35, 8)


def test_fluss_im_gleichgewicht():
    assert float(M.equilibrium_flow(30.0)) == pytest.approx(1736, abs=1.5)
    assert float(M.equilibrium_flow(37.5)) == pytest.approx(1733, abs=1.5)
    q = max(float(M.equilibrium_flow(s)) for s in np.linspace(25, 45, 2001))
    assert 1735 < q < 1745


def test_dichte_je_km():
    assert float(M.density_per_km(30.8)) == pytest.approx(1000 / 35.8)
    assert float(M.density_per_km(41.45)) == pytest.approx(21.5, abs=0.05)


def _complex_step(s, v, T=TABLE_I.T):
    h = 1e-30
    p = TABLE_I

    def f(s_, v_, dv_):
        ss = p.s0 + v_ * T + v_ * dv_ / (2 * np.sqrt(p.a * p.b))
        return p.a * (1 - (v_ / p.v0) ** p.delta - (ss / s_) ** 2)

    return f(s + 1j * h, v + 0j, 0j).imag / h, f(s + 0j, v + 1j * h, 0j).imag / h, f(s + 0j, v + 0j, 1j * h).imag / h


@pytest.mark.parametrize("s", [12.0, 25.0, 30.0, 44.0])
def test_ableitungen_analytisch_gegen_complex_step_und_finite_differenzen(s):
    v = float(M.equilibrium_speed(np.array([s]))[0])
    analytisch = M.partials(s, v)
    cs = _complex_step(s, v)
    h = 1e-5
    fd = (
        (M.accel(v, s + h, 0.0) - M.accel(v, s - h, 0.0)) / (2 * h),
        (M.accel(v + h, s, 0.0) - M.accel(v - h, s, 0.0)) / (2 * h),
        (M.accel(v, s, h) - M.accel(v, s, -h)) / (2 * h),
    )
    for i in range(3):
        assert analytisch[i] == pytest.approx(cs[i], abs=1e-12)
        assert analytisch[i] == pytest.approx(fd[i], abs=1e-7)


def test_ableitungen_bei_30_m_und_vorzeichen():
    fs, fv, fdv = M.partials(30.0, float(M.equilibrium_speed(np.array([30.0]))[0]))
    assert fs == pytest.approx(0.045471, abs=1e-5) and fv == pytest.approx(-0.086630, abs=1e-5) and fdv == pytest.approx(-0.359458, abs=1e-5)
    assert fs > 0 and fv < 0 and fdv < 0          # mehr Lücke beschleunigt, mehr Tempo und mehr Annäherung bremsen


def test_zweiter_parametersatz_ist_gekennzeichnet_und_anders():
    assert TABLE_I.T == 1.6 and TABLE_I.a == 0.73 and TABLE_I.b == 1.67 and TABLE_I.s0 == 2.0 and TABLE_I.v0 == pytest.approx(120 / 3.6) and TABLE_I.delta == 4.0
    assert (VARIANT_V1.T, VARIANT_V1.a, VARIANT_V1.b) == (1.5, 1.4, 2.0) and VARIANT_V1.s0 == TABLE_I.s0
