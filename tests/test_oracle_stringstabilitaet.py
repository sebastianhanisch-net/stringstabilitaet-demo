"""Orakel stringstabilitaet-demo: ein anderer Rechenweg als der der Demo, gegen die DEFINITION der Größen.

Die Demo rechnet die Wachstumsrate des Rings aus einer geschlossenen 2×2-Matrix je Fourier-Mode (`sst_stability`) und die Stau-Welle mit einem ballistischen Update (`sst_ring`).
Das Orakel hier benutzt weder die Ableitungen noch die Matrix noch das Update der Demo:

1. **IDM neu geschrieben** (Formel aus Treiber/Hennecke/Helbing 2000, nur `math`, eigene Gleichgewichtssuche), nicht aus `sst_idm`.
2. **Wachstumsrate aus der Simulation:** nichtlinearer Ring mit eigenem Runge-Kutta-Verfahren vierter Ordnung (Schrittweite 0,1 s), Störung 1e-6 m/s, Steigung von ln(Norm der Abweichung) zwischen zwei Zeitpunkten;
   verglichen mit dem Eigenwert der Demo (Ring mit N = 22, wo die Rate groß genug ist, dass 1000 s reichen).
3. **Stringstabilität aus dem Frequenzgang:** |G(iω)| über ein dichtes ω-Gitter mit eigenen numerischen Ableitungen des neu geschriebenen IDM; das Vorzeichen des Rands der Demo muss zum Urteil „Maximum von |G| über 1“ passen.
4. **Wellen-Zählung:** die Definition „Spanne über 2 m/s“ an einem von Hand gebauten Zustand.

Vorher an Handbeispielen geprüft: IDM a = 0,461287 m/s² bei v = 10 m/s, s = 30 m; Gleichgewichtslücke 18,0734 m bei v = 10 m/s."""

import math
import random

import pytest

import sst_ring as R
import sst_stability as S

# Tabelle I (Treiber, Hennecke, Helbing 2000), hier unabhängig von sst_idm aufgeschrieben
V0, T_GAP, S0, A_ACC, B_DEC, DELTA, LEN = 120 / 3.6, 1.6, 2.0, 0.73, 1.67, 4, 5.0


def idm(v, s, dv, T=T_GAP):
    """Beschleunigung nach Gleichung (1) und (2) des Aufsatzes; dv = v - v_vor."""
    s_star = S0 + max(0.0, v * T + v * dv / (2.0 * math.sqrt(A_ACC * B_DEC)))
    return A_ACC * (1.0 - (v / V0) ** DELTA - (s_star / s) ** 2)


def eq_speed(s, T=T_GAP):
    """Gleichgewichtsgeschwindigkeit bei Nettolücke s: Nullstelle von idm(v, s, 0) per Bisektion (anderes Verfahren als die Demo: dort ebenfalls Bisektion, aber auf der Lückenseite)."""
    lo, hi = 0.0, V0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if idm(mid, s, 0.0, T) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def test_orakel_idm_handbeispiele():
    assert idm(10.0, 30.0, 0.0) == pytest.approx(0.461287, abs=1e-6)
    v = eq_speed(18.0734)
    assert v == pytest.approx(10.0, abs=1e-3)


def _ring_rhs(x, v, L, T=T_GAP):
    N = len(x)
    dx = list(v)
    dv = []
    for i in range(N):
        lead = (i + 1) % N
        s = x[lead] - x[i] - LEN
        if lead == 0:
            s += L
        dv.append(idm(v[i], s, v[i] - v[lead], T))
    return dx, dv


def _rk4(x, v, L, dt, T=T_GAP):
    def add(a, b, f):
        return [ai + f * bi for ai, bi in zip(a, b)]

    k1x, k1v = _ring_rhs(x, v, L, T)
    k2x, k2v = _ring_rhs(add(x, k1x, dt / 2), add(v, k1v, dt / 2), L, T)
    k3x, k3v = _ring_rhs(add(x, k2x, dt / 2), add(v, k2v, dt / 2), L, T)
    k4x, k4v = _ring_rhs(add(x, k3x, dt), add(v, k3v, dt), L, T)
    xn = [xi + dt / 6 * (a + 2 * b + 2 * c + d) for xi, a, b, c, d in zip(x, k1x, k2x, k3x, k4x)]
    vn = [vi + dt / 6 * (a + 2 * b + 2 * c + d) for vi, a, b, c, d in zip(v, k1v, k2v, k3v, k4v)]
    return xn, vn


def _measured_rate(N, gap, t1=300.0, t2=1000.0, dt=0.1):
    """Steigung von ln ||v - v_eq|| zwischen t1 und t2 für eine winzige Störung des Gleichgewichts."""
    rnd = random.Random(7)
    v_eq = eq_speed(gap)
    L = N * (gap + LEN)
    x = [i * (gap + LEN) for i in range(N)]
    v = [v_eq + 1e-6 * rnd.gauss(0.0, 1.0) for _ in range(N)]
    norms = {}
    steps = int(round(t2 / dt))
    for k in range(1, steps + 1):
        x, v = _rk4(x, v, L, dt)
        if k in (int(round(t1 / dt)), steps):
            norms[k] = math.sqrt(sum((vi - v_eq) ** 2 for vi in v))
    k1, k2 = int(round(t1 / dt)), steps
    return (math.log(norms[k2]) - math.log(norms[k1])) / ((k2 - k1) * dt)


@pytest.mark.parametrize("N,gap", [(22, 30.0), (22, 33.0)])
def test_orakel_wachstumsrate_aus_nichtlinearer_integration_unter_der_grenze(N, gap):
    theory = S.ring_growth(N, gap)
    assert theory > 0.0015                                   # sonst wäre 1000 s zu kurz für ein Orakel
    assert _measured_rate(N, gap) == pytest.approx(theory, rel=0.05)


def test_orakel_rate_ueber_der_grenze_ist_negativ():
    N, gap = 22, 40.0
    assert S.ring_growth(N, gap) < 0
    assert _measured_rate(N, gap, t1=100.0, t2=600.0) < 0


def _gain_max(gap, T=T_GAP):
    """max über ω von |G(iω)| des IDM am Gleichgewicht, Ableitungen per zentraler Differenz des neu geschriebenen IDM."""
    v = eq_speed(gap, T)
    h = 1e-5
    fs = (idm(v, gap + h, 0.0, T) - idm(v, gap - h, 0.0, T)) / (2 * h)
    fv = (idm(v + h, gap, 0.0, T) - idm(v - h, gap, 0.0, T)) / (2 * h)
    fdv = (idm(v, gap, h, T) - idm(v, gap, -h, T)) / (2 * h)
    best = 0.0
    for k in range(1, 4000):
        w = 1e-4 * 1.0035 ** k
        s = 1j * w
        g = abs((fs - fdv * s) / (s * s + (-fv - fdv) * s + fs))     # Übertragungsfunktion Folger/Vordermann (Fahrzeug folgt der Lücke s' = v_vor - v)
        best = max(best, g)
    return best


@pytest.mark.parametrize("gap", [20.0, 30.0, 40.0, 43.0, 45.0, 50.0])
def test_orakel_strangrand_passt_zum_frequenzgang(gap):
    unstable_by_gain = _gain_max(gap) > 1.0 + 1e-9
    assert (S.string_margin(gap) < 0) == unstable_by_gain


def test_orakel_strang_grenze_liegt_zwischen_den_gain_urteilen():
    crit = S.string_critical_gap()
    assert _gain_max(crit - 0.2) > 1.0 and _gain_max(crit + 0.2) <= 1.0 + 1e-9


def test_orakel_welle_ist_spanne_ueber_2_ms_im_fenster():
    # Von Hand: Fenster über 300 Sekunden, ein Fahrzeug fährt kurz 11 m/s statt 10 m/s: Spanne 1 m/s, keine Stau-Welle; mit 13 m/s: Spanne 3 m/s, Stau-Welle
    import numpy as np

    vmax = np.full((2, 600), 10.0)
    vmin = np.full((2, 600), 10.0)
    vmax[0, 400] = 11.0
    vmax[1, 400] = 13.0
    r = R.window_range(vmax, vmin, 600.0)
    assert list(r) == [1.0, 3.0]
    assert [bool(x > R.WAVE_THRESHOLD) for x in r] == [False, True]
